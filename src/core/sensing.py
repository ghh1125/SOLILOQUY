"""Answer-free native soft-response sensing and response-conditioned gradients.

Store frozen hidden vectors and a fixed soft latent prefix, never a decoded
answer. Quality uses native distribution divergence. Gradients use a separate
fixed context/null contrast, whose derivative need not vanish at the reference.
"""
from dataclasses import dataclass, field
import time
import math
import torch
from src.core.gating import GateSpec, gated
from src.utils.text import segments, token_segments
from src.core.prompts import source_prompt
from src.core.latent import soft_embedding
from src.runtime.placement import response_activation_storage

@dataclass(frozen=True)
class Probe:
    reference: list
    null: list
    layers: list[int]
    response_norms: list[float]
    baseline: float
    kind: str = "native_soft_response_v2"
    continuation: list = field(default_factory=list)
    completion_mass: list = field(default_factory=list)

@dataclass
class Response:
    parts: list
    scores: list[float]
    deltas: list
    checked: list[bool]
    baseline: float
    details: dict

class ReceiverResponse:
    def __init__(self,runner,config,*,answer_format='qa',segmenter=None):
        self.segmenter = segments if segmenter is None else segmenter
        self.runner,self.config = runner,config
        self.answer_format=answer_format
        self._cached_probe = None
        self._cached_reference = None

    def prompt(self,question,text):
        # Fixed task input, shared by internal soft-response sensing and offline evaluation.
        # Sensing never calls generation; the evaluator is separate.
        return source_prompt(self.runner.tokenizer,question,text,self.segmenter(text),"",answer=True,
                             answer_format=self.answer_format)

    def _encoded(self,question,text):
        prompt,ranges=source_prompt(self.runner.tokenizer,question,text,self.segmenter(text),"",answer=True,
                                    answer_format=self.answer_format)
        encoded=self.runner.tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
        mapping=token_segments(encoded["offset_mapping"],ranges)
        readout=[False]*len(encoded["input_ids"]);readout[-1]=True
        if mapping[-1]>=0:raise ValueError("Native response readout overlaps article")
        return encoded,readout,mapping,ranges

    def _batch(self,question,texts):
        # A single deterministic prefill geometry prevents padding-dependent
        # hybrid-state drift between the fixed reference and later probes.
        if len(texts)!=1:raise ValueError("Native response uses one prefill geometry per article")
        encoded,q,_,_=self._encoded(question,texts[0])
        ids=torch.tensor([encoded["input_ids"]],device=self.runner.device)
        self.runner.check_length(ids.shape[1])
        return ids,torch.ones_like(ids),torch.arange(ids.shape[1],device=ids.device)[None,:],torch.tensor([q],device=ids.device)

    def _forward(self,ids,mask,position,query,layers,spec=None,embeddings=None,probe=None):
        embedded=self.runner.embedding(ids) if embeddings is None else embeddings
        count=len(probe.continuation) if probe is not None else 0
        if count:
            anchors=torch.tensor(probe.continuation,device=embedded.device,dtype=embedded.dtype)[None,:,:]
            embedded=torch.cat((embedded,anchors),dim=1)
            mask=torch.cat((mask,torch.ones((len(ids),count),device=ids.device,dtype=mask.dtype)),dim=1)
            extra=position[:,-1:]+torch.arange(1,count+1,device=ids.device)[None,:]
            position=torch.cat((position,extra),dim=1)
        self.runner.check_length(embedded.shape[1])
        storage=getattr(self.runner,'response_activation_storage','device')
        with gated(spec),response_activation_storage(self.runner.model,storage):
            if getattr(self.runner,'compact_response',False):
                # The native base decoder is exactly the wrapper's first call.
                # Avoid retaining every layer and computing unused vocabulary logits.
                out=self.runner.model.base_model(inputs_embeds=embedded,attention_mask=mask,
                    position_ids=position,use_cache=False,output_hidden_states=False,return_dict=True)
                hidden=out.last_hidden_state
            else:
                out=self.runner.model(inputs_embeds=embedded,attention_mask=mask,position_ids=position,
                    use_cache=False,output_hidden_states=True,logits_to_keep=1)
                hidden=out.hidden_states[-1]
        self.runner.calls+=1
        # Final normalized native hidden vectors; no learned projection is added.
        features=hidden[:,-(count+1):,:].float()
        if not torch.isfinite(features).all():raise ValueError("Nonfinite native response features")
        return features

    @torch.no_grad()
    def _features(self,question,texts,layers,spec=None,probe=None):
        values=[]
        for text in texts:
            ids,mask,pos,q=self._batch(question,[text])
            values.append(self._forward(ids,mask,pos,q,layers,spec,probe=probe))
        return torch.cat(values,dim=0)

    def _log_probs(self,features):
        head=self.runner.model.get_output_embeddings()
        return head(features.to(device=head.weight.device,dtype=head.weight.dtype)).float().log_softmax(-1)

    def _reference(self,probe):
        if self._cached_probe is not probe:
            with torch.no_grad():
                ref=torch.tensor(probe.reference,device=self.runner.device,dtype=torch.float32)
                null=torch.tensor(probe.null,device=self.runner.device,dtype=torch.float32)
                self._cached_reference=(self._log_probs(ref).detach(),self._log_probs(null).detach())
            self._cached_probe=probe
        return self._cached_reference

    @staticmethod
    def contrast_from_log_probs(current,reference,null):
        return (current.exp()*(reference-null)).sum(-1).mean(-1)

    def support(self,features,probe):
        # A quality divergence has zero gradient at the unchanged original.
        # Use the fixed soft context/null contrast for sensitivity instead.
        reference,null=self._reference(probe)
        return self.contrast_from_log_probs(self._log_probs(features),reference,null)

    @staticmethod
    def distribution_quality(current,reference):
        middle=torch.logaddexp(current,reference)-math.log(2.)
        js=.5*((current.exp()*(current-middle)).sum(-1)+
                (reference.exp()*(reference-middle)).sum(-1))
        # Protect any response position before original completion, not just
        # the average or first token (which misses same-first-name errors).
        return 1-(js.clamp_min(0.)/math.log(2.)).amax(-1).clamp(max=1.)

    def quality(self,features,probe):
        reference,_=self._reference(probe)
        return self.distribution_quality(self._log_probs(features),reference)

    @torch.no_grad()
    def make_probe(self,question,text):
        layers=list(self.runner.gated_layers)
        prompt,_=self.prompt(question,text)
        state=self.runner.prefill(prompt)
        anchors,completion=[],[]
        for step in range(8):
            probability=state.logits[0].float().softmax(-1)
            completion.append(float(probability[list(self.runner.eos)].sum()))
            if completion[-1]>=.5 or step==7:break
            vector,_,_=soft_embedding(state.logits,self.runner.embedding,8,1.,self.runner.special_ids)
            anchors.append(vector[0].float().cpu().tolist())
            state=self.runner.append_embeddings(state,vector[:,None,:])
        del state
        temporary=Probe([],[],layers,[],1.,continuation=anchors,completion_mass=completion)
        reference=self._features(question,[text],layers,probe=temporary)[0]
        null=self._features(question,[""],layers,probe=temporary)[0]
        norms=(reference-null).norm(dim=-1).cpu().tolist()
        return Probe(reference.cpu().tolist(),null.cpu().tolist(),layers,norms,1.,
                     continuation=anchors,completion_mass=completion)

    def score_many(self,question,texts,probe):
        # Gold-free preservation of a fixed internal soft response.
        result=[]
        for text in texts:
            features=self._features(question,[text],probe.layers,probe=probe)
            result.extend(self.quality(features,probe).detach().cpu().tolist())
        return result

    def gradients(self,question,text,probe,parts):
        encoded,_,mapping,_ = self._encoded(question,text)
        ids,mask,pos,q = self._batch(question,[text])
        embedded = self.runner.embedding(ids).detach().requires_grad_(True)
        with torch.enable_grad():
            features = self._forward(ids,mask,pos,q,probe.layers,embeddings=embedded,probe=probe)
            gradient, = torch.autograd.grad(self.support(features,probe).sum(),embedded)
        values = gradient[0,:len(encoded["input_ids"])].float().norm(dim=-1).clamp_min(1e-12).log()
        scores = []
        for j in range(len(parts)):
            idx = [i for i,x in enumerate(mapping) if x==j]
            if not idx:
                raise ValueError("A source segment has no aligned receiver tokens")
            x = values[idx]
            scores.append(x.topk(max(1,(len(x)+3)//4)).values.mean())
        scores = torch.stack(scores)
        low,high = torch.quantile(scores,torch.tensor([.1,.9],device=scores.device)).unbind()
        scaled = ((scores-low)/(high-low).clamp_min(1e-8)).clamp(0,1)
        if float(high-low) < 1e-8:
            scaled.fill_(.5)
        return scaled.detach().cpu().tolist()

    def soft_score(self,question,text,probe,parts,index):
        encoded,_,_,ranges = self._encoded(question,text)
        flags = [float(i==index) for i in range(len(parts))]
        spec = self.runner.gate_for_prompt(encoded["offset_mapping"],ranges,flags,
                                          -0.6931471805599453,"attenuate")
        return float(self.quality(self._features(question,[text],probe.layers,spec,probe=probe),probe)[0])

    def _reading_spec(self,question,text,probe,parts,strengths,mode="attenuate"):
        """Source offsets affect later question readout states, never answer tokens."""
        _,_,mapping,_ = self._encoded(question,text)
        indices = torch.tensor(mapping,device=self.runner.device)
        document = indices >= 0
        if strengths.shape != (len(parts),) or not document.any():
            raise ValueError("Invalid directional reading coordinates")
        bias = torch.where(document,strengths[indices.clamp_min(0)],0.)[None,:]
        end = int(torch.where(document)[0][-1])+1
        return GateSpec(bias,document[None,:],torch.tensor([end],device=indices.device),
                        mode=mode,chunk=self.runner.gate_config["query_chunk"],
                        skip_redundant_sdpa=getattr(self.runner,"skip_redundant_sdpa",False))

    def reading_gradients(self,question,text,probe,parts,mode="attenuate"):
        with torch.enable_grad():
            strengths = torch.zeros(len(parts),device=self.runner.device,dtype=torch.float32,requires_grad=True)
            spec = self._reading_spec(question,text,probe,parts,strengths,mode)
            ids,mask,pos,q = self._batch(question,[text])
            features = self._forward(ids,mask,pos,q,probe.layers,spec,probe=probe)
            score = self.support(features,probe).sum()
            derivative, = torch.autograd.grad(score,strengths)
        if not torch.isfinite(derivative).all() or not torch.isfinite(score):
            raise ValueError("Nonfinite directional internal response")
        return derivative.detach().cpu().tolist(),float(score.detach())

    def reading_score(self,question,text,probe,parts,offsets,mode="attenuate"):
        strengths = torch.as_tensor(offsets,device=self.runner.device,dtype=torch.float32)
        spec = self._reading_spec(question,text,probe,parts,strengths,mode)
        return float(self.support(self._features(question,[text],probe.layers,spec,probe=probe),probe)[0])

    def reference_reading(self,question,text,probe,parts):
        """Measure the direction of the actual document-mass-preserving gate.

        This does not replace weak-reading scope risks. Its bounded scores use
        the existing gate strength, with no fitted scale or new policy weight.
        A uniform 0.5 offset cancels under redistribution. Consequently the
        nonconstant bias is parallel to this intervention's utility gradient.
        Callers must opt into this measured signal; default editing is unchanged.
        """
        gradients,base = self.reading_gradients(question,text,probe,parts,"redistribute")
        scores = reference_reading_scores(gradients)
        return {"gradients":gradients,"scores":scores,"support":base,
                "intervention":"document_mass_preserving_log_attention_offset",
                "normalization":"half_plus_half_gradient_over_max_absolute",
                "gold_used":False,"decoded_answer":False}

    def range_risks(self,question,text,probe,response,spans,check_indices=()):
        """One common intervention scale; NEVER mix hard deletion into weak-reading loss."""
        h = response.details.get("reading_gradients")
        if h is None:
            raise ValueError("Range-risk correction requires reading gradients")
        epsilon = self.config["reading_epsilon"]
        losses = [epsilon*sum(h[a:b]) for a,b in spans]
        sources = ["first_order_reading"]*len(spans)
        for i in check_indices:
            a,b = spans[i]
            offsets = [-epsilon if a <= j < b else 0. for j in range(len(h))]
            losses[i] = response.details["reading_margin_base"]-self.reading_score(
                question,text,probe,response.parts,offsets)
            sources[i] = "measured_weak_reading"
        if not all(torch.isfinite(torch.tensor(losses))):
            raise ValueError("Nonfinite range risk")
        return losses,sources

    def measure(self,question,text,probe):
        started = time.perf_counter()
        parts = self.segmenter(text)
        if not parts:
            raise ValueError("Cannot sense an empty article")
        base = self.score_many(question,[text],probe)[0]
        mode = self.config["mode"]
        deltas,checked = [None]*len(parts),[False]*len(parts)
        gradient_scores = None
        soft_deltas = [None]*len(parts)
        score_sources = ["hard_removal"]*len(parts)
        tau = self.config["normalizer"]
        phi = lambda d:max(d,0.)/(max(d,0.)+tau)
        if mode == "loo":
            altered = [text[:p.start]+text[p.end:] for p in parts]
            measured = self.score_many(question,altered,probe)
            deltas = [base-v for v in measured]
            checked = [True]*len(parts)
            scores = list(map(phi,deltas))
        else:
            scores = self.gradients(question,text,probe,parts)
            gradient_scores = list(scores)
            score_sources = ["gradient"]*len(parts)
            if mode == "hybrid":
                order = sorted(range(len(parts)),key=lambda i:(abs(scores[i]-.5),
                              -(parts[i].end-parts[i].start),i))[:self.config["soft_budget"]]
                soft = {}
                for i in order:
                    soft[i] = base-self.soft_score(question,text,probe,parts,i)
                    soft_deltas[i] = soft[i]
                    score_sources[i] = "gradient_and_soft_probe"
                    scores[i] = (scores[i]+phi(2*soft[i]))/2
                hard = sorted(order,key=lambda i:soft[i])[:self.config["hard_budget"]]
                measured = self.score_many(question,[text[:parts[i].start]+text[parts[i].end:] for i in hard],probe)
                for i,value in zip(hard,measured):
                    deltas[i] = base-value
                    checked[i] = True
                    score_sources[i] = "hard_removal"
                    scores[i] = phi(deltas[i])
        details = {"mode":mode,"seconds":time.perf_counter()-started,
                   "segments":len(parts),"hard_checked":sum(checked),
                   "gradient_scores":gradient_scores,"soft_deltas":soft_deltas,
                   "score_sources":score_sources,"probe_kind":probe.kind,
                   "response_norms":probe.response_norms,"decoded_answer":False,
                   "probe_positions":len(probe.continuation)+1,
                   "probe_completion_mass":probe.completion_mass,
                   "quality_kind":"one_minus_max_normalized_native_js",
                   "gradient_objective":"fixed_soft_context_null_contrast"}
        if self.config.get("directional",False):
            h,reading_base = self.reading_gradients(question,text,probe,parts)
            details.update(reading_gradients=h,reading_margin_base=reading_base,
                           reading_epsilon=self.config["reading_epsilon"],
                           reading_normalizer=tau,
                           reading_intervention="log_attention_offset_last_configured_full_layers")
        details["seconds"] = time.perf_counter()-started
        return Response(parts,scores,deltas,checked,base,details)


def reference_reading_scores(gradients):
    """Bounded source-relative direction; a single segment has no such direction."""
    values = torch.as_tensor(gradients,dtype=torch.float64)
    if values.ndim != 1 or not len(values) or not torch.isfinite(values).all():
        raise ValueError("Invalid reference-reading derivative")
    if len(values)==1 or float(values.abs().max())==0.:
        return [0.5]*len(values)
    return (.5+.5*values/values.abs().max()).tolist()
