"""Frozen native-space continuous states with direct response-conditioned inputs."""
import copy
import hashlib
import json
from dataclasses import dataclass, field
import torch
from src.utils.text import token_segments

SLOT_NAMES = ("content", "gradient_sensitive", "response_supported", "lower_response",
              "reading_support", "reading_interference")

def soft_embedding(logits, embedding, top_k=8, temperature=1.0, forbidden=()):
    if top_k < 1 or temperature <= 0:
        raise ValueError("Invalid latent mixture")
    scores = logits.float().clone()
    if forbidden:
        valid = [i for i in forbidden if 0 <= i < scores.shape[-1]]
        scores[...,valid] = -torch.inf
    values,ids = scores.topk(min(top_k,scores.shape[-1]),dim=-1)
    if not torch.isfinite(values).any(-1).all():
        raise ValueError("No valid latent vocabulary entries")
    probabilities = (values/temperature).softmax(-1)
    vectors = embedding(ids.to(embedding.weight.device))
    mixed = (vectors.float()*probabilities.to(vectors.device)[...,None]).sum(-2).to(vectors.dtype)
    return mixed,ids,probabilities

@dataclass
class ResponseMemory:
    """Current-source summaries in the compressor's INPUT embedding space.

    Segment gradients cross tokenizer boundaries as scalar scores, never as
    receiver hidden vectors. No extra model, trained projection or answer token.
    """
    content: torch.Tensor
    question: torch.Tensor
    gradients: torch.Tensor
    support: torch.Tensor
    dtype: torch.dtype
    reading_risk: torch.Tensor | None = None

    def __post_init__(self):
        n = len(self.content)
        if n == 0 or self.content.ndim != 2 or self.question.shape != self.content.shape[1:]:
            raise ValueError("Invalid source memory shapes")
        if self.gradients.shape != (n,) or self.support.shape != (n,):
            raise ValueError("Response/source alignment mismatch")
        if not all(torch.isfinite(x).all() for x in
                   (self.content,self.question,self.gradients,self.support)):
            raise ValueError("Nonfinite source memory")
        if any(((x<0)|(x>1)).any() for x in (self.gradients,self.support)):
            raise ValueError("Response scores must be in [0,1]")
        if self.reading_risk is not None and (self.reading_risk.shape != (n,) or
                not torch.isfinite(self.reading_risk).all() or (self.reading_risk.abs()>1).any()):
            raise ValueError("Invalid signed reading risk")

    @staticmethod
    def _pool(vectors):
        # Match the mean native-token norm, with a bounded gain to avoid
        # amplifying nearly cancelling summaries. No unrelated hidden space.
        x = vectors.float()
        pooled = x.mean(0)
        gain = (x.norm(dim=-1).mean()/pooled.norm().clamp_min(1e-8)).clamp(max=4.)
        return pooled*gain

    @classmethod
    @torch.no_grad()
    def from_response(cls, runner, question, text, response):
        raw = response.details.get("gradient_scores")
        if raw is None:
            raise ValueError("Direct latent construction requires actual gradient scores")
        encoded = runner.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        mapping = token_segments(encoded["offset_mapping"],
            [(p.start,p.end,i) for i,p in enumerate(response.parts)])
        ids = torch.tensor(encoded["input_ids"],device=runner.device)
        values = runner.embedding(ids)
        content = []
        for j in range(len(response.parts)):
            indices = [i for i,k in enumerate(mapping) if k==j]
            if not indices:
                raise ValueError("A segment has no aligned compressor tokens")
            content.append(cls._pool(values[indices]))
        qids = runner.ids(question)
        if not qids:
            raise ValueError("Question has no tokens")
        q = cls._pool(runner.embedding(torch.tensor(qids,device=runner.device)))
        reading = response.details.get("reading_gradients")
        risk = None if reading is None else torch.tanh(
            torch.tensor(reading,device=runner.device,dtype=torch.float32)*
            response.details["reading_epsilon"]/response.details["reading_normalizer"])
        return cls(torch.stack(content),q,
                   torch.tensor(raw,device=runner.device,dtype=torch.float32),
                   torch.tensor(response.scores,device=runner.device,dtype=torch.float32),
                   values.dtype,risk)

    def _bounds(self,span):
        a,b = (0,len(self.content)) if span is None else span
        if not 0 <= a < b <= len(self.content):
            raise ValueError("Invalid response-memory span")
        return a,b

    def slots(self,span=None):
        a,b = self._bounds(span)
        values,g,s = self.content[a:b],self.gradients[a:b],self.support[a:b]
        def conditioned(weights):
            # Separate evidence content from response strength. A mean of
            # weighted vectors dilutes an isolated responsive sentence by 1/N.
            # RMS strength instead retains it at 1/sqrt(N), while preserving
            # singleton magnitude and the uniform-response case. A weak or
            # absent response must not turn an evidence slot into the question.
            # The content slot and textual task already carry those inputs.
            weights = weights.float()
            evidence = (values.float()*weights[:,None]).sum(0)/weights.sum().clamp_min(1e-8)
            strength = weights.square().mean().sqrt()
            return strength*evidence
        slots = [values.mean(0),conditioned(g),conditioned(s),conditioned(1-s)]
        if self.reading_risk is not None:
            r = self.reading_risk[a:b]
            slots.extend((conditioned(r.clamp_min(0)),conditioned((-r).clamp_min(0))))
        return torch.stack(slots).to(self.dtype).detach()

    def describe(self,span=None):
        a,b = self._bounds(span)
        return {"span":[a,b],"gradient_mean":float(self.gradients[a:b].mean()),
                "gradient_rms":float(self.gradients[a:b].square().mean().sqrt()),
                "support_mean":float(self.support[a:b].mean()),
                "support_rms":float(self.support[a:b].square().mean().sqrt()),
                "response_pooling":"rms_strength_source_only_v2",
                "reading_risk_mean":None if self.reading_risk is None else float(self.reading_risk[a:b].mean()),
                "slot_names":list(SLOT_NAMES[:len(self.slots(span))]),
                "slot_norms":self.slots(span).float().norm(dim=-1).cpu().tolist()}

def copy_cache(cache):
    return copy.deepcopy(cache)

def unpermute(probabilities, ordering):
    if sorted(ordering) != list(range(len(ordering))):
        raise ValueError("Invalid label permutation")
    result = torch.empty_like(probabilities)
    result[...,ordering] = probabilities
    return result

@dataclass
class Session:
    cache: object
    length: int
    logits: torch.Tensor
    gate: object = None
    events: list = field(default_factory=list)
    latent_records: list = field(default_factory=list)
    memory_records: list = field(default_factory=list)
    decision_records: list = field(default_factory=list)

def advance_latent(runner, state, count, top_k, temperature, stage,
                   anchors=None, response_mix=0., anchor_span=None):
    if not 0 <= response_mix <= 1:
        raise ValueError("Invalid direct response mixture")
    if response_mix and (anchors is None or anchors.ndim!=2 or not len(anchors)):
        raise ValueError("A direct mixture requires source anchors")
    for step in range(count):
        vector,ids,probs = soft_embedding(state.logits,runner.embedding,top_k,temperature,
                                         runner.special_ids)
        index = None
        if anchors is not None and response_mix:
            index = step % len(anchors)
            anchor = anchors[index].to(device=vector.device,dtype=torch.float32)[None,:]
            if anchor.shape != vector.shape:
                raise ValueError("Anchor/native embedding dimension mismatch")
            vector = ((1-response_mix)*vector.float()+response_mix*anchor).to(vector.dtype)
        state = runner.append_embeddings(state,vector[:,None,:])
        state.latent_records.append({
            "stage":stage,"ids":ids[0].tolist(),"probabilities":probs[0].tolist(),
            "embedding_norm":float(vector.float().norm()),
            "response_mix":response_mix if index is not None else 0.,
            "anchor_slot":SLOT_NAMES[index] if index is not None else None,
            "anchor_span":list(anchor_span) if anchor_span is not None else None})
    return state


def control_identity(question,text,span,style,memory):
    """Bind a continuous control to its actual source, plan and response anchors."""
    h = hashlib.sha256(json.dumps([question,text,list(span),style],
                                 ensure_ascii=False).encode())
    h.update(memory.slots(span).detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def bind_control(question,text,span,style,memory,records):
    """Lossless native-mixture specification, not a new fitted representation."""
    if not records or any(r['anchor_span']!=list(span) for r in records):
        raise ValueError('Continuous control must come from the selected span')
    return {'identity':control_identity(question,text,span,style,memory),
            'records':copy.deepcopy(records)}


def replay_control(runner,state,question,text,span,style,memory,control,count):
    """Inject the same vectors that were computed during expression selection.

    The fresh execution cache is retained. No text generation, new latent mixture,
    learned projection or textual reconstruction is involved in this handoff.
    """
    if memory is None or control.get('identity')!=control_identity(question,text,span,style,memory):
        raise ValueError('Continuous control source/plan/response identity mismatch')
    records = control['records']
    if len(records)!=count:
        raise ValueError('Continuous control must preserve the execution slot budget')
    anchors = memory.slots(span)
    for r in records:
        ids,probs = r['ids'],r['probabilities']
        if (r['anchor_span']!=list(span) or len(ids)!=len(probs) or not ids
                or any(type(i) is not int or not 0<=i<runner.embedding.weight.shape[0]
                       or i in runner.special_ids for i in ids)):
            raise ValueError('Invalid continuous control vocabulary or span')
        p = torch.tensor([probs],device=runner.device,dtype=torch.float32)
        if not torch.isfinite(p).all() or (p<0).any() or abs(float(p.sum())-1.)>1e-5:
            raise ValueError('Invalid continuous control probabilities')
        native = runner.embedding(torch.tensor([ids],device=runner.device))
        vector = (native.float()*p[...,None]).sum(-2).to(native.dtype)
        mix = r['response_mix']
        if not 0<=mix<=1:
            raise ValueError('Invalid continuous control mixture')
        if mix:
            if r['anchor_slot'] not in SLOT_NAMES[:len(anchors)]:
                raise ValueError('Invalid continuous control anchor')
            anchor = anchors[SLOT_NAMES.index(r['anchor_slot'])].float()[None,:]
            vector = ((1-mix)*vector.float()+mix*anchor).to(vector.dtype)
        state = runner.append_embeddings(state,vector[:,None,:])
        state.latent_records.append({**copy.deepcopy(r),'stage':'execution',
                                     'origin_stage':r['stage'],'replayed':True})
    return state
