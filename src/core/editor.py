"""Response-conditioned latent scope/style selection and separately gated rewriting."""
import copy
import hashlib
import math
import time
import torch
from src.core.latent import advance_latent, unpermute, ResponseMemory, SLOT_NAMES, replay_control
from src.core.prompts import source_prompt, execution_prompt, EVIDENCE_CUE, RANGE_CUE, STYLE_CUE, MEMORY_CUES
from src.core.strategies import EXPRESSION_GUIDANCE, STYLE_NAMES
from src.utils.text import segments, candidate_ranges, splice
from src.core.sensing import ReceiverResponse
from src.core.scope import source_parts, options as scope_options, cue as scope_cue

def risk_adjusted_probabilities(probabilities,losses,strength,scale):
    """Bounded correction in canonical candidate coordinates, NOT a value head."""
    p = torch.as_tensor(probabilities,dtype=torch.float32)
    d = torch.as_tensor(losses,dtype=torch.float32,device=p.device)
    if p.shape != d.shape or scale <= 0 or strength < 0 or not torch.isfinite(d).all():
        raise ValueError("Invalid range-risk correction")
    if not torch.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Invalid proposal probabilities")
    bias = -strength*torch.tanh(d/scale)
    return (p.clamp_min(1e-30).log()+bias).softmax(-1),bias

def propose_indices(probabilities,count,allowed,generator):
    """Model mode, then conditional sampling WITHOUT replacement; never enumerate."""
    p = torch.as_tensor(probabilities,dtype=torch.float32,device="cpu").clone()
    mask = torch.as_tensor(allowed,dtype=torch.bool,device="cpu").clone()
    if p.shape != mask.shape or not torch.isfinite(p).all() or (p<0).any() or p.sum()<=0:
        raise ValueError("Invalid candidate distribution")
    # Finite LM logits have positive mathematical softmax mass. Preserve that
    # support if FP32 rounded tiny alternatives to zero before failure masking.
    p.clamp_min_(torch.finfo(p.dtype).tiny)
    draws = []
    for draw in range(min(count,int(mask.sum()))):
        weights = p.masked_fill(~mask,0.)
        if weights.sum() <= 0:
            raise ValueError("No probability mass on untried candidates")
        weights /= weights.sum()
        index = int(weights.argmax()) if draw==0 else int(torch.multinomial(
            weights,1,replacement=False,generator=generator))
        draws.append({"index":index,"mode":"greedy" if draw==0 else "conditional_sample",
                      "conditional_probability":float(weights[index])})
        mask[index] = False
    return draws

def plan_key(text,parts,span,style):
    return (hashlib.sha256(text.encode()).hexdigest(),parts[span[0]].start,
            parts[span[1]-1].end,style)

def condition_on_available_plans(probabilities,text,parts,spans,rejected,distributions):
    """Exact hierarchical conditioning on unfailed plans at this source state.

    Unvisited scopes have available mass one. Visited scopes use their current
    unmasked style distribution; no extra rewrite is generated or scored.
    Sum available probabilities directly to preserve tiny residual support.
    """
    p = torch.as_tensor(probabilities,dtype=torch.float32)
    if p.ndim!=1 or len(p)!=len(spans) or not torch.isfinite(p).all() or (p<0).any() or p.sum()<=0:
        raise ValueError('Invalid scope probabilities for failure conditioning')
    masses = []
    for span in spans:
        keys = [plan_key(text,parts,span,s) for s in STYLE_NAMES]
        allowed = [key not in rejected for key in keys]
        if all(allowed):
            masses.append(1.);continue
        if not any(allowed):
            masses.append(0.);continue
        distribution = distributions.get(keys[0][:-1])
        if distribution is None or set(distribution)!=set(STYLE_NAMES):
            raise ValueError('Failed scope is missing its unmasked style distribution')
        values = [float(distribution[s]) for s in STYLE_NAMES]
        if any(not math.isfinite(v) or v<0 for v in values) or sum(values)<=0:
            raise ValueError('Invalid failed-scope style distribution')
        masses.append(sum(v for v,ok in zip(values,allowed) if ok)/sum(values))
    if all(value==1. for value in masses):
        return p,masses  # Exact unchanged first-plan probabilities.
    mass = torch.tensor(masses,dtype=p.dtype,device=p.device)
    conditioned = p.clamp_min(torch.finfo(p.dtype).tiny)*mass
    if conditioned.sum()<=0:
        raise ValueError('No probability mass on available plans')
    return conditioned/conditioned.sum(),masses

def select_candidate(candidates):
    eligible = [i for i,c in enumerate(candidates) if c["eligible"]]
    return min(eligible,key=lambda i:(candidates[i]["candidate_tokens"],
        -(candidates[i]["margin_candidate"] or 0.),i)) if eligible else None

def accept_edit(previous,original,candidate,settings):
    if not settings["enabled"]:
        return True
    floor = previous-settings["threshold"]
    if settings["cumulative"]:
        floor = max(floor,original-settings["threshold"])
    return candidate >= floor

class LatentEditor:
    def __init__(self,compressor,receiver,config):
        self.lm,self.receiver,self.config = compressor,receiver,config
        self.sensing = ReceiverResponse(receiver,config["sensing"],
            answer_format=config.get('evaluation',{}).get('answer_format','qa'),
            segmenter=lambda text: source_parts(self.lm.tokenizer,text,self.config))

    def _latent(self,state,stage,memory=None,span=None):
        c = self.config["latent"]
        count = c["steps"] if self.config["rung"] == "latent" else 0
        anchors = memory.slots(span) if memory is not None else None
        bounds = memory._bounds(span) if memory is not None else None
        mix = c["response_mix"] if memory is not None else 0.
        return advance_latent(self.lm,state,count,c["top_k"],c["temperature"],stage,
                              anchors,mix,bounds)

    def _memory_chunks(self,memory,span,title):
        chunks = ["\n"+title+"\n"]
        for cue,vector in zip(MEMORY_CUES,memory.slots(span)):
            chunks.extend((cue,vector[None,None,:],"\n"))
        return chunks

    def _option_chunks(self,choices,descriptions,order,labels,stage,memory,span):
        chunks,records = [],[]
        if memory is not None and stage=="expression":
            if span is None:
                raise ValueError("Expression choice needs its selected source span")
            chunks += self._memory_chunks(memory,span,"Evidence for the selected span")
            records.append({"stage":stage,**memory.describe(span)})
        for j,i in enumerate(order):
            chunks.append(f"\n{labels[j]}: {descriptions[i]}\n")
            if memory is not None and stage=="range":
                chunks += self._memory_chunks(memory,choices[i],"Evidence for this candidate")
                records.append({"stage":stage,"label":labels[j],"candidate_index":i,
                                **memory.describe(choices[i])})
        chunks.append("\n"+(scope_cue(self.config) if stage=="range" else STYLE_CUE))
        return chunks,records

    def distribution(self,state,choices,descriptions,stage,memory=None,span=None):
        if not choices or len(choices)!=len(descriptions) or stage not in {"range","expression"}:
            raise ValueError("Invalid decision alternatives")
        readout_cue = f"\nSelect one listed option. {stage.title()} label:"
        labels,token_ids = self.lm.label_ids(len(choices),readout_cue)
        orderings = [list(range(len(choices)))]
        if self.config["selection"]["orderings"]==2 and len(choices)>1:
            orderings.append(list(reversed(orderings[0])))
        distributions,canonical = [],None
        for turn,order in enumerate(orderings):
            branch = self.lm.fork(state,self.config["execution"]["cache_branch"])
            if memory is None:
                # Preserve the existing plain-label path for ladder controls.
                table = "\n".join(f"{labels[j]}: {descriptions[i]}" for j,i in enumerate(order))
                cue = scope_cue(self.config) if stage=="range" else STYLE_CUE
                branch = self.lm.append_text(branch,"\n"+table+"\n"+cue)
            else:
                chunks,records = self._option_chunks(choices,descriptions,order,labels,stage,memory,span)
                branch = self.lm.append_mixed(branch,chunks)
                branch.memory_records.extend(records)
            branch = self._latent(branch,stage,memory,span if stage=="expression" else None)
            branch = self.lm.append_text(branch,readout_cue)
            probability = branch.logits[0,token_ids].float().softmax(-1)
            if not torch.isfinite(probability).all():
                raise ValueError("Nonfinite decision probabilities")
            distributions.append(unpermute(probability,order))
            if turn==0:
                canonical = branch
        probability = torch.stack(distributions).mean(0)
        ranked = probability.sort(descending=True).values
        canonical.decision_records.append({
            "stage":stage,"probabilities":probability.cpu().tolist(),"selected_index":None,
            "top1_probability":float(ranked[0]),
            "top1_top2_gap":float(ranked[0]-ranked[1]) if len(ranked)>1 else None,
            "entropy":float(-(probability*probability.clamp_min(1e-30).log()).sum()),
            "ordering_probabilities":[p.cpu().tolist() for p in distributions],
            "direct_response":memory is not None})
        return canonical,probability.cpu(),token_ids

    def _commit(self,state,token_ids,descriptions,index,fork=False):
        if fork:
            state = self.lm.fork(state,self.config["execution"]["cache_branch"])
        state.decision_records[-1] = {**state.decision_records[-1],"selected_index":index}
        state = self.lm.append_ids(state,[token_ids[index]])
        return self.lm.append_text(state,"\nSelected option: "+descriptions[index]+"\n")

    def choose(self,state,choices,descriptions,stage,memory=None,span=None):
        canonical,p,token_ids = self.distribution(state,choices,descriptions,stage,memory,span)
        selected = int(p.argmax())
        return choices[selected],self._commit(canonical,token_ids,descriptions,selected),p.tolist()

    def _propose(self,question,text,probe,response,memory,rejected,generator):
        cfg = self.config
        parts = response.parts
        spans,descriptions = scope_options(self.lm.tokenizer,text,parts,cfg)
        allowed_styles = [[plan_key(text,parts,span,s) not in rejected for s in STYLE_NAMES]
                          for span in spans]
        allowed_ranges = [any(values) for values in allowed_styles]
        if not any(allowed_ranges):
            return []
        prompt,ranges = source_prompt(self.lm.tokenizer,question,text,parts,EVIDENCE_CUE)
        state = self._latent(self.lm.prefill(prompt,ranges,response.scores,
                             cfg["gate"]["decision_beta"]),"evidence",memory)
        canonical,p,ids = self.distribution(state,spans,descriptions,"range",memory)
        risk_record = None
        if cfg["selection"].get("risk_strength",0.) > 0:
            budget = cfg["selection"]["range_soft_checks"]
            checks = sorted((i for i,ok in enumerate(allowed_ranges) if ok),
                            key=lambda i:-float(p[i]))[:budget]
            losses,sources = self.sensing.range_risks(question,text,probe,response,spans,checks)
            adjusted,bias = risk_adjusted_probabilities(p,losses,cfg["selection"]["risk_strength"],
                                                       cfg["sensing"]["normalizer"])
            risk_record = {"losses":losses,"sources":sources,"bias":bias.tolist(),
                           "native_probabilities":p.tolist(),"probabilities":adjusted.tolist()}
            p = adjusted
        # Per-call readout reuse only. A different gradient condition or replay
        # must recompute these probabilities from its own current latent state.
        style_readouts = {}
        style_desc = [s+': '+EXPRESSION_GUIDANCE[s] for s in STYLE_NAMES]
        def read_styles(i):
            if i not in style_readouts:
                selected_range = self._commit(canonical,ids,descriptions,i,fork=True)
                styles,sp,_ = self.distribution(selected_range,list(STYLE_NAMES),style_desc,
                                                  'expression',memory,spans[i])
                style_readouts[i] = {'probabilities':sp,'latent':list(styles.latent_records),
                    'memory_records':list(styles.memory_records),
                    'decisions':[dict(r) for r in styles.decision_records],
                    'attention':styles.gate.summary() if styles.gate else {}}
                del selected_range,styles
            return style_readouts[i]
        conditioning = None
        if cfg['selection'].get('condition_failed_plans',False):
            failed_distributions = {}
            refreshed = []
            for i,allowed in enumerate(allowed_styles):
                if any(allowed) and not all(allowed):
                    values = read_styles(i)['probabilities'].tolist()
                    key = plan_key(text,parts,spans[i],STYLE_NAMES[0])[:-1]
                    failed_distributions[key] = dict(zip(STYLE_NAMES,values))
                    refreshed.append(i)
            before_conditioning = p.tolist()
            p,masses = condition_on_available_plans(p,text,parts,spans,rejected,
                                                     failed_distributions)
            conditioning = {'available_style_mass':masses,
                'unconditioned_scope_probabilities':before_conditioning,
                'conditioned_scope_probabilities':p.tolist(),
                'refreshed_failed_scope_indices':refreshed}
        canonical.decision_records[-1].update(proposal_probabilities=p.tolist(),risk=risk_record,
                                               failure_conditioning=conditioning)
        draws = propose_indices(p,cfg["selection"].get("range_proposals",1),allowed_ranges,generator)
        plans = []
        for rd in draws:
            i = rd["index"]
            info = read_styles(i)
            sp = info['probabilities']
            for sd in propose_indices(sp,cfg["selection"].get("styles_per_range",1),
                                      allowed_styles[i],generator):
                j = sd["index"]
                # No need to materialize a decision KV branch after this discrete
                # readout. Execution starts with an independent source cache.
                decisions = [dict(r) for r in info['decisions']]
                decisions[-2] = {**canonical.decision_records[-1],'selected_index':i}
                decisions[-1]["selected_index"] = j
                plans.append({"span":list(spans[i]),"style":STYLE_NAMES[j],
                    "range_draw":rd,"style_draw":sd,"range_candidates":spans,
                    "range_probabilities":p.tolist(),
                    "style_probabilities":dict(zip(STYLE_NAMES,sp.tolist())),
                    "range_risk":risk_record,"latent":info['latent'],
                    "failure_conditioning":conditioning,
                    "memory_records":info['memory_records'],"decisions":decisions,
                    "decision_attention":info['attention']})
        if conditioning is not None:
            conditioning['style_readout_count'] = len(style_readouts)
        del state,canonical
        return plans[:cfg["selection"].get("max_candidates",1)]

    def _generate(self,state,span,style):
        # The complete range/style task is already in the user turn, and the
        # native assistant generation boundary has just been appended.
        return self.lm.generate(state,self.config["editing"]["rewrite_tokens"])

    def _execute(self,question,text,parts,scores,memory,plan,body_beta,execution_latent,
                 *,latent_control=None):
        if latent_control is not None and not execution_latent:
            raise ValueError('Continuous handoff requires execution latent slots')
        span,style = tuple(plan["span"]),plan["style"]
        prefix,suffix,ranges = execution_prompt(self.lm.tokenizer,question,text,parts,
                                                span,style,EXPRESSION_GUIDANCE[style],
                                                profile=self.config['editing'].get('prompt_profile','task_guided'))
        state = self.lm.prefill(prefix,ranges,scores,body_beta)
        prefill = state.gate.summary() if state.gate else {}
        if state.gate:
            state.gate.observations.clear()
        if execution_latent:
            if memory is not None:
                state = self.lm.append_mixed(state,self._memory_chunks(
                    memory,span,"Evidence for executing this particular plan"))
            if latent_control is None:
                state = self._latent(state,"execution",memory,span)
            else:
                state = replay_control(self.lm,state,question,text,span,style,memory,
                                       latent_control,self.config['latent']['steps'])
        state = self.lm.append_text(state,suffix)
        replacement,finished,_,state = self._generate(state,span,style)
        record = {**plan,"replacement":replacement,"completed":finished,
                  "body_cache_fresh":True,"body_prefill_attention":prefill,
                  "execution_input":"user_control_before_assistant_v1",
                  "execution_prompt_profile":self.config['editing'].get('prompt_profile','task_guided'),
                  "execution_latent":list(state.latent_records),
                  "attention":state.gate.summary() if state.gate else {}}
        if latent_control is not None:
            record['latent_control'] = latent_control
        del state
        return record

    def compress(self,question,text,*,probe=None,replay=None,observer=None,round_limit=None):
        """Normal editing, or an exact one-state replay for the paired audit.

        The optional observer receives only policy state/output, never gold.
        No audit option changes the default run path or random draw order.
        """
        cfg,rung = self.config,self.config["rung"]
        traces,unchanged,rejections = [],0,0
        rejected = set()
        # A per-call memo, only for a completed exact identity under the
        # deterministic single-plan policy. It is not a stop decision: budgets,
        # counters and trace rows still advance normally. Audits always execute.
        reuse_identity = (cfg['execution'].get('reuse_unchanged_state',False)
            and not cfg['guard']['enabled'] and observer is None and replay is None
            and all(cfg['selection'].get(k,1)==1 for k in
                    ('max_candidates','range_proposals','styles_per_range')))
        identity_memo = None
        # Per-question RNG also makes resumed runs independent of earlier examples.
        identity = f"{cfg.get('seed',0)}\0{question}\0{text}".encode()
        seed = int.from_bytes(hashlib.sha256(identity).digest()[:8],"big") % (2**63-1)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        multiple = (cfg["selection"].get("max_candidates",1)>1 or
                    cfg["sensing"].get("directional",False))
        if probe is None and rung!="plain":
            probe = self.sensing.make_probe(question,text)
        first_round = 0
        if replay is not None:
            if probe is None or replay["text"] != text:
                raise ValueError("Replay requires the fixed original probe and exact current text")
            first_round = replay["round_index"]
            if not 0 <= first_round < cfg["editing"]["max_rounds"]:
                raise ValueError("Replay round is outside the original edit budget")
            unchanged,rejections = replay["unchanged"],replay["rejections"]
            rejected = {tuple(item) for item in replay["rejected"]}
            seed = replay["proposal_seed"]
            generator.set_state(torch.tensor(replay["rng_state"],dtype=torch.uint8))
        if round_limit is not None and (type(round_limit) is not int or round_limit < 1):
            raise ValueError("Positive replay round limit required")
        probe_meta = None if probe is None else {
            "kind":probe.kind,"layers":probe.layers,"response_norms":probe.response_norms,
            "initial_support":probe.baseline,"decoded_answer":False,"gold_used":False,
            "soft_response_positions":len(probe.continuation)+1,
            "completion_mass":probe.completion_mass}
        last_round = cfg["editing"]["max_rounds"]
        if round_limit is not None:
            last_round = min(last_round,first_round+round_limit)
        for round_id in range(first_round,last_round):
            audit_state = None
            if observer is not None:
                audit_state = {"text":text,"round_index":round_id,
                    "unchanged":unchanged,"rejections":rejections,
                    "rejected":[list(item) for item in sorted(rejected)],
                    "proposal_seed":seed,"rng_state":generator.get_state().tolist()}
            started = time.perf_counter()
            state_key = (text,tuple(sorted(rejected)))
            if reuse_identity and identity_memo is not None and identity_memo[0]==state_key:
                trace = copy.deepcopy(identity_memo[1])
                trace.pop('termination',None)
                trace.update(round=round_id+1,reused_computation_from_round=identity_memo[1]['round'])
                if trace['sensing'] is not None:
                    trace['sensing'].update(seconds=0.,reused_computation=True)
                rejections += 1
                unchanged += 1
                if rejections>=cfg['guard']['max_rejections']:
                    trace['termination']='consecutive_rejections'
                elif unchanged>=cfg['editing']['max_unchanged']:
                    trace['termination']='unchanged'
                trace['seconds']=time.perf_counter()-started
                traces.append(trace)
                if 'termination' in trace:break
                continue
            response = None if rung=="plain" else self.sensing.measure(question,text,probe)
            parts = segments(text) if response is None else response.parts
            if not parts:
                break
            before = self.receiver.count(text)
            trace = {"round":round_id+1,"before_tokens":before,"proposal_seed":seed,
                     "rung":rung,"sensing":None if response is None else response.details}
            if response is not None:
                trace.update(segment_scores=response.scores,segment_deltas=response.deltas,
                             checked=response.checked,margin_before=response.baseline)
            active = rung in {"gated","choice","latent"}
            decision_beta = cfg["gate"]["decision_beta"] if active else 0.
            body_beta = cfg["gate"]["body_beta"] if active else 0.
            scores = [0.]*len(parts) if response is None else response.scores
            memory = None
            if rung=="latent" and cfg["latent"].get("direct_response",False):
                memory = ResponseMemory.from_response(self.lm,question,text,response)
                trace["response_memory"] = memory.describe()
            plans = []
            if rung=="plain":
                plans = [{"span":[0,len(parts)],"style":"concise"}]
            elif rung in {"pruning","ranked","gated"}:
                ranking = sorted(range(len(parts)),key=lambda i:(
                    (response.deltas[i] if response.deltas[i] is not None else response.scores[i])/
                    max(1,self.receiver.count(text[parts[i].start:parts[i].end])),i))
                remaining = [i for i in ranking if plan_key(text,parts,(i,i+1),"concise") not in rejected]
                if remaining:
                    plans = [{"span":[remaining[0],remaining[0]+1],"style":"concise"}]
            elif multiple:
                plans = self._propose(question,text,probe,response,memory,rejected,generator)
            else:
                # Legacy single-candidate ladder; failures are excluded here too.
                all_spans,all_descriptions = scope_options(self.lm.tokenizer,text,parts,cfg)
                available = [(a,description) for a,description in zip(all_spans,all_descriptions)
                    if any(plan_key(text,parts,a,s) not in rejected for s in STYLE_NAMES)]
                candidates = [a for a,_ in available]
                descriptions = [description for _,description in available]
                if candidates:
                    prompt,ranges = source_prompt(self.lm.tokenizer,question,text,parts,EVIDENCE_CUE)
                    state = self._latent(self.lm.prefill(prompt,ranges,scores,decision_beta),"evidence",memory)
                    span,state,scope_p = self.choose(state,candidates,
                        descriptions,"range",memory)
                    styles = [s for s in STYLE_NAMES if plan_key(text,parts,span,s) not in rejected]
                    style,state,style_p = self.choose(state,styles,
                        [name+": "+EXPRESSION_GUIDANCE[name] for name in styles],"expression",memory,span)
                    plans = [{"span":list(span),"style":style,"range_candidates":candidates,
                        "range_probabilities":scope_p,"style_probabilities":dict(zip(styles,style_p)),
                        "latent":list(state.latent_records),"memory_records":list(state.memory_records),
                        "decisions":list(state.decision_records),
                        "decision_attention":state.gate.summary() if state.gate else {}}]
                    del state
            plans = [p for p in plans if plan_key(text,parts,p["span"],p["style"]) not in rejected]
            if not plans:
                trace.update(termination="no_untried_plan",candidates=[],accepted=False,
                             after_tokens=before,seconds=time.perf_counter()-started)
                traces.append(trace)
                if observer is not None:
                    observer(audit_state,text,trace)
                break
            if len(plans)>4 or len({(tuple(p["span"]),p["style"]) for p in plans})!=len(plans):
                raise RuntimeError("Candidate budget or unique-plan invariant violated")
            candidates = []
            for plan in plans:
                if rung=="pruning":
                    record = {**plan,"replacement":"","completed":True}
                else:
                    record = self._execute(question,text,parts,scores,memory,plan,body_beta,
                                           execution_latent=multiple and rung=="latent")
                candidate = splice(text,parts,record["span"],record["replacement"])
                record.update(candidate_text=candidate,valid=record["completed"] and bool(candidate.strip()),
                              candidate_tokens=self.receiver.count(candidate),margin_candidate=None,
                              decision_beta=decision_beta,body_beta=body_beta)
                candidates.append(record)
            # In guidance-only mode the response informs the NEXT state. It is
            # never queried here to veto a completed replacement.
            quality_checked = probe is not None and cfg["guard"]["enabled"]
            # Historical guarded controls reuse identical texts' scores.
            texts = list(dict.fromkeys(c["candidate_text"] for c in candidates if c["valid"]))
            measured = self.sensing.score_many(question,texts,probe) if quality_checked and texts else []
            if quality_checked and len(measured)!=len(texts):
                raise RuntimeError("Candidate score alignment mismatch")
            values = dict(zip(texts,measured))
            for c in candidates:
                value = values.get(c["candidate_text"])
                c["margin_candidate"] = value if value is not None and math.isfinite(value) else None
                quality = c["valid"] and (not quality_checked or value is not None and math.isfinite(value)
                    and accept_edit(response.baseline,probe.baseline,value,cfg["guard"]))
                shorter = c["candidate_tokens"] < before
                c.update(quality_checked=quality_checked,quality_passed=quality if quality_checked else None,
                         shorter=shorter,eligible=quality and shorter,selected=False)
                if not c["valid"]:
                    reason = "unfinished" if not c["completed"] else "empty_article"
                elif quality_checked and (value is None or not math.isfinite(value)):
                    reason = "nonfinite_margin"
                elif not quality:
                    reason = "margin_drop"
                elif not shorter:
                    reason = "not_shorter"
                else:
                    reason = None
                c["rejection_reason"] = reason
                # A completed identity rewrite is not an execution failure.
                # In guidance-only mode, excluding it would force a lower-ranked
                # style on the same text. Keep it available without applying an
                # edit or changing the existing attempt/unchanged limits.
                if not c["eligible"] and not (not quality_checked and c["valid"] and c["candidate_text"] == text):
                    rejected.add(plan_key(text,parts,c['span'],c['style']))
            selected = select_candidate(candidates)
            if selected is not None:
                chosen = candidates[selected]
                chosen["selected"] = True
                text = chosen["candidate_text"]
                unchanged,rejections = 0,0
                rejected.clear()
            else:
                rejections += 1
                unchanged = unchanged+1 if all(c["candidate_text"]==text for c in candidates) else 0
                chosen = candidates[0]  # Compatibility fields only; not an accepted plan.
            trace.update(chosen)
            trace.update(candidates=candidates,candidate_count=len(candidates),selected_candidate=selected,
                         accepted=selected is not None,after_tokens=self.receiver.count(text),
                         seconds=time.perf_counter()-started)
            identity_memo = ((state_key,copy.deepcopy(trace)) if reuse_identity
                and selected is None and len(candidates)==1 and chosen['valid']
                and chosen['candidate_text']==text
                and (text,tuple(sorted(rejected)))==state_key else None)
            traces.append(trace)
            del memory
            if rejections>=cfg["guard"]["max_rejections"]:
                trace["termination"] = "consecutive_rejections"
            elif unchanged>=cfg["editing"]["max_unchanged"]:
                trace["termination"] = "unchanged"
            if observer is not None:
                observer(audit_state,text,trace)
            if "termination" in trace:
                break
        return text,traces,probe_meta
