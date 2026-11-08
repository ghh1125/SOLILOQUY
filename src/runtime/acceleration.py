"""Gradient checkpointing and exact current-state decision reuse."""

from contextlib import contextmanager, nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from src.core.gating import ACTIVE_GATE

def decoder_layers(model):
    return [m for m in model.modules() if hasattr(m, "mlp")
            and hasattr(m, "input_layernorm")
            and (hasattr(m, "self_attn") or hasattr(m, "linear_attn"))]

def requires_grad(value):
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if isinstance(value, (tuple, list)):
        return any(requires_grad(x) for x in value)
    if isinstance(value, dict):
        return any(requires_grad(x) for x in value.values())
    return False

@contextmanager
def recompute_decoder_layers(model, stats):
    """Original eval flags, dtype, arithmetic and RNG behavior are preserved."""
    layers = decoder_layers(model)
    if not layers:
        raise ValueError("No supported frozen decoder layers")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("This execution profile requires a frozen evaluation model")
    restored = []
    @contextmanager
    def recomputing():
        stats["layer_recomputations"] += 1
        yield
    try:
        for layer in layers:
            own = "forward" in layer.__dict__
            saved = layer.__dict__.get("forward")
            original = layer.forward
            def wrapped(*args, _original=original, **kwargs):
                # Do not checkpoint gate observations, generation caches or
                # reading-strength derivatives. Only the ungated graph qualifies.
                if not torch.is_grad_enabled() or ACTIVE_GATE.get() is not None:
                    return _original(*args, **kwargs)
                if kwargs.get("past_key_values") is not None or kwargs.get("use_cache", False):
                    return _original(*args, **kwargs)
                if not requires_grad((args, kwargs)):
                    return _original(*args, **kwargs)
                stats["layer_checkpoints"] += 1
                return checkpoint(_original, *args, use_reentrant=False,
                                  preserve_rng_state=True,
                                  context_fn=lambda: (nullcontext(), recomputing()),
                                  **kwargs)
            layer.forward = wrapped
            restored.append((layer, own, saved))
        yield
    finally:
        for layer, own, saved in reversed(restored):
            if own:
                layer.forward = saved
            else:
                delattr(layer, "forward")

@contextmanager
def recompute_input_gradients():
    """Scope the change to the full input-gradient call, including backward."""
    from src.core.sensing import ReceiverResponse
    original = ReceiverResponse.gradients
    stats = {"gradient_calls": 0, "layer_checkpoints": 0, "layer_recomputations": 0}
    def wrapped(self, *args, **kwargs):
        if ACTIVE_GATE.get() is not None:
            return original(self, *args, **kwargs)
        stats["gradient_calls"] += 1
        with recompute_decoder_layers(self.runner.model, stats):
            return original(self, *args, **kwargs)
    ReceiverResponse.gradients = wrapped
    try:
        yield stats
    finally:
        ReceiverResponse.gradients = original

import copy
from contextvars import ContextVar
from src.core.gating import gated

_RECOMPUTING = ContextVar("reading_checkpoint_recompute", default=False)

@contextmanager
def recompute_reading_layers(model, stats):
    layers = decoder_layers(model)
    if not layers or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a supported frozen evaluation decoder")
    restored = []
    @contextmanager
    def replay():
        token = _RECOMPUTING.set(True)
        stats["reading_layer_recomputations"] += 1
        try:
            yield
        finally:
            _RECOMPUTING.reset(token)
    try:
        for layer in layers:
            own = "forward" in layer.__dict__
            saved = layer.__dict__.get("forward")
            original = layer.forward
            def wrapped(*args, _original=original, _layer=layer, **kwargs):
                spec = ACTIVE_GATE.get()
                if not torch.is_grad_enabled() or spec is None:
                    return _original(*args, **kwargs)
                if kwargs.get("past_key_values") is not None or kwargs.get("use_cache", False):
                    return _original(*args, **kwargs)
                input_grad = requires_grad((args, kwargs))
                attention = getattr(_layer, "self_attn", None)
                gate_layer = getattr(getattr(attention, "config", None),
                                     "_attn_implementation", None) == "latent_document_gate"
                if not input_grad and not (gate_layer and spec.bias.requires_grad):
                    return _original(*args, **kwargs)
                # Bias is an explicit checkpoint input, including the first gated
                # layer whose hidden input may not require gradients.
                template = copy.copy(spec)
                observations_before = list(spec.observations)
                def call(bias, *values, **options):
                    local = copy.copy(template)
                    local.bias = bias
                    local.observations = list(observations_before)
                    with gated(local):
                        result = _original(*values, **options)
                    if not _RECOMPUTING.get():
                        spec.observations[:] = local.observations
                    return result
                stats["reading_layer_checkpoints"] += 1
                return checkpoint(call, spec.bias, *args, use_reentrant=False,
                    preserve_rng_state=True, context_fn=lambda: (nullcontext(), replay()), **kwargs)
            layer.forward = wrapped
            restored.append((layer, own, saved))
        yield
    finally:
        for layer, own, saved in reversed(restored):
            if own:
                layer.forward = saved
            else:
                delattr(layer, "forward")

@contextmanager
def recompute_both_response_gradients():
    from src.core.sensing import ReceiverResponse
    original = ReceiverResponse.reading_gradients
    with recompute_input_gradients() as stats:
        stats.update(reading_calls=0, reading_layer_checkpoints=0, reading_layer_recomputations=0)
        def wrapped(self, *args, **kwargs):
            stats["reading_calls"] += 1
            with recompute_reading_layers(self.runner.model, stats):
                return original(self, *args, **kwargs)
        ReceiverResponse.reading_gradients = wrapped
        try:
            yield stats
        finally:
            ReceiverResponse.reading_gradients = original


@contextmanager
def checkpoint_response_runtime(storage="cpu"):
    if storage not in ("cpu","device"):raise ValueError("Unsupported activation placement")
    from src.core.sensing import ReceiverResponse
    original=ReceiverResponse._forward
    stats={"gradient_forwards":0,"storage":storage}
    def forward(self,*args,**kwargs):
        # ChoiceResponse inherits this path. Keep all existing compact-response,
        # input geometry, dtype, gated layers and output features unchanged.
        previous=self.runner.response_activation_storage
        if torch.is_grad_enabled():
            stats["gradient_forwards"]+=1
            self.runner.response_activation_storage=storage
        try:return original(self,*args,**kwargs)
        finally:self.runner.response_activation_storage=previous
    ReceiverResponse._forward=forward
    try:
        with recompute_both_response_gradients() as checkpoint_stats:
            stats["checkpoints"]=checkpoint_stats
            yield stats
    finally:ReceiverResponse._forward=original

import hashlib, json, time, weakref
from types import SimpleNamespace
from src.core.editor import source_prompt, EVIDENCE_CUE, scope_options, STYLE_NAMES, EXPRESSION_GUIDANCE, plan_key, risk_adjusted_probabilities, condition_on_available_plans, propose_indices

_ACTIVE_MEMOS=ContextVar("exact_decision_readouts",default=None)

def state_key(editor,question,text,response,memory):
    h=hashlib.sha256()
    h.update(json.dumps([question,text,editor.config,
        [(p.start,p.end) for p in response.parts],response.scores],
        sort_keys=True,ensure_ascii=False).encode())
    for name in ("content","question","gradients","support","reading_risk"):
        value=getattr(memory,name,None)
        if value is None:h.update((name+":none").encode());continue
        h.update(str((name,str(value.dtype),tuple(value.shape))).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    h.update(str(getattr(memory,"dtype",None)).encode())
    return h.hexdigest()

class DecisionMemo:
    def __init__(self,editor,stats,retain_state=False):
        self.editor=weakref.proxy(editor);self.stats=stats
        self.key=None;self.saved_range=None;self.saved_styles={};self.live=None
        self.retain_state=retain_state;self.retained=None
    def bind(self,question,text,response,memory):
        began=time.perf_counter()
        key=state_key(self.editor,question,text,response,memory)
        self.stats["key_seconds"]+=time.perf_counter()-began
        if key!=self.key:
            self.key=key;self.saved_range=None;self.saved_styles={};self.retained=None
            self.stats["state_changes"]+=1
        self.args=(question,text,response,memory);self.live=None
    def build(self,spans,descriptions):
        if self.live is not None:return self.live
        if self.retained is not None:
            self.stats["retained_state_hits"]+=1
            self.live=self.retained
            return self.live
        self.stats["range_model_evaluations"]+=1
        e=self.editor;question,text,response,memory=self.args
        prompt,ranges=source_prompt(e.lm.tokenizer,question,text,response.parts,EVIDENCE_CUE)
        state=e._latent(e.lm.prefill(prompt,ranges,response.scores,
            e.config["gate"]["decision_beta"]),"evidence",memory)
        self.live=e.distribution(state,spans,descriptions,"range",memory)
        if self.retain_state:self.retained=self.live
        return self.live
    def range(self,spans,descriptions):
        geometry=(copy.deepcopy(spans),copy.deepcopy(descriptions))
        if self.saved_range is None or geometry!=self.saved_range[0]:
            canonical,p,ids=self.build(spans,descriptions)
            self.saved_range=(geometry,copy.deepcopy(canonical.decision_records),p.clone(),copy.deepcopy(ids))
            self.saved_styles={}
        else:self.stats["range_hits"]+=1
        _,records,p,ids=self.saved_range
        return SimpleNamespace(decision_records=copy.deepcopy(records)),p.clone(),copy.deepcopy(ids)
    def style(self,index,spans,descriptions,style_desc):
        if index not in self.saved_styles:
            self.stats["style_model_evaluations"]+=1
            canonical,_,ids=self.build(spans,descriptions)
            e=self.editor;memory=self.args[3]
            selected=e._commit(canonical,ids,descriptions,index,fork=True)
            styles,p,_=e.distribution(selected,list(STYLE_NAMES),style_desc,"expression",memory,spans[index])
            self.saved_styles[index]={"probabilities":p.clone(),"latent":copy.deepcopy(styles.latent_records),
                "memory_records":copy.deepcopy(styles.memory_records),
                "decisions":copy.deepcopy(styles.decision_records),
                "attention":copy.deepcopy(styles.gate.summary() if styles.gate else {})}
        else:self.stats["style_hits"]+=1
        return copy.deepcopy(self.saved_styles[index])

def _cached_propose(self,question,text,probe,response,memory,rejected,generator):
    cfg = self.config
    parts = response.parts
    spans,descriptions = scope_options(self.lm.tokenizer,text,parts,cfg)
    allowed_styles = [[plan_key(text,parts,span,s) not in rejected for s in STYLE_NAMES]
                      for span in spans]
    allowed_ranges = [any(values) for values in allowed_styles]
    if not any(allowed_ranges):
        return []
    memo = _ACTIVE_MEMOS.get()[self]
    canonical,p,ids = memo.range(spans,descriptions)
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
            style_readouts[i] = memo.style(i,spans,descriptions,style_desc)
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
    del canonical
    return plans[:cfg["selection"].get("max_candidates",1)]

@contextmanager
def reuse_decision_readouts(*,retain_state=False):
    from src.core.editor import LatentEditor
    original=LatentEditor._propose
    memos=weakref.WeakKeyDictionary()
    stats={"calls":0,"state_changes":0,"retained_state_hits":0,"range_hits":0,"style_hits":0,
           "range_model_evaluations":0,"style_model_evaluations":0,"key_seconds":0.}
    token=_ACTIVE_MEMOS.set(memos)
    def propose(self,question,text,probe,response,memory,rejected,generator):
        if memory is None or self.config.get("data",{}).get("format")!="quality":
            return original(self,question,text,probe,response,memory,rejected,generator)
        if getattr(getattr(self.lm,"model",None),"training",False):
            return original(self,question,text,probe,response,memory,rejected,generator)
        memo=memos.get(self)
        if memo is None:memo=memos[self]=DecisionMemo(self,stats,retain_state)
        stats["calls"]+=1;memo.bind(question,text,response,memory)
        try:return _cached_propose(self,question,text,probe,response,memory,rejected,generator)
        finally:
            memo.live=None
            memo.args=None
    LatentEditor._propose=propose
    try:yield stats
    finally:
        LatentEditor._propose=original
        memos.clear();_ACTIVE_MEMOS.reset(token)
