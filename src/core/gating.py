"""Parameter-free document-mass-preserving attention, scoped to one forward."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import copy
import torch
import torch.nn.functional as F

ACTIVE_GATE = ContextVar("latent_document_gate",default=None)

@dataclass
class GateSpec:
    bias: torch.Tensor
    document: torch.Tensor
    active_start: torch.Tensor
    query_start: int = 0
    mode: str = "redistribute"
    chunk: int = 32
    observations: list = field(default_factory=list)
    skip_redundant_sdpa: bool = False

    def summary(self):
        if not self.observations:
            return {"observed_blocks":0}
        values = torch.stack(self.observations).mean(0).cpu().tolist()
        return dict(observed_blocks=len(self.observations),attention_total_variation=values[0],
                    document_mass_error=values[1],non_document_max_change=values[2])

@contextmanager
def gated(spec):
    token = ACTIVE_GATE.set(spec)
    try:
        yield
    finally:
        ACTIVE_GATE.reset(token)

def redistribute(logits, bias, document, mode="redistribute"):
    """Inputs broadcast over heads/queries; compute normalization in FP32."""
    x = logits.float()
    b = bias.float()
    if mode == "attenuate":
        return x + torch.where(document,b,torch.zeros_like(b))
    if mode != "redistribute":
        raise ValueError("Unknown attention intervention")
    original = torch.logsumexp(x.masked_fill(~document,-torch.inf),dim=-1,keepdim=True)
    tilted = torch.logsumexp((x+b).masked_fill(~document,-torch.inf),dim=-1,keepdim=True)
    available = torch.isfinite(original) & torch.isfinite(tilted)
    correction = torch.where(available,tilted-original,torch.zeros_like(original))
    return x + torch.where(document & available,b-correction,torch.zeros_like(x))

def attention(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, **kwargs):
    groups = query.shape[1]//key.shape[1]
    if groups != 1:
        key = key.repeat_interleave(groups,dim=1)
        value = value.repeat_interleave(groups,dim=1)
    scale = scaling if scaling is not None else query.shape[-1]**-0.5
    qlen,klen = query.shape[-2],key.shape[-2]
    mask = attention_mask
    if mask is not None:
        mask = mask[..., :klen]
    # Transformers supplies causal masks for cached multi-token appends.
    if mask is None and qlen != klen and qlen > 1:
        qpos = torch.arange(klen-qlen,klen,device=query.device)
        mask = torch.arange(klen,device=query.device)[None,:] <= qpos[:,None]
    def ordinary_attention():
        return F.scaled_dot_product_attention(query,key,value,attn_mask=mask,
            dropout_p=dropout,is_causal=mask is None and qlen == klen and qlen > 1,scale=scale)
    spec = ACTIVE_GATE.get()
    if spec is None:
        base = ordinary_attention()
        return base.transpose(1,2).contiguous(),None
    if query.shape[0] != spec.bias.shape[0]:
        raise ValueError("Gate batch identity mismatch")
    pad = klen-spec.bias.shape[-1]
    if pad < 0:
        raise ValueError("Gate source coordinates extend beyond attention keys")
    bias = F.pad(spec.bias.to(query.device),(0,pad))
    document = F.pad(spec.document.to(query.device),(0,pad))
    qpos = spec.query_start+torch.arange(qlen,device=query.device)
    active = qpos[None,:] >= spec.active_start.to(query.device)[:,None]
    indices = torch.where(active.any(0))[0]
    # Every active row is replaced below using the SAME FP32 gate arithmetic.
    # Cached appends generally contain only active rows. Avoid computing an
    # SDPA result that would be discarded in full. Keep the original path for
    # mixed prefixes and dropout (whose RNG effects must not be skipped).
    if spec.skip_redundant_sdpa and dropout == 0. and bool(active.all()):
        result = query.new_empty((*query.shape[:-1],value.shape[-1]))
    else:
        result = ordinary_attention().clone()
    for idx in indices.split(spec.chunk):
        if idx.numel() == 0:
            continue
        logits = torch.matmul(query[:,:,idx].float(),key.float().transpose(-2,-1))*scale
        if mask is None:
            visible = torch.arange(klen,device=query.device)[None,:] <= qpos[idx,None]
            logits = logits.masked_fill(~visible[None,None],-torch.inf)
        else:
            chosen = mask if mask.shape[-2] == 1 else mask[...,idx,:]
            if chosen.dtype == torch.bool:
                logits = logits.masked_fill(~chosen,-torch.inf)
            else:
                logits = logits+chosen
        doc = document[:,None,None,:]
        changed = redistribute(logits,bias[:,None,None,:],doc,spec.mode)
        enabled = active[:,None,idx,None]
        changed = torch.where(enabled,changed,logits)
        probabilities = changed.softmax(-1)
        result[:,:,idx] = torch.matmul(probabilities.to(value.dtype),value)
        if len(spec.observations) < 32:
            old = logits.softmax(-1)
            difference = probabilities-old
            metrics = torch.stack((
                difference.abs().sum(-1).mean()/2,
                (difference*doc).sum(-1).abs().max(),
                difference.masked_fill(doc,0).abs().max()))
            spec.observations.append(metrics.detach())
    return result.transpose(1,2).contiguous(),None

def install(model, layers=2):
    """Other layers continue to use SDPA. No monkey-patch of another process/model."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register("latent_document_gate",attention)
    modules = [m for m in model.modules() if hasattr(m,"q_proj") and hasattr(m,"k_proj")
               and hasattr(m,"v_proj") and hasattr(m,"config") and hasattr(m,"layer_idx")]
    if len(modules) < layers:
        raise ValueError("Not enough full-attention layers for the requested gate")
    for module in modules[-layers:]:
        module.config = copy.copy(module.config)
        module.config._attn_implementation = "latent_document_gate"
    return [int(m.layer_idx) for m in modules[-layers:]]
