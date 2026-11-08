"""Strict JSON configuration; all paths resolve from the project, never CWD."""
import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNG_NAMES = ("plain", "pruning", "ranked", "gated", "choice", "latent")

def merge(base, overlay):
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out

def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError("Configuration inheritance cycle")
    seen.add(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    parent = cfg.pop("extends", None)
    if parent:
        cfg = merge(load_config(path.parent / parent, seen), cfg)
    validate(cfg)
    return cfg

def validate(c):
    allowed = {"rung","models","data","output","seed","sensing","gate","latent",
               "editing","evaluation","execution","selection","guard"}
    if set(c)-allowed:
        raise ValueError(f"Unknown config sections: {set(c)-allowed}")
    if c["rung"] not in RUNG_NAMES:
        raise ValueError("Unknown ladder rung")
    gpu_devices=set()
    for role in ("receiver", "compressor"):
        m = c["models"][role]
        if not Path(m["path"]).is_absolute() or not Path(m["path"]).is_dir():
            raise ValueError(f"Use an existing absolute local model path: {role}")
        if m.get("allow_download", False):
            raise ValueError("Downloads are forbidden")
        devices=m.get('devices',[m['device']])
        if not isinstance(devices,list) or not devices or len(set(devices))!=len(devices):
            raise ValueError('Model devices must be a nonempty list of distinct devices')
        gpu_devices.update(d for d in devices if d.startswith('cuda:'))
    if len(gpu_devices)>4:raise ValueError('The compressor and receiver may use at most four GPUs together')
    data_path=Path(c['data']['path'])
    exists=data_path.is_file()
    if c['data'].get('format','rag') not in ('rag','quality'):
        raise ValueError('This release supports RAG and QuALITY only')
    if not data_path.is_absolute() or not exists:
        raise ValueError("Dataset must be an existing absolute local file, or an official tool-environment directory")
    if c["sensing"]["mode"] not in {"loo","gradient","hybrid"}:
        raise ValueError("Unknown response mode")
    if c["sensing"]["batch_size"] < 1:
        raise ValueError("Positive sensing batch size required")
    if set(c["sensing"])-{"mode","batch_size","soft_budget","hard_budget",
                          "normalizer","directional","reading_epsilon"}:
        raise ValueError("Unknown sensing field")
    if not 0 < c["sensing"]["reading_epsilon"] <= 1:
        raise ValueError("Reading epsilon must be in (0,1]")
    if c["sensing"]["directional"] and c["sensing"]["mode"] not in {"gradient","hybrid"}:
        raise ValueError("Directional sensing requires gradient/hybrid mode")
    if set(c["gate"])-{"decision_beta","body_beta","layers","query_chunk"}:
        raise ValueError("Unknown gate field; use separate decision_beta and body_beta")
    if not all(0 <= c["gate"][key] <= 4 for key in ("decision_beta","body_beta")) or c["gate"]["layers"] < 1:
        raise ValueError("Invalid gate parameters")
    if c["latent"]["top_k"] < 1 or c["latent"]["temperature"] <= 0:
        raise ValueError("Invalid latent sampler")
    if not 0 <= c["latent"]["response_mix"] <= 1:
        raise ValueError("Invalid direct response mixture")
    if c["latent"]["direct_response"]:
        if c["rung"]!="latent" or c["sensing"]["mode"] not in {"gradient","hybrid"}:
            raise ValueError("Direct latent requires gradient/hybrid sensing and latent editing")
        if c["latent"]["steps"] < 2 or c["latent"]["response_mix"] <= 0:
            raise ValueError("Direct latent requires at least two steps and positive response_mix")
    if not 0 <= c["sensing"]["hard_budget"] <= c["sensing"]["soft_budget"]:
        raise ValueError("Hard probe budget must fit inside the soft probe budget")
    if c["latent"]["steps"] < 0 or c["latent"]["steps"] > 128:
        raise ValueError("Invalid latent step count")
    if c["selection"]["orderings"] not in (1,2):
        raise ValueError("Use one or two label orderings")
    selection = c["selection"]
    if set(selection)-{"orderings","max_ranges","max_candidates","range_proposals",
                        "styles_per_range","risk_strength","range_soft_checks","condition_failed_plans","scope_profile"}:
        raise ValueError("Unknown selection field")
    if selection.get('scope_profile','standard') not in ('standard','long_budgeted'):
        raise ValueError('Unknown range-selection task profile')
    if selection.get('scope_profile') == 'long_budgeted':
        if c['rung'] != 'latent':
            raise ValueError('Budgeted long ranges require the latent selection path')
        if c['data'].get('format') != 'quality':
            raise ValueError('Budgeted long ranges are opt-in for long/task inputs only')
        if type(c['editing']['rewrite_tokens']) is not int or c['editing']['rewrite_tokens'] < 2:
            raise ValueError('Long ranges need source and EOS output headroom')
    if type(selection.get('condition_failed_plans',False)) is not bool:
        raise ValueError('Failure conditioning is an implementation switch, not a tunable weight')
    if selection.get('condition_failed_plans',False) and (
            c['rung']!='latent' or not c['latent']['direct_response'] or not c['sensing']['directional']
            or [selection[k] for k in ('max_candidates','range_proposals','styles_per_range')]!=[1,1,1]):
        raise ValueError('Failure conditioning requires the autonomous one-plan latent pipeline')
    for key,maximum in (("max_candidates",4),("range_proposals",2),("styles_per_range",2)):
        if type(selection[key]) is not int or not 1 <= selection[key] <= maximum:
            raise ValueError("Candidate sampling budget must be at most 2 ranges x 2 styles, total 4")
    if selection["range_proposals"]*selection["styles_per_range"] > selection["max_candidates"]:
        raise ValueError("Candidate factor budgets exceed the total budget")
    if not 0 <= selection["risk_strength"] <= 2 or type(selection["range_soft_checks"]) is not int or not 0 <= selection["range_soft_checks"] <= 2:
        raise ValueError("Invalid bounded range-risk configuration")
    if selection["risk_strength"] and not c["sensing"]["directional"]:
        raise ValueError("Range-risk correction requires directional sensing")
    if selection["max_candidates"]>1:
        if c["rung"]!="latent" or not c["latent"]["direct_response"] or not c["guard"]["enabled"]:
            raise ValueError("Multiple candidates require direct latent editing and the receiver guard")
    if c["sensing"]["directional"] and c["latent"]["direct_response"] and c["latent"]["steps"] < 6:
        raise ValueError("Directional direct latent requires all six evidence slots")
    if not 1 <= c["selection"]["max_ranges"] <= 16:
        raise ValueError("At most sixteen labeled ranges supported")
    if not 1 <= c["editing"]["max_rounds"] <= 8:
        raise ValueError("Outer edit budget must be 1..8")
    if c['editing'].get('prompt_profile','task_guided') not in ('task_guided','rag_source_reencoding','rag_task_reencoding','rag_evidence_links','rag_identity_links','long_narrative','long_factual'):
        raise ValueError('Unknown execution prompt profile')
    if c["guard"]["threshold"] < 0 or c["guard"]["max_rejections"] < 1:
        raise ValueError("Invalid edit guard")
    if c["execution"]["cache_branch"] not in {"copy","recompute"}:
        raise ValueError("Unknown cache branch mode")
    if c['execution'].get('response_activation_storage','device') not in {'device','cpu'}:
        raise ValueError('Activation storage must be device or cpu')
    if type(c['execution'].get('compact_response',False)) is not bool:
        raise ValueError('Compact response execution must be boolean')
    if type(c['execution'].get('reuse_unchanged_state',False)) is not bool:
        raise ValueError('Unchanged-state reuse must be boolean')
    if type(c['execution'].get('full_coverage_windows',False)) is not bool:
        raise ValueError('Full-coverage windowing must be boolean')
    if c['evaluation'].get('answer_format','qa') not in ('qa','task'):
        raise ValueError('Unknown downstream task answer format')
    reader_profile = c['evaluation'].get('reader_profile','standard')
    if reader_profile != 'standard':
        raise ValueError('Unknown evaluation reader profile')
    if type(c["execution"].get("skip_redundant_sdpa",False)) is not bool:
        raise ValueError("Attention fast path must be a boolean execution option")
    if c["sensing"]["normalizer"] <= 0 or c["gate"]["query_chunk"] < 1:
        raise ValueError("Positive normalization and query chunk required")
    if c["editing"]["rewrite_tokens"] < 1 or c["editing"]["max_unchanged"] < 1:
        raise ValueError("Positive generation and unchanged budgets required")
    if c["data"]["offset"] < 0 or c["data"]["limit"] is not None and c["data"]["limit"] < 0:
        raise ValueError("Invalid data slice")
    def finite(v):
        if isinstance(v,dict):
            return all(finite(x) for x in v.values())
        if isinstance(v,list):
            return all(finite(x) for x in v)
        return not isinstance(v,float) or math.isfinite(v)
    if not finite(c):
        raise ValueError("Nonfinite configuration")

def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()

def output_path(cfg):
    p = Path(cfg["output"])
    return p if p.is_absolute() else ROOT / p
