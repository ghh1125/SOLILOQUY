"""Explicit task adapters around one shared core, scoped to this process."""
import importlib
from contextlib import contextmanager, ExitStack

PROFILES = {
    "rag": ("rag_native_v1", "native_soft_response", "expression_replay"),
    "quality": ("quality_choice_contextual_v1", "native_choice_distribution_v1", "body_context"),
}

def validate_profile(cfg):
    kind = cfg["data"].get("format", "rag")
    if kind not in PROFILES:
        raise ValueError("Only RAG and QuALITY are supported")
    profile, response, handoff = PROFILES[kind]
    expected = dict(task_profile=profile, response_profile=response, latent_handoff=handoff)
    for key, value in expected.items():
        if cfg["execution"].get(key) != value:
            raise ValueError(f"Explicit execution.{key}={value} required")
    if cfg["latent"]["steps"] != 6 or cfg["editing"]["max_rounds"] != 8:
        raise ValueError("Release profiles retain six latent steps and all eight rounds")
    if any(m["dtype"] != "float32" for m in cfg["models"].values()):
        raise ValueError("Release profiles use FP32")
    if cfg["execution"].get("runtime_profile", "native") not in ("native", "quality_retained_v1"):
        raise ValueError("Unknown runtime profile")
    if cfg["execution"].get("runtime_profile") == "quality_retained_v1" and kind != "quality":
        raise ValueError("Retained runtime is enabled only for QuALITY")
    if kind == "quality":
        from src.tasks.quality import COMPLETION_POLICY as POLICY, EVIDENCE_PROFILE
        if (cfg["editing"].get("output_budget_policy") != POLICY
            or cfg["editing"].get("evidence_profile") != EVIDENCE_PROFILE
            or cfg["selection"].get("scope_profile") != "standard"):
            raise ValueError("QuALITY requires its declared complete-output and evidence profiles")
    return kind

@contextmanager
def installed(cfg):
    """Do not use concurrently across threads; all bindings restore on exit."""
    kind = validate_profile(cfg)
    names = ("src.core.editor", "src.core.control", "src.tasks.qa_windows")
    modules = [importlib.import_module(name) for name in names]
    editor, handoff, qa = modules
    targets = [(editor, "ReceiverResponse"), (handoff, "SharedStateEditor"),
               (qa, "WindowedQA"),
               (handoff.SharedStateEditor, "_execute")]
    previous = [(obj, key, getattr(obj, key)) for obj, key in targets]
    try:
        with ExitStack() as stack:
            if kind == "quality":
                from src.tasks.quality import install_contextual as contextual
                from src.tasks.choice_response import ChoiceResponse
                from src.tasks.quality import CompleteQualityEditor
                contextual()
                handoff.SharedStateEditor = CompleteQualityEditor
                editor.ReceiverResponse = ChoiceResponse
            # Native RAG deliberately leaves the sensing/editor/latent route unchanged.
            if cfg["execution"].get("runtime_profile") == "quality_retained_v1":
                from src.runtime.acceleration import checkpoint_response_runtime
                from src.runtime.acceleration import reuse_decision_readouts
                stack.enter_context(checkpoint_response_runtime("device"))
                stack.enter_context(reuse_decision_readouts(retain_state=True))
            yield
    finally:
        for obj, key, value in reversed(previous):
            setattr(obj, key, value)
