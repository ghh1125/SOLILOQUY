"""Use installed CUDA kernels on CUDA and reference functions on CPU."""
import functools
import inspect
import torch

def configure(model):
    cfg = getattr(model.config,"text_config",model.config)
    if getattr(cfg,"model_type","") not in {"qwen3_5","qwen3_5_text"}:
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module
    names = ("causal_conv1d_fn","causal_conv1d_update",
             "torch_chunk_gated_delta_rule","torch_recurrent_gated_delta_rule")
    for name in names:
        current = getattr(module,name,None)
        if current is None or getattr(current,"_latent_device_dispatch",False):
            continue
        reference = inspect.unwrap(current)
        if current is reference:
            continue
        def factory(fast,slow):
            @functools.wraps(fast)
            def dispatch(*args,**kwargs):
                tensors = [x for x in (*args,*kwargs.values()) if isinstance(x,torch.Tensor)]
                if tensors and not tensors[0].is_cuda:
                    return slow(*args,**kwargs)
                return fast(*args,**kwargs)
            dispatch._latent_device_dispatch = True
            return dispatch
        setattr(module,name,factory(current,reference))
