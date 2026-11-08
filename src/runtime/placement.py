"""Execution-only memory placement; no policy scores or model weights change."""
from contextlib import contextmanager,nullcontext


def model_load_options(config,architecture):
    """Explicitly dequantize existing FP8 weights and place complete layers."""
    result={}
    quantization=getattr(architecture,'quantization_config',None)
    if hasattr(quantization,'to_dict'):quantization=quantization.to_dict()
    if quantization:
        if quantization.get('quant_method')!='fp8':
            raise ValueError('Only the existing FP8 checkpoint encoding is supported')
        from transformers import FineGrainedFP8Config
        result['quantization_config']=FineGrainedFP8Config.from_dict(
            {**quantization,'dequantize':True})
    devices=config.get('devices')
    if devices:
        if len(devices)>4 or len(set(devices))!=len(devices):
            raise ValueError('Use one to four distinct model devices')
        if any(not d.startswith('cuda:') or not d[5:].isdigit() for d in devices):
            raise ValueError('Model-parallel placement needs explicit CUDA device indices')
        text=getattr(architecture,'text_config',architecture)
        prefix='model.language_model' if hasattr(architecture,'vision_config') else 'model'
        count=text.num_hidden_layers
        if count<len(devices):raise ValueError('Every model device needs a decoder layer')
        # Never assign an ancestor of explicitly sharded modules. Accelerate's
        # root AlignDevicesHook(place_submodules=True) otherwise gathers every
        # decoder layer onto the first GPU before installing the layer hooks.
        mapping={f'{prefix}.embed_tokens':devices[0],
                 f'{prefix}.rotary_emb':devices[0]}
        if hasattr(architecture,'vision_config'):
            mapping['model.visual']=devices[0]
        for index in range(count):
            mapping[f'{prefix}.layers.{index}']=devices[index*len(devices)//count]
        mapping[f'{prefix}.norm']=devices[-1]
        mapping['lm_head']=devices[-1]
        result['device_map']=mapping
    return result


@contextmanager
def response_activation_storage(model,mode):
    """Offload saved activations exactly, while retaining resident weights.

    Transposed/viewed weights share their parameter storage and must not be
    copied to CPU on every layer. The hooks live only inside one forward graph;
    unpack restores each activation's original device and dtype for backward.
    """
    if mode=='device':
        with nullcontext():yield
        return
    if mode!='cpu':raise ValueError('Activation storage must be device or cpu')
    import torch
    resident={(t.device,t.untyped_storage().data_ptr())
              for t in (*model.parameters(),*model.buffers()) if t.device.type!='meta'}
    def pack(tensor):
        if tensor.device.type!='cuda' or (tensor.device,tensor.untyped_storage().data_ptr()) in resident:
            return tensor
        return (tensor.device,tensor.detach().to('cpu',copy=True))
    def unpack(value):
        if isinstance(value,torch.Tensor):return value
        device,tensor=value
        return tensor.to(device)
    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):yield
