import json


import gc


from pathlib import Path


from src.runtime.model import FrozenLM


class ResidentModels:
    def __init__(self):
        self.runners={}
        self.loads=0
        self.tokenizers={}

    @staticmethod
    def weight_key(model,gate):
        # Context bounds and execution switches do not identify model weights.
        identity={k:v for k,v in model.items() if k!='max_context'}
        return json.dumps([identity,gate['layers']],sort_keys=True)

    def get(self,model,gate,execution):
        key=self.weight_key(model,gate)
        if key not in self.runners:
            self.runners[key]=FrozenLM.load(model,gate,execution)
            self.loads+=1
        runner=self.runners[key]
        runner.config=dict(model)
        runner.gate_config=dict(gate)
        runner.skip_redundant_sdpa=execution.get('skip_redundant_sdpa',False)
        runner.compact_response=execution.get('compact_response',False)
        runner.response_activation_storage=execution.get('response_activation_storage','device')
        self.tokenizers[model['path']]=runner.tokenizer
        return runner

    def get_tokenizer(self,model):
        if model['path'] not in self.tokenizers:
            from transformers import AutoTokenizer
            self.tokenizers[model['path']]=AutoTokenizer.from_pretrained(
                model['path'],local_files_only=True,trust_remote_code=False)
        return self.tokenizers[model['path']]

    def retain_for(self,configurations):
        """Release only weights with no remaining job; never reload a future use."""
        required={self.weight_key(model,cfg['gate']) for cfg in configurations
                  for model in cfg['models'].values()}
        expired=[key for key in self.runners if key not in required]
        for key in expired:
            del self.runners[key]
        if expired:
            gc.collect()
            import torch
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
        return len(expired)

    def close(self):
        self.retain_for([])
        self.tokenizers.clear()
