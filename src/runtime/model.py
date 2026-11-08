"""Frozen Hugging Face runner with local-only loading and continuous inputs."""
import copy
import hashlib
from pathlib import Path
import torch
from src.core.gating import GateSpec, gated, install
from src.core.latent import Session, copy_cache
from src.utils.text import token_segments

class FrozenLM:
    def __init__(self,model,tokenizer,config,gate_config,execution_config=None):
        from src.runtime.kernels import configure
        configure(model)
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.config = config
        self.gate_config = gate_config
        self.skip_redundant_sdpa = (execution_config or {}).get("skip_redundant_sdpa",False)
        self.compact_response=(execution_config or {}).get('compact_response',False)
        self.response_activation_storage=(execution_config or {}).get('response_activation_storage','device')
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device
        self.special_ids = tuple(tokenizer.all_special_ids)
        eos = getattr(getattr(model,"generation_config",model.config),"eos_token_id",None)
        if eos is None:
            eos = tokenizer.eos_token_id
        self.eos = set(eos if isinstance(eos,list) else [eos])
        # Some local composite configs only expose <endoftext> while the chat
        # tokenizer ends assistant messages at <im_end>. Stop at either.
        self.eos.add(tokenizer.eos_token_id)
        self.eos.discard(None)
        self.gated_layers = install(model,gate_config["layers"])
        self.calls = 0

    @classmethod
    def load(cls,config,gate_config,execution_config=None):
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
        path = Path(config["path"])
        if not path.is_dir():
            raise ValueError("Only existing local checkpoint directories are supported")
        if config['dtype']=='float32':
            # Native response derivatives can be below BF16 rounding resolution.
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        opts = dict(local_files_only=True,trust_remote_code=False)
        arch = AutoConfig.from_pretrained(str(path),**opts)
        tokenizer = AutoTokenizer.from_pretrained(str(path),use_fast=True,**opts)
        if not tokenizer.is_fast:
            raise ValueError("Offset-aligned gating requires a fast tokenizer")
        loader = AutoModelForImageTextToText if hasattr(arch,"vision_config") else AutoModelForCausalLM
        from src.runtime.placement import model_load_options
        placement=model_load_options(config,arch)
        model = loader.from_pretrained(str(path),config=arch,dtype=getattr(torch,config["dtype"]),
                                       attn_implementation="sdpa",**placement,**opts)
        if 'device_map' not in placement:model.to(config["device"])
        if getattr(arch,'quantization_config',None):
            expected=getattr(torch,config['dtype'])
            if any(p.is_floating_point() and p.dtype!=expected for p in model.parameters()):
                raise ValueError('Dequantized model did not preserve the requested execution dtype')
        return cls(model,tokenizer,config,gate_config,execution_config)

    def ids(self,text):
        return self.tokenizer(text,add_special_tokens=False)["input_ids"]

    def count(self,text):
        return len(self.ids(text))

    def check_length(self,length):
        if length > self.config["max_context"]:
            raise ValueError(f"Context overflow: {length} > {self.config['max_context']}; no truncation")

    def gate_for_prompt(self,offsets,source_ranges,scores,beta,mode="redistribute"):
        indices = token_segments(offsets,source_ranges)
        document = torch.tensor([[i >= 0 for i in indices]],dtype=torch.bool,device=self.device)
        bias = torch.tensor([[beta*scores[i] if i >= 0 else 0. for i in indices]],
                            dtype=torch.float32,device=self.device)
        positions = [i for i,j in enumerate(indices) if j >= 0]
        end = max(positions)+1 if positions else len(indices)
        return GateSpec(bias,document,torch.tensor([end],device=self.device),mode=mode,
                        chunk=self.gate_config["query_chunk"],
                        skip_redundant_sdpa=self.skip_redundant_sdpa)

    @torch.no_grad()
    def prefill(self,prompt,source_ranges=(),scores=(),beta=0.,gate_mode="redistribute"):
        encoded = self.tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
        ids = torch.tensor([encoded["input_ids"]],device=self.device)
        spec = self.gate_for_prompt(encoded["offset_mapping"],source_ranges,scores,beta,gate_mode) if source_ranges and beta != 0. else None
        return self._start(ids,spec)

    @torch.no_grad()
    def _start(self,ids,spec):
        length = ids.shape[1]
        self.check_length(length)
        if spec:
            spec.query_start = 0
        mask = torch.ones_like(ids)
        positions = torch.arange(length,device=self.device)[None,:]
        with gated(spec):
            out = self.model(input_ids=ids,attention_mask=mask,position_ids=positions,
                             use_cache=True,logits_to_keep=1)
        self.calls += 1
        return Session(out.past_key_values,length,out.logits[:,-1],spec,
                       events=[("ids",ids.detach().clone())])

    @torch.no_grad()
    def append_ids(self,state,ids):
        if not isinstance(ids,torch.Tensor):
            ids = torch.tensor([ids],device=self.device)
        if ids.numel() == 0:
            return state
        return self._append(state,ids,"ids")

    def append_text(self,state,text):
        return self.append_ids(state,self.ids(text))

    @torch.no_grad()
    def append_mixed(self,state,chunks):
        """Batch option text and continuous source slots into one cached append."""
        vectors = []
        for chunk in chunks:
            if isinstance(chunk,str):
                ids = self.ids(chunk)
                if ids:
                    vectors.append(self.embedding(torch.tensor([ids],device=self.device)))
            elif isinstance(chunk,torch.Tensor):
                if chunk.ndim!=3 or chunk.shape[0]!=1 or chunk.shape[-1]!=self.embedding.weight.shape[-1]:
                    raise ValueError("Invalid continuous option input")
                if not torch.isfinite(chunk).all():
                    raise ValueError("Nonfinite continuous option input")
                vectors.append(chunk.to(device=self.device,dtype=self.embedding.weight.dtype))
            else:
                raise TypeError("Mixed inputs must be text or native-space vectors")
        if not vectors:
            return state
        return self.append_embeddings(state,torch.cat(vectors,dim=1))

    @torch.no_grad()
    def append_embeddings(self,state,embeddings):
        return self._append(state,embeddings,"embeddings")

    def _append(self,state,value,kind):
        length = value.shape[1]
        self.check_length(state.length+length)
        mask = torch.ones((1,state.length+length),device=self.device,dtype=torch.long)
        positions = torch.arange(state.length,state.length+length,device=self.device)[None,:]
        if state.gate:
            state.gate.query_start = state.length
        with gated(state.gate):
            out = self.model(**{"input_ids" if kind == "ids" else "inputs_embeds":value},
                    attention_mask=mask,position_ids=positions,past_key_values=state.cache,
                    use_cache=True,logits_to_keep=1)
        self.calls += 1
        state.cache = out.past_key_values
        state.length += length
        state.logits = out.logits[:,-1]
        state.events.append((kind,value.detach().clone()))
        return state

    def fork(self,state,mode):
        spec = copy.deepcopy(state.gate)
        if spec:
            spec.observations = []
        if mode == "copy":
            return Session(copy_cache(state.cache),state.length,state.logits.clone(),spec,
                           events=list(state.events),latent_records=list(state.latent_records),
                           memory_records=list(state.memory_records),decision_records=list(state.decision_records))
        if mode != "recompute":
            raise ValueError("Unknown cache branch")
        result = self._start(state.events[0][1],spec)
        for kind,value in state.events[1:]:
            result = self._append(result,value,kind)
        result.latent_records = list(state.latent_records)
        result.memory_records = list(state.memory_records)
        result.decision_records = list(state.decision_records)
        return result

    @torch.no_grad()
    def generate(self,state,max_tokens):
        ids,finished = [],False
        for _ in range(max_tokens):
            token = int(state.logits[0].argmax())
            if token in self.eos:
                finished = True
                break
            ids.append(token)
            if state.length >= self.config["max_context"]:
                break
            state = self.append_ids(state,[token])
        return self.tokenizer.decode(ids,skip_special_tokens=True),finished,ids,state

    def label_ids(self,count,cue="\nSelect one listed option. Range label:"):
        labels = list("ABCDEFGHIJKLMNOP")[:count]
        prefix = self.ids(cue)
        ids = []
        for label in labels:
            full = self.ids(cue+" "+label)
            if full[:len(prefix)] != prefix or len(full) != len(prefix)+1 or full[-1] in self.special_ids:
                raise ValueError(f"Label is not one token at its actual readout position: {label}")
            ids.append(full[-1])
        if len(set(ids)) != count:
            raise ValueError("Label collision")
        return labels,ids

    def parameter_manifest(self):
        quantization=getattr(self.model.config,'quantization_config',None)
        if hasattr(quantization,'to_dict'):quantization=quantization.to_dict()
        return {"parameters":sum(p.numel() for p in self.model.parameters()),
                "trainable":sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                "path":self.config.get("path","tiny-test"),"gated_layers":self.gated_layers,
                "dtype":str(next(self.model.parameters()).dtype),
                "float32_matmul_precision":torch.get_float32_matmul_precision(),
                "device_map":getattr(self.model,'hf_device_map',None),
                "checkpoint_quantization":quantization,
                "compact_response":self.compact_response,
                "response_activation_storage":self.response_activation_storage}
