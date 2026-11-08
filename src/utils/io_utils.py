"""Result I/O, provenance checks and offline endpoint answer reuse."""

import hashlib,json
from pathlib import Path

def write_json(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)



def dataset_identity(data):
    return hashlib.sha256(Path(data["path"]).read_bytes()).hexdigest()

import copy


from dataclasses import asdict






import math


import os




import time


from src.core.editor import LatentEditor, STYLE_NAMES


from src.core.sensing import ReceiverResponse, Probe


from src.evaluation.metrics import f1


def validate_audit(cfg):
    if cfg["rung"]!="latent" or not cfg["latent"]["direct_response"] or not cfg["sensing"]["directional"]:
        raise ValueError("Gradient audit requires the full directional latent pipeline")
    if cfg["sensing"]["mode"]!="hybrid":
        raise ValueError("Gradient audit requires the current hybrid protocol")
    if [cfg["selection"][k] for k in ("max_candidates","range_proposals","styles_per_range")] != [1,1,1]:
        raise ValueError("Both arms require the same one-plan execution budget")
    if not cfg["evaluation"]["enabled"]:
        raise ValueError("Keep offline F1 evaluation enabled")
    if cfg["evaluation"]["answer_tokens"] < 1:
        raise ValueError("Positive evaluation answer budget required")


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def atomic_json(path,value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",encoding="utf-8") as handle:
        json.dump(value,handle,ensure_ascii=False,allow_nan=False)
        handle.write("\n");handle.flush();os.fsync(handle.fileno())
    temporary.replace(path)


class OfflineAnswers:
    """Answers cached by exact article; called only after all policy choices."""
    def __init__(self,receiver,sensing,question,answers,budget,cache,save):
        self.receiver,self.sensing,self.question = receiver,sensing,question
        self.answers,self.budget,self.cache,self.save = answers,budget,cache,save

    def __call__(self,text):
        key = digest(text)
        if key not in self.cache:
            prompt,_ = self.sensing.prompt(self.question,text)
            answer,complete,_,_ = self.receiver.generate(self.receiver.prefill(prompt),self.budget)
            self.cache[key] = {"answer":answer,"complete":complete,
                              "f1":f1(answer,self.answers),"tokens":self.receiver.count(text)}
            if self.cache[key]["f1"] is None or not math.isfinite(self.cache[key]["f1"]):
                raise ValueError("Offline F1 is unavailable; do not silently drop this question")
            self.save()
        return self.cache[key]


def reject_orphan_results(out):
    """A new manifest must never bless results with unknown provenance."""
    if any((Path(out)/name).exists() for name in ('results.jsonl','complete.json','summary.json')):
        raise ValueError('Existing result artifacts have no manifest; use a fresh output directory')
