"""Dataset selection owns all scientific settings; paths are installation settings."""
import copy, json, os
from pathlib import Path
from .loader import merge, validate
ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("nq", "hotpotqa", "triviaqa", "2wikimultihopqa", "cwq", "quality")
MODELS = ("llama-3.2-1b", "qwen3.5-4b", "qwen3.5-9b")
COMPRESSORS = ("qwen3.5-9b", "llama-3.1-8b")

def absolute(value, base=ROOT):
    p=Path(value).expanduser()
    return (p if p.is_absolute() else base/p).resolve()

def paths():
    return json.loads((ROOT/"config/paths.json").read_text())

def family(dataset):
    if dataset not in DATASETS: raise ValueError("Unknown dataset")
    return "quality" if dataset == "quality" else "rag"

def configure(dataset, model, limit, offset, output, device_count, compressor="qwen3.5-9b"):
    if compressor not in COMPRESSORS: raise ValueError("Unknown compressor")
    kind=family(dataset)
    cfg=json.loads((ROOT/"config/profiles"/(kind+".json")).read_text())
    if kind=="rag":
        editing=json.loads((ROOT/"config/profiles/rag_datasets.json").read_text())[dataset]
        cfg["editing"].update(editing)
    p=paths()
    mr=absolute(os.environ.get("LLMINNERSPEECH_MODEL_ROOT", p["model_root"]))
    dr=absolute(os.environ.get("LLMINNERSPEECH_DATA_ROOT", p["data_root"]))
    for role, name in (("compressor", compressor), ("receiver", model)):
        cfg["models"][role].update(path=str(absolute(p["models"][name],mr)),device="cuda:0")
    if device_count==2 and model!=compressor:
        cfg["models"]["receiver"]["device"]="cuda:1"
    cfg["data"].update(path=str(absolute(p["datasets"][dataset],dr)),limit=limit,offset=offset)
    cfg["output"]=str(Path(output).resolve())
    validate(cfg)
    from src.tasks.profiles import validate_profile
    validate_profile(cfg)
    return cfg
