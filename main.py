"""Single entry point. check is CPU-only; run is always explicitly requested."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import runpy

ROOT = Path(__file__).resolve().parent
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from config import load_config
from config.loader import fingerprint,output_path,validate
from dataset import load_examples
from src.evaluation.metrics import f1, summarize

def source_hash():
    paths = [ROOT/"main.py", ROOT/"llminnerspeech.py"]
    for folder in ("src", "config", "dataset"):
        paths.extend((ROOT/folder).rglob("*.py"))
    paths.extend((ROOT/"config").glob("*.txt"))
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        h.update(str(p.relative_to(ROOT)).encode()); h.update(p.read_bytes())
    return h.hexdigest()

def summary_record(row):
    """Keep scalar aggregates in memory; complete outputs remain in JSONL.

    Long-window traces can contain many source-sized intermediate texts. Neither
    progress aggregation nor resume identity checking needs to retain those.
    """
    fields=('id','dataset','metric','f1_original','f1_compressed',
            'score_original','score_compressed','retention','original_tokens',
            'final_tokens','compression_seconds','seconds')
    return {key:row[key] for key in fields if key in row}

def load_summary_records(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [summary_record(json.loads(line)) for line in handle if line.strip()]

def save_summary(outdir,rows):
    summary=summarize(rows)
    metrics={row.get('metric','f1') for row in rows}
    summary['metric']=next(iter(metrics)) if len(metrics)==1 else 'mixed; see by_metric'
    for field in ('score_original','score_compressed'):
        available=[r[field] for r in rows if r.get(field) is not None]
        summary[field]=sum(available)/len(available) if available and len(metrics)==1 else None
    summary['by_metric']={}
    for metric in sorted(metrics):
        subset=[r for r in rows if r.get('metric','f1')==metric]
        result={'questions':len(subset)}
        for field in ('score_original','score_compressed'):
            values=[r[field] for r in subset if r.get(field) is not None]
            result[field]=sum(values)/len(values) if values else None
        summary['by_metric'][metric]=result
    summary['by_dataset']={name:summarize([r for r in rows if r['dataset']==name])
        for name in sorted({r['dataset'] for r in rows})}
    summary['original_zero']=summarize([r for r in rows if r.get('f1_original')==0])
    summary['original_positive']=summarize([r for r in rows if (r.get('f1_original') or 0)>0])
    from src.utils.io_utils import write_json
    write_json(outdir/'summary.json',summary)

def check(cfg):
    from transformers import AutoTokenizer,AutoConfig
    examples = list(load_examples(**cfg['data']))
    models = {}
    for role,m in cfg["models"].items():
        arch = AutoConfig.from_pretrained(m["path"],local_files_only=True,trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(m["path"],local_files_only=True,trust_remote_code=False)
        for stage in ("Range","Expression"):
            cue = f"\nSelect one listed option. {stage} label:"
            prefix = tok(cue,add_special_tokens=False)["input_ids"]
            labels = [tok(cue+" "+x,add_special_tokens=False)["input_ids"] for x in "ABCDEFGHIJKLMNOP"]
            if any(x[:len(prefix)] != prefix or len(x)!=len(prefix)+1 for x in labels) or len({x[-1] for x in labels}) != 16:
                raise ValueError("Single-token labels unavailable at actual readout boundary")
        models[role] = {"path":str(Path(m["path"]).resolve()),"architecture":arch.model_type,
                        "tokenizer":type(tok).__name__,"labels_verified":16,
                        "gated_layers_by_config":[i for i,kind in enumerate(
                            getattr(getattr(arch,"text_config",arch),"layer_types",[]))
                            if kind=="full_attention"][-cfg["gate"]["layers"]:]}
    result = {"rung":cfg["rung"],"sensing_mode":cfg["sensing"]["mode"],
              "questions":len(examples),"models":models,
              "downloads":False,"gpu_model_loaded":False,
              "guard":cfg["guard"],"latent_steps_per_stage":cfg["latent"]["steps"],
              "direct_response_latent":cfg["latent"]["direct_response"],
              "response_mix":cfg["latent"]["response_mix"],"gate":cfg["gate"],
              "directional_sensing":cfg["sensing"]["directional"],
              "candidate_policy":cfg["selection"],"strict_article_shortening":True,
              "source_hash":source_hash()}
    print(json.dumps(result,indent=2,ensure_ascii=False))

def run(cfg,resume=False,*,model_pool=None):
    import torch
    from tqdm.auto import tqdm
    from src.evaluation.benchmark_metrics import score_answer
    from src.runtime.model import FrozenLM
    from src.core.sensing import ReceiverResponse
    use_windows=cfg['execution'].get('full_coverage_windows',False)
    from src.core.control import SharedStateEditor, validate_audit
    validate_audit(cfg)
    if not cfg['latent']['direct_response']:
        raise ValueError('Continuous handoff requires direct response latent inputs')
    torch.set_num_threads(cfg["execution"]["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    outdir = output_path(cfg)
    outdir.mkdir(parents=True,exist_ok=True)
    manifest_path = outdir/"manifest.json"
    from src.evaluation.answer_reuse import OriginalAnswers
    original_answers = OriginalAnswers(cfg)
    from src.utils.io_utils import dataset_identity
    identity = {"config_hash":fingerprint(cfg),"source_hash":source_hash(),
                "dataset_hash":dataset_identity(cfg['data']),
                "execution_handoff":True}
    if original_answers.sources:
        identity['original_answer_sources'] = original_answers.sources
    rows_path = outdir/"results.jsonl"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if not resume:
            raise ValueError("Output already exists; use --resume for the identical run")
        if any(previous.get(k)!=v for k,v in identity.items()):
            raise ValueError("Resume identity mismatch (configuration or code changed)")
    elif resume:
        raise ValueError("No run manifest to resume")
    else:
        from src.utils.io_utils import reject_orphan_results
        reject_orphan_results(outdir)
        manifest_path.write_text(json.dumps({**identity,"config":cfg},indent=2)+"\n")
    rows = []
    if rows_path.exists():
        rows = load_summary_records(rows_path)
    done = {row["id"] for row in rows}
    if len(done) != len(rows):
        raise ValueError("Duplicate completed result identities")
    examples=list(load_examples(**cfg['data']))
    if done-{e.id for e in examples}:raise ValueError('Result contains foreign question IDs')
    if examples and len(done)==len(examples):
        # Recover a crash after the final durable row but before its completion marker.
        from src.utils.io_utils import write_json
        save_summary(outdir,rows)
        write_json(outdir/'complete.json',{'questions':len(done),**identity})
        print(json.dumps({'event':'run_already_complete','output':str(outdir),'questions':len(done)}),flush=True)
        return
    load_model=FrozenLM.load if model_pool is None else model_pool.get
    compressor = load_model(cfg["models"]["compressor"],cfg["gate"],cfg["execution"])
    receiver = compressor if cfg["models"]["receiver"] == cfg["models"]["compressor"] else load_model(cfg["models"]["receiver"],cfg["gate"],cfg["execution"])
    editor = SharedStateEditor(compressor,receiver,cfg)
    manifests = {"compressor":compressor.parameter_manifest(),"receiver":receiver.parameter_manifest()}
    if any(v["trainable"] for v in manifests.values()):
        raise RuntimeError("A model unexpectedly has trainable parameters")
    (outdir/"models.json").write_text(json.dumps(manifests,indent=2)+"\n")
    answerer = ReceiverResponse(receiver,cfg["sensing"],
        answer_format=cfg['evaluation'].get('answer_format','qa'))
    windowed=None
    if use_windows:
        from src.tasks.qa_windows import WindowedQA
        compressor_tokenizer=compressor.tokenizer
        windowed=WindowedQA(compressor_tokenizer,receiver,cfg,identity['source_hash'],
            cache_dir=ROOT/'outputs/full-coverage-window-cache')
    progress=tqdm((e for e in examples if e.id not in done),total=len(examples),initial=len(done),
                  desc=f"{Path(cfg['models']['receiver']['path']).name}/{cfg['data'].get('format','rag')}/ours",dynamic_ncols=True)
    with rows_path.open("a",encoding="utf-8") as log:
        for example in progress:
            print(json.dumps({"event":"question_start","id":example.id,"rung":cfg["rung"]}),flush=True)
            started = time.perf_counter()
            try:
                answer_tokens=getattr(example,'answer_tokens',None)
                if answer_tokens is None:answer_tokens=cfg['evaluation']['answer_tokens']
                if type(answer_tokens) is not int or not 1<=answer_tokens<=cfg['evaluation']['answer_tokens']:
                    raise ValueError('Task answer budget exceeds configured capacity reservation')
                window_metadata=reader_trace=None
                if windowed is None:
                    compressed,trace,probe = editor.compress(example.question,example.context)
                else:
                    compressed,trace,probe,windows,window_metadata=windowed.compress(
                        editor,example.question,example.context)
                precomputed_seconds=sum(t.get('precomputed_compression_seconds',0.) for t in trace)
                compression_seconds = time.perf_counter()-started+precomputed_seconds
                pred0=pred1=None
                finish0=finish1=None
                original_reused=False
                if cfg["evaluation"]["enabled"]:
                    if windowed is not None:
                        reused = original_answers.get_windowed(example,answer_tokens,windows)
                        pred0,finish0,pred1,finish1,reader_trace=windowed.answer(
                            example.question,windows,window_metadata,answer_tokens=answer_tokens,
                            cached_original=reused)
                        original_reused = reused is not None
                    else:
                        p0,_ = answerer.prompt(example.question,example.context)
                        p1,_ = answerer.prompt(example.question,compressed)
                        reused = original_answers.get(example,answer_tokens)
                        if reused is None:
                            pred0,finish0,_,_ = receiver.generate(receiver.prefill(p0),answer_tokens)
                        else:
                            pred0,finish0 = reused
                            original_reused=True
                        if compressed==example.context:
                            pred1,finish1=pred0,finish0
                        else:
                            pred1,finish1,_,_ = receiver.generate(receiver.prefill(p1),answer_tokens)
                original_tokens = receiver.count(example.context)
                final_tokens = receiver.count(compressed)
                input_hash = hashlib.sha256(json.dumps([example.question,example.context,example.answers],ensure_ascii=False).encode()).hexdigest()
                row = {"id":example.id,"input_hash":input_hash,"dataset":example.dataset,"compressed":compressed,
                       "original_tokens":original_tokens,"final_tokens":final_tokens,
                       "retention":final_tokens/original_tokens,"probe":probe,"rounds":trace,
                       "answer_original":pred0,"answer_compressed":pred1,
                       "answer_tokens_budget":answer_tokens,
                       "original_answer_reused":original_reused,
                       "answer_complete_original":finish0,"answer_complete_compressed":finish1,
                       "f1_original":f1(pred0,example.answers) if pred0 is not None else None,
                       "f1_compressed":f1(pred1,example.answers) if pred1 is not None else None,
                       "compression_seconds":compression_seconds,
                       "seconds":time.perf_counter()-started+precomputed_seconds}
                if window_metadata is not None:
                    row.update(source_windowing=window_metadata,window_reader=reader_trace)
                metric=getattr(example,'metric','f1')
                row.update(metric=metric,score_original=score_answer(pred0,example),
                           score_compressed=score_answer(pred1,example))
                if metric!='f1':
                    row['benchmark_metadata']=example.metadata
                    row['diagnostic_f1_original']=row.pop('f1_original')
                    row['diagnostic_f1_compressed']=row.pop('f1_compressed')
                    row['f1_original']=row['f1_compressed']=None
            except Exception as exc:
                with (outdir/"errors.jsonl").open("a",encoding="utf-8") as errors:
                    errors.write(json.dumps({"id":example.id,"error":repr(exc)})+"\n")
                raise  # Never silently drop difficult or failed questions.
            log.write(json.dumps(row,ensure_ascii=False)+"\n");log.flush()
            os.fsync(log.fileno())
            rows.append(summary_record(row));done.add(example.id)
            save_summary(outdir,rows)
            print(json.dumps({"event":"question_done","id":example.id,
                  "retention":row["retention"],"f1":row["f1_compressed"],
                  "seconds":row["seconds"]}),flush=True)
    (outdir/'complete.json').write_text(json.dumps({'questions':len(done),**identity})+'\n',encoding='utf-8')

if __name__ == "__main__":
    from llminnerspeech import main
    main()
