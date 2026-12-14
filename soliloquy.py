"""Unified execution entry; scientific profiles are selected by dataset."""
import argparse,copy,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def environment(gpus):
    if not 1<=len(gpus)<=2 or len(set(gpus))!=len(gpus) or any(not x.isdigit() for x in gpus):
        raise ValueError("Choose one or two distinct visible GPU indices per process")
    os.environ["CUDA_VISIBLE_DEVICES"]=",".join(gpus)
    for name in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"):os.environ[name]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    for var,folder in (("TRITON_CACHE_DIR","triton"),("TMPDIR","tmp"),("TORCHINDUCTOR_CACHE_DIR","inductor"),
                       ("CUDA_CACHE_PATH","cuda"),("TIKTOKEN_CACHE_DIR","tiktoken")):
        path=ROOT/"outputs/kernel-cache"/folder;path.mkdir(parents=True,exist_ok=True);os.environ[var]=str(path)

def export_results(root, summaries, cfg):
    import csv
    from config.loader import fingerprint
    destination=ROOT/"results"/root.parent.name/root.name/fingerprint(cfg)[:12]
    destination.mkdir(parents=True,exist_ok=True)
    (destination/"comparison.json").write_text(json.dumps(summaries,indent=2)+"\n")
    with (destination/"comparison.csv").open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(("method","round","questions","score","mean_tokens","mean_retention","empty","incomplete_answers"))
        for method, summary in summaries.items():
            values=summary.get("rounds") or [dict(summary,round="")]
            for row in values:
                writer.writerow((method,row["round"],summary["questions"],row["score"],row["mean_tokens"],
                                 row["mean_retention"],row["empty"],row["incomplete_answers"]))
    (destination/"run.json").write_text(json.dumps({"output_directory":str(root),"config":cfg},indent=2)+"\n")
    return destination

def main(argv=None):
    from config.registry import DATASETS,MODELS,COMPRESSORS,configure
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=str.lower,choices=DATASETS)
    p.add_argument("--model",default="qwen3.5-9b",choices=MODELS)
    p.add_argument("--compressor",default="qwen3.5-9b",choices=COMPRESSORS)
    p.add_argument("--gpus",nargs="+",default=["0"])
    p.add_argument("--limit",type=int,default=1000)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--output",type=Path,default=ROOT/"outputs/evaluation")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--check",action="store_true",help="Resolve paths and task configuration without loading GPU models")
    args=p.parse_args(argv)
    environment(args.gpus)
    root=args.output.resolve()/args.dataset/args.model
    if args.compressor != "qwen3.5-9b":
        root=args.output.resolve()/args.compressor/args.dataset/args.model
    cfg=configure(args.dataset,args.model,args.limit,args.offset,root,len(args.gpus),args.compressor)
    if args.check:
        print(json.dumps({"dataset":args.dataset,"profile":cfg["execution"],"config":cfg,"gpu_loaded":False},indent=2));return
    import fcntl
    import main as engine
    from config.loader import fingerprint
    from dataset import load_examples
    from src.runtime.resident import ResidentModels
    from src.tasks.profiles import installed
    from src.utils.io_utils import write_json, dataset_identity
    from src.evaluation.scoring import score_rounds
    from tqdm.auto import tqdm
    methods=["ours"]
    source=engine.source_hash()
    plan={"source_hash":source,"config":cfg,"methods":methods,"dataset_hash":dataset_identity(cfg["data"])}
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        file=root/"plan.json"
        if file.exists():
            if not args.resume or json.loads(file.read_text())!=plan:
                raise ValueError("Use --resume with the exact existing plan or choose a new output directory")
        else:write_json(file,plan)
        if (root/"complete.json").exists():
            completed=json.loads((root/"comparison.json").read_text())
            destination=export_results(root,completed,cfg)
            print(json.dumps({"already_complete":True,"results":str(destination)}));return
        examples=list(load_examples(**cfg["data"]))
        if not examples:raise ValueError("Dataset slice is empty")
        started=time.perf_counter();summaries={};pool=ResidentModels()
        try:
            with installed(cfg):
                for method in methods:
                    scored=[]
                    for index,ex in enumerate(tqdm(examples,desc=f"{args.dataset}/{args.model}/{method}")):
                        job=copy.deepcopy(cfg);job["data"].update(offset=args.offset+index,limit=1)
                        out=root/"records"/str(args.offset+index)/method;job["output"]=str(out)
                        marker=out/"evaluated.json"
                        if not marker.exists():
                            before=time.perf_counter()
                            engine.run(job,resume=(out/"manifest.json").exists(),model_pool=pool)
                            row=json.loads((out/"results.jsonl").read_text().strip())
                            score_rounds(job,ex,row,pool)
                            write_json(marker,{"id":ex.id,"source_hash":source,"config_hash":fingerprint(job),
                                               "full_job_seconds_this_invocation":time.perf_counter()-before})
                        row=json.loads((out/"results.jsonl").read_text().strip())
                        if row["id"]!=ex.id:raise ValueError("Completed result has a different question")
                        scored.append((row,json.loads((out/"round-results.json").read_text())))
                    endpoints=[r for r,_ in scored];n=len(endpoints)
                    summary={"questions":n,"original_score":sum(r["score_original"] for r in endpoints)/n,
                        "score":sum(r["score_compressed"] for r in endpoints)/n,
                        "mean_retention":sum(r["retention"] for r in endpoints)/n,
                        "mean_tokens":sum(r["final_tokens"] for r in endpoints)/n,
                        "empty":sum(not r["answer_compressed"].strip() for r in endpoints),
                        "incomplete_answers":sum(not r["answer_complete_compressed"] for r in endpoints),
                        "incomplete_compression_records":sum(c.get("completed") is False for r in endpoints
                            for t in r["rounds"] for c in t.get("candidates",[t])) ,
                        "recorded_compression_seconds":sum(r["compression_seconds"] for r in endpoints)}
                    summary["rounds"]=[{"round":k,"score":sum(rr[k-1]["score"] for _,rr in scored)/n,
                        "mean_retention":sum(rr[k-1]["retention"] for _,rr in scored)/n,
                        "mean_tokens":sum(rr[k-1]["tokens"] for _,rr in scored)/n,
                        "empty":sum(rr[k-1]["empty"] for _,rr in scored),
                        "incomplete_answers":sum(not rr[k-1]["complete"] for _,rr in scored)} for k in range(1,9)]
                    summaries[method]=summary
                    write_json(root/"comparison.json",summaries)
                    write_json(root/"status.json",{"stage":"method_complete","method":method,"questions":n})
        finally:pool.close()
        write_json(root/"complete.json",{"source_hash":source,"questions":len(examples),"methods":methods,
                   "wall_seconds_this_invocation":time.perf_counter()-started,"rounds":8})
        destination=export_results(root,summaries,cfg)
        print(json.dumps({"results":str(destination),"comparison":summaries},indent=2))
