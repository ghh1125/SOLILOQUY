"""Download task inputs and prepare the fixed Top-3 RAG evaluation files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from config.registry import ROOT, DATASETS, absolute, paths
from . import cwq
from .retrieval import BM25Retriever

LONG_URLS = {
    "quality": "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.dev",
}


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(url, target, expected=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {url} -> {target}", flush=True)
        with urlopen(url, timeout=180) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        if expected and checksum(temporary) != expected:
            raise ValueError(f"Downloaded asset differs from the fixed source: {target}")
        temporary.replace(target)
    elif expected and checksum(target) != expected:
        raise ValueError(f"Existing asset differs from the fixed source: {target}")
    return target


def download_cwq(settings, raw_root):
    split = cwq.load_split()
    if settings["cwq_sha256"] != split["source_sha256"]:
        raise ValueError("CWQ source version differs from the fixed split")
    raw_root.mkdir(parents=True, exist_ok=True)
    target = raw_root / "ComplexWebQuestions_dev_317.json"
    provenance = target.with_suffix(".source.json")
    identity = {"upstream_sha256": split["source_sha256"],
                "split_sha256": checksum(cwq.SPLIT_PATH), "count": split["count"]}
    if target.exists():
        expected = {**identity, "prepared_sha256": checksum(target)}
        if not provenance.exists() or json.loads(provenance.read_text()) != expected:
            raise ValueError("Existing CWQ source has different preparation provenance")
        cwq.source_rows(target, split["count"])
        return target
    # Keep only the selected records from a new download. Existing official
    # source files can be reused without modifying them.
    with TemporaryDirectory(prefix="cwq-", dir=raw_root) as temporary:
        existing = raw_root / "ComplexWebQuestions_dev.json"
        source = download(settings["cwq_url"], existing if existing.exists()
                          else Path(temporary) / existing.name, split["source_sha256"])
        selected = cwq.select_records(json.loads(source.read_text()), split)
        staged = Path(temporary) / target.name
        staged.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
        staged.replace(target)
    provenance.write_text(json.dumps({**identity, "prepared_sha256": checksum(target)}, indent=2) + "\n")
    return target


def source_rows(path, dataset, count):
    if dataset == "cwq":
        return cwq.source_rows(path, count)
    with path.open() as source:
        raw = [json.loads(line) for line in itertools.islice((line for line in source if line.strip()), count)]
    return [{"id": dataset + ":" + str(row["id"]), "question": row["question"],
             "answers": row["golden_answers"]} for row in raw]


def prepare_rag(dataset, settings, data_paths, data_root, args):
    split = settings["splits"][dataset]
    raw_root = data_root / "raw"
    if dataset == "cwq":
        source = download_cwq(settings, raw_root)
    else:
        revision = settings["flashrag_revision"]
        url = f"https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/resolve/{revision}/{dataset}/{split}.jsonl"
        source = download(url, raw_root / "flashrag" / revision / dataset / (split + ".jsonl"),
                          settings["source_sha256"][dataset])
    if args.download_only:
        return
    retriever = BM25Retriever(args.endpoint or settings["endpoint"], settings["index"])
    if retriever.count() != settings["corpus_documents"]:
        raise ValueError("Build the complete corpus first with --build-index")
    tokenizer = None
    if dataset not in settings["query_full_datasets"]:
        from transformers import AutoTokenizer
        model_root = absolute(os.environ.get("LLMINNERSPEECH_MODEL_ROOT", data_paths["model_root"]))
        model = absolute(data_paths["models"][settings["query_tokenizer"]], model_root)
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    count = min(args.limit, cwq.load_split()["count"]) if dataset == "cwq" else args.limit
    rows = source_rows(source, dataset, count)
    if len(rows) != count:
        raise ValueError("Requested subset is larger than the source split")
    target = absolute(data_paths["datasets"][dataset], data_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = target.with_suffix(".preparation.json")
    identity = {"dataset": dataset, "source_sha256": checksum(source), "limit": count,
                "retrieval": settings, "selection": "first records in source order"}
    if dataset == "cwq":
        identity.update(selection="fixed evaluation split", split_sha256=checksum(cwq.SPLIT_PATH))
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError("Existing retrieval preparation uses different settings")
    elif target.exists():
        raise ValueError("Existing prepared input has no matching preparation manifest")
    else:
        manifest_path.write_text(json.dumps(identity, indent=2) + "\n")
    done = [json.loads(line) for line in target.read_text().splitlines() if line] if target.exists() else []
    if len(done) > len(rows):
        raise ValueError("Existing output is longer than the selected source")
    for old, row in zip(done, rows):
        task, = old["tasks"]
        if task != {key: row[key] for key in ("id", "question", "answers")}:
            raise ValueError("Existing retrieval output differs from its source question")

    def retrieve(row):
        query = row["question"]
        if tokenizer is not None:
            ids = tokenizer.encode(query, add_special_tokens=False)
            query = tokenizer.decode(ids[-settings["max_query_tokens"]:], skip_special_tokens=True)
        hits = retriever.search(query, settings["top_k"])
        if len(hits) != 3 or len({h["id"] for h in hits}) != 3:
            raise ValueError("Exactly three distinct passages are required")
        return {"document": {"id": row["id"], "segments": [
                    {"id": f"p{i}", "text": h["txt"], "source": h.get("title", "")}
                    for i, h in enumerate(hits)]},
                "dataset": dataset, "split": "test", "source_split": split,
                "tasks": [{key: row[key] for key in ("id", "question", "answers")}],
                "retrieval": {"hit_ids": [h["id"] for h in hits], "corpus": settings["index"]}}

    from tqdm.auto import tqdm
    with ThreadPoolExecutor(max_workers=settings["workers"]) as pool, target.open("a") as output:
        prepared = pool.map(retrieve, rows[len(done):])
        for row in tqdm(prepared, initial=len(done), total=len(rows), desc=dataset + " retrieval"):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
    print(f"Ready: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATASETS, "rag"], required=True)
    parser.add_argument("--limit", type=int, default=1000,
                        help="Maximum questions to prepare (CWQ uses its fixed 317-question split)")
    parser.add_argument("--endpoint", help="Existing Elasticsearch service URL")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    local_paths = paths()
    data_root = absolute(os.environ.get("LLMINNERSPEECH_DATA_ROOT", local_paths["data_root"]))
    if args.dataset in LONG_URLS:
        target = absolute(local_paths["datasets"][args.dataset], data_root)
        download(LONG_URLS[args.dataset], target)
        print(f"Ready: {target}")
        return
    settings = json.loads((ROOT / "config/retrieval.json").read_text())
    if args.build_index or args.download_only:
        corpus = download(settings["corpus_url"], data_root / settings["corpus_file"],
                          settings["corpus_sha256"])
        if args.build_index:
            BM25Retriever(args.endpoint or settings["endpoint"], settings["index"]).build(
                corpus, corpus.parent / "index-manifest.json", expected_count=settings["corpus_documents"])
    selected = list(settings["splits"]) if args.dataset == "rag" else [args.dataset]
    for dataset in selected:
        prepare_rag(dataset, settings, local_paths, data_root, args)


if __name__ == "__main__":
    main()
