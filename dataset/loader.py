"""Load the existing LLMInnerSpeech JSONL format without copying or downloading data."""
from dataclasses import dataclass
import json
from pathlib import Path

@dataclass(frozen=True)
class Example:
    id: str
    question: str
    context: str
    answers: tuple[str, ...]
    dataset: str

def load_examples(path, limit=None, offset=0, format='rag'):
    if format!='rag':
        from .benchmarks import load_benchmark
        yield from load_benchmark(path,format,limit,offset)
        return
    if offset < 0 or limit is not None and limit < 0:
        raise ValueError("Invalid data slice")
    found, emitted, seen = 0, 0, set()
    with Path(path).open(encoding="utf-8", newline="") as handle:
        # Iterate physical lines: U+2028/U+2029 inside JSON strings are not records.
        for number, line in enumerate(handle,1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "document" in row:
                doc = row["document"]
                segments = doc.get("segments", [])
                if row.get("retrieval") is not None:
                    hits=row["retrieval"].get("hit_ids",[])
                    if len(segments)!=3 or len(hits)!=3:
                        raise ValueError("RAG input must contain exactly three retrieved passages")
                # Match LLMInnerSpeech exp.task_evaluation.joined_rag_document exactly.
                context = "\n".join(f"Passage {i}: {s['text']}" for i,s in enumerate(segments))
                tasks = row["tasks"]
            else:
                context = row.get("context",row.get("text",""))
                tasks = [row]
                doc = row
            for task in tasks:
                identifier = str(task.get("id",doc.get("id",f"line-{number}")))
                if identifier in seen:
                    raise ValueError(f"Duplicate question identity: {identifier}")
                seen.add(identifier)
                question = task["question"]
                answers = task.get("answers",[])
                if isinstance(answers,str):
                    answers = [answers]
                if isinstance(answers,dict):
                    answers = answers.get("text",[])
                if not context.strip() or not question.strip():
                    raise ValueError(f"Empty context or question: {identifier}")
                if found < offset:
                    found += 1
                    continue
                if limit is not None and emitted >= limit:
                    return
                emitted += 1
                yield Example(identifier,question,context,tuple(answers),row.get("dataset","unknown"))
