import argparse


import copy


import hashlib


import json


from pathlib import Path


import time


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from src.utils.io_utils import write_json
    write_json(Path(path), value)


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames(source, row, *, segmenter=None):
    from src.tasks.qa_windows import validate_window_result
    from src.utils.text import segments, splice
    if segmenter is None:
        segmenter = segments
    validate_window_result(row)
    meta = row['source_windowing']
    histories = []
    for w, final in zip(meta['source_windows'], meta['output_windows']):
        text = source[w['start']:w['end']]
        history, last = [text], 0
        for step in (s for s in row['rounds'] if s.get('window', 0) == w['index']):
            number = step['round']
            assert last < number <= 8
            history.extend([text] * (number-last-1))
            if step['accepted']:
                text = splice(text, segmenter(text), step['span'], step['replacement'])
            history.append(text)
            last = number
        assert text == final, 'Recorded final window differs from replayed edits'
        history.extend([text] * (8-last))
        histories.append(history)
    return [[h[k] for h in histories] for k in range(9)]


def article(windows, original):
    return ''.join(windows) if windows == original or len(windows) == 1 else '\n\n'.join(windows)

from src.utils.text import segments, splice
from src.evaluation.benchmark_metrics import score_answer
from src.utils.io_utils import write_json

def states_for(cfg, example, row, tokenizer):
    kind=cfg["data"].get("format","rag")
    if "source_windowing" in row:
        split=None
        if kind=="quality":
            from src.tasks.quality import compact_evidence_parts
            split=lambda text:compact_evidence_parts(tokenizer,text,cfg)
        return frames(example.context,row,segmenter=split)
    text=example.context; history=[[text]];last=0
    for step in row["rounds"]:
        number=step["round"]
        if not last<number<=8:raise ValueError("Invalid round ordering")
        history.extend([[text]]*(number-last-1))
        if step["accepted"]:text=splice(text,segments(text),step["span"],step["replacement"])
        history.append([text]);last=number
    if text!=row["compressed"]:raise ValueError("Replay does not match final output")
    history.extend([[text]]*(8-last))
    return history

def score_rounds(cfg, example, row, pool):
    out=Path(cfg["output"]);path=out/"round-results.json"
    if path.exists():return json.loads(path.read_text())
    runner=pool.get(cfg["models"]["receiver"],cfg["gate"],cfg["execution"])
    tokenizer=pool.get_tokenizer(cfg["models"]["compressor"])
    states=states_for(cfg,example,row,tokenizer)
    original=states[0]
    def key(texts):return hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()
    cache={key(states[0]):(row["answer_original"],row["answer_complete_original"],0.),
           key(states[-1]):(row["answer_compressed"],row["answer_complete_compressed"],0.)}
    report=[]
    for k,texts in enumerate(states[1:],1):
        digest=key(texts); saved=out/"round-answers"/(digest+".json")
        if digest in cache:answer,complete,seconds=cache[digest]
        elif saved.exists():
            r=json.loads(saved.read_text());answer,complete,seconds=r["answer"],r["complete"],0.
        else:
            began=time.perf_counter()
            if "source_windowing" in row:
                from src.tasks.overflow import answer_windows
                answer,complete,_=answer_windows(runner,example.question,texts,
                    answer_tokens=row["answer_tokens_budget"],evidence_tokens=cfg["editing"]["rewrite_tokens"],
                    force_windowed=len(original)>1,answer_format=cfg["evaluation"].get("answer_format","qa"),
                    reader_profile=cfg["evaluation"].get("reader_profile","standard"))
            else:
                from src.core.sensing import ReceiverResponse
                answerer=ReceiverResponse(runner,cfg["sensing"],answer_format=cfg["evaluation"].get("answer_format","qa"))
                prompt,_=answerer.prompt(example.question,texts[0])
                answer,complete,_,_=runner.generate(runner.prefill(prompt),row["answer_tokens_budget"])
            seconds=time.perf_counter()-began
            saved.parent.mkdir(parents=True,exist_ok=True)
            write_json(saved,dict(answer=answer,complete=complete,seconds=seconds))
        cache[digest]=(answer,complete,0.)
        tokens=runner.count(article(texts,original))
        report.append(dict(id=example.id,round=k,score=score_answer(answer,example),answer=answer,
            complete=complete,empty=not answer.strip(),tokens=tokens,original_tokens=row["original_tokens"],
            retention=tokens/row["original_tokens"],original_score=row["score_original"],
            category=getattr(example,"metadata",{}).get("category"),new_scoring_seconds=seconds))
    write_json(path,report)
    return report
