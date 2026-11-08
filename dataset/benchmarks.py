"""Lossless local long-context benchmark readers; gold stays in scoring fields."""
from dataclasses import dataclass,field
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class BenchmarkExample:
    id: str
    question: str
    context: str
    answers: tuple[str,...]
    dataset: str
    metric: str
    metadata: dict = field(default_factory=dict)
    answer_tokens: int | None = None


def _quality(path):
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():continue
            row=json.loads(line)
            for task in row['questions']:
                options=task['options']
                if len(options)!=4 or not 1<=task['gold_label']<=4:
                    raise ValueError('QuALITY requires four options and a public gold label')
                question=task['question']+'\n\nOptions:\n'+'\n'.join(
                    f'{letter}. {text}' for letter,text in zip('ABCD',options))
                question+='\nReturn the option letter only.'
                gold=int(task['gold_label'])-1
                yield BenchmarkExample('quality:'+task['question_unique_id'],question,
                    row['article'],('ABCD'[gold],),'quality','choice_accuracy',
                    {'article_id':row['article_id'],'choices':list(options),'gold_index':gold,
                     'difficult':task['difficult']})






def load_benchmark(path,format,limit=None,offset=0):
    if offset<0 or limit is not None and limit<0:raise ValueError('Invalid slice')
    readers={'quality':_quality}
    if format not in readers:raise ValueError('Unknown benchmark format')
    seen=set();emitted=0
    for index,example in enumerate(readers[format](path)):
        if example.id in seen:raise ValueError('Duplicate benchmark question: '+example.id)
        seen.add(example.id)
        if not example.context.strip() or not example.question.strip():
            raise ValueError('Empty benchmark input')
        if index<offset:continue
        if limit is not None and emitted>=limit:return
        yield example
        emitted+=1
