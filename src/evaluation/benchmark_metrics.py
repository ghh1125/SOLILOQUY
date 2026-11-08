"""Task-specific offline metrics; never available to compression decisions."""
from collections import Counter
import re
import string

from src.evaluation.metrics import extract_answer, f1


def choice_accuracy(prediction,example):
    text=extract_answer(prediction).strip().lstrip(':：').strip()
    match=re.fullmatch(r'\s*\(?([A-Da-d])\)?[.。]?\s*',text)
    if match:
        choice=ord(match[1].upper())-ord('A')
    else:
        options=example.metadata['choices']
        matches=[i for i,value in enumerate(options) if text.casefold()==value.strip().casefold()]
        choice=matches[0] if len(matches)==1 else -1
    return float(choice==example.metadata['gold_index'])






def score_answer(prediction,example):
    if prediction is None:return None
    metric=getattr(example,'metric','f1')
    if metric=='f1':return f1(prediction,example.answers)
    if metric=='choice_accuracy':return choice_accuracy(prediction,example)
    raise ValueError('Unknown benchmark metric: '+metric)
