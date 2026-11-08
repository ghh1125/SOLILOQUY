"""Offline answer quality; never passed to the compression components."""
from collections import Counter
import re
import string

def extract_answer(text):
    """Same gold-independent explicit-final-answer rule as LLMInnerSpeech."""
    text=str(text).strip()
    matches=list(re.finditer(r"(?im)(?:^|\n)\s*(?:so\s+)?(?:the\s+|final\s+)?answer\s*(?:is\b|:)\s*",text))
    if not matches:
        matches=list(re.finditer(r"(?i)\bso\s+the\s+answer\s+is\b\s*",text))
    return text[matches[-1].end():].strip() if matches else text

def normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b"," ",text)
    return " ".join(text.split())

def f1(prediction, answers):
    if not answers:
        return None
    pred = normalize(extract_answer(prediction)).split()
    values = []
    for answer in answers:
        gold = normalize(answer).split()
        if not pred or not gold:
            values.append(float(pred == gold))
            continue
        common = sum((Counter(pred)&Counter(gold)).values())
        values.append(2*common/(len(pred)+len(gold)))
    return max(values)

def summarize(rows):
    if not rows:
        return {"questions":0}
    def mean(key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return sum(xs)/len(xs) if xs else None
    result = {"questions":len(rows),"f1_original":mean("f1_original"),
              "f1_compressed":mean("f1_compressed"),"retention":mean("retention"),
              "seconds":mean("seconds")}
    if result["f1_original"] is not None:
        result["f1_loss"] = result["f1_original"]-result["f1_compressed"]
    result["token_weighted_retention"] = sum(r["final_tokens"] for r in rows)/sum(r["original_tokens"] for r in rows)
    return result
