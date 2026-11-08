"""Opt-in long-task edit ranges tied to the existing execution-token budget.

The complete current source remains visible to sensing and gated reading. Only
the replaceable span is bounded. No answer, gold label, target retention, round
schedule or additional model is involved.
"""
import re

from src.utils.text import Segment, segments, candidate_ranges, spread_positions
from src.core.prompts import RANGE_CUE


def enabled(config):
    return config['selection'].get('scope_profile', 'standard') == 'long_budgeted'


def count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


def capacity(config):
    # Leave one generation position for EOS. This is source-copy headroom, not
    # a promise that a model will finish or a demanded compression ratio.
    value = config['editing']['rewrite_tokens'] - 1
    if value < 1:
        raise ValueError('Long edit ranges require room for source text and EOS')
    return value


def source_parts(tokenizer, text, config):
    original = segments(text)
    if not enabled(config):
        return original
    budget = capacity(config)
    result = []
    for part in original:
        start = part.start
        while start < part.end:
            if count(tokenizer, text[start:part.end]) <= budget:
                result.append(Segment(start, part.end))
                break
            low, high = start, part.end
            while high - low > 1:
                middle = (low + high) // 2
                if count(tokenizer, text[start:middle]) <= budget:
                    low = middle
                else:
                    high = middle
            if low == start:
                raise ValueError('A source character exceeds the edit capacity')
            # Prefer a word boundary in the latter half, preserving its spaces.
            matches = list(re.finditer(r'\s+', text[start + (low-start)//2:low]))
            end = start + (low-start)//2 + matches[-1].end() if matches else low
            while end > start and count(tokenizer, text[start:end]) > budget:
                end -= 1
            if end == start:
                raise ValueError('Could not form a source-preserving edit segment')
            result.append(Segment(start, end))
            start = end
    return result


def options(tokenizer, text, parts, config):
    maximum = config['selection']['max_ranges']
    if not enabled(config):
        spans = candidate_ranges(parts, maximum)
        return spans, [f'sentences S{a+1} through S{b}' for a, b in spans]
    if not parts:
        return [], []
    budget = capacity(config)
    cache = {}

    def size(a, b):
        key = (a, b)
        if key not in cache:
            cache[key] = count(tokenizer, text[parts[a].start:parts[b-1].end])
        return cache[key]

    if any(size(i, i+1) > budget for i in range(len(parts))):
        raise ValueError('Long response segments must respect the execution budget')

    def around(center, target):
        if size(center, center+1) > target:
            return None
        low, high = 0, len(parts)
        while high - low > 1:
            radius = (low + high) // 2
            a, b = max(0, center-radius), min(len(parts), center+radius+1)
            if size(a, b) <= target:
                low = radius
            else:
                high = radius
        a, b = max(0, center-low), min(len(parts), center+low+1)
        return (a, b) if size(a, b) <= target else None

    # Existing geometric scales, now measured in executable source tokens.
    # Spatial endpoints and then interior centers avoid spending all candidates
    # on the start of the document. The model still selects exactly one span.
    targets = list(dict.fromkeys([budget, max(1, budget//2), max(1, budget//4),
                                 max(1, budget//8), 0]))
    spans = []
    if size(0, len(parts)) <= budget:
        spans.append((0, len(parts)))
    for center in spread_positions(len(parts)):
        for target in targets:
            span = (center, center+1) if target == 0 else around(center, target)
            if span is not None and span not in spans:
                spans.append(span)
                if len(spans) == maximum:
                    break
        if len(spans) == maximum:
            break
    spans = spans[:maximum]
    descriptions = [f'sentences S{a+1} through S{b}; {size(a,b)} source tokens'
                    for a, b in spans]
    return spans, descriptions


def cue(config):
    if not enabled(config):
        return RANGE_CUE
    return (
        f'Choose ONE listed range to rewrite within {config["editing"]["rewrite_tokens"]} '
        'generated tokens, including its end token. Prefer a substantial connected '
        'range with repeated background, actors or wording that can be merged while '
        'preserving distinct events and relations. For already dense text, select '
        'a local range with real wording savings; avoid repeatedly selecting a tiny '
        'compact phrase. The complete source outside this range remains readable '
        'and unchanged. The output budget is a limit, not a required length or '
        'retention rate. Internal scope representation:\n')
