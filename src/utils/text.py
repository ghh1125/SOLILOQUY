"""Coherent spans and exact source-coordinate rendering."""
from dataclasses import dataclass
from bisect import bisect_left, bisect_right
import heapq
import re

@dataclass(frozen=True)
class Segment:
    start: int
    end: int

def segments(text):
    points = {0,len(text)}
    for match in re.finditer(r"[.!?。！？;；](?:\s+|$)|\n+",text):
        if text[match.start()] == ".":
            word = re.search(r"\b([A-Za-z]+)$",text[:match.start()])
            if word and (len(word[1]) == 1 or word[1].lower() in
                         {"mr","mrs","ms","dr","prof","sr","jr","st","vs","etc"}):
                continue
        points.add(match.end())
    points = sorted(points)
    return [Segment(a,b) for a,b in zip(points,points[1:]) if text[a:b].strip()]

def spread_positions(count):
    """Endpoints followed by bisection of the largest uncovered start interval."""
    if count <= 0:
        return []
    if count == 1:
        return [0]
    order = [0,count-1]
    gaps = [(-(count-1),0,count-1)]
    while gaps:
        _,left,right = heapq.heappop(gaps)
        if right-left <= 1:
            continue
        middle = (left+right)//2
        order.append(middle)
        for a,b in ((left,middle),(middle,right)):
            if b-a > 1:
                heapq.heappush(gaps,(-(b-a),a,b))
    return order

def candidate_ranges(parts, maximum=16):
    """Balance span widths and distribute their centers across the source.

    Full text remains available. Each subsequent width takes the location
    farthest from centers already represented, rather than spending the small
    budget on both endpoints independently for every width. These are geometric
    proposals only; the response-conditioned model still selects one plan.
    """
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Positive candidate-range budget required")
    if not parts:
        return []
    widths, w = [], 1
    while w < len(parts):
        widths.append(w)
        w *= 2
    widths.append(len(parts))
    groups = [[(i,i+w) for i in range(len(parts)-w+1)] for w in widths[:-1]]
    chosen = [(0,len(parts))]
    # Preserve the established short-text ordering when the budget already
    # covers beginning/middle/end at every available width. The new placement
    # is needed when many scales compete for too few local candidates.
    coverage_budget = 1+sum(min(3,len(group)) for group in groups)
    if maximum >= coverage_budget:
        ordered = [[group[i] for i in spread_positions(len(group))] for group in groups]
        while len(chosen) < maximum and any(ordered):
            for group in ordered:
                if group:
                    chosen.append(group.pop(0))
                    if len(chosen) == maximum:
                        break
        return chosen
    # Full text does not count as a local center: it would disguise missing
    # local coverage. Doubled centers keep the ordering exact and deterministic.
    centers = []
    while len(chosen) < maximum and any(groups):
        for group in groups:
            if group:
                def priority(span):
                    center = sum(span)
                    distance = min(abs(center-c) for c in centers) if centers else 0
                    return distance,-abs(center-len(parts)),-span[0]
                r = max(group,key=priority)
                group.remove(r)
                chosen.append(r)
                centers.append(sum(r))
                if len(chosen) == maximum:
                    break
    return chosen

def marked_article(text, parts):
    chunks, ranges, cursor = [], [], 0
    for i,s in enumerate(parts):
        marker = f"\n[S{i+1}] "
        chunks.append(marker); cursor += len(marker)
        value = text[s.start:s.end]
        ranges.append((cursor,cursor+len(value),i))
        chunks.append(value); cursor += len(value)
    return "".join(chunks), ranges

def token_segments(offsets, source_ranges):
    """Exact maximum-overlap assignment, indexed for disjoint source spans.

    Repeated or unordered token offsets are valid. Unordered, overlapping or
    degenerate source intervals retain the original general scan behavior.
    Equal overlaps choose the highest segment index, as before.
    """
    if any(start >= end or (i and source_ranges[i-1][1] > start)
           for i, (start, end, _) in enumerate(source_ranges)):
        return _scan_token_segments(offsets, source_ranges)
    starts = [start for start, _, _ in source_ranges]
    ends = [end for _, end, _ in source_ranges]
    out = []
    for a, b in offsets:
        if b <= a:
            out.append(-1)
            continue
        left, right = bisect_right(ends, a), bisect_left(starts, b)
        if left >= right:
            out.append(-1)
        elif right == left + 1:
            out.append(source_ranges[left][2])
        else:
            out.append(max((min(b,end)-max(a,start),j)
                           for start,end,j in source_ranges[left:right])[1])
    return out


def _scan_token_segments(offsets, source_ranges):
    out = []
    for a,b in offsets:
        matches = [(min(b,end)-max(a,start),j) for start,end,j in source_ranges if b>a and a<end and b>start]
        out.append(max(matches)[1] if matches else -1)
    return out

def splice(text, parts, span, replacement):
    a,b = span
    start,end = parts[a].start,parts[b-1].end
    source = text[start:end]
    if replacement.strip():
        leading = source[:len(source)-len(source.lstrip())]
        trailing = source[len(source.rstrip()):]
        replacement = leading+replacement.strip()+trailing
    else:
        replacement = ""
    return text[:start] + replacement + text[end:]
