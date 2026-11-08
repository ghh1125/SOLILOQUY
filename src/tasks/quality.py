"""Dataset-specific source layout and complete-output execution."""

import copy
import json
import time
from src.core import editor as editor_module
from src.core.control import SharedStateEditor
from src.core.prompts import execution_prompt as base_execution_prompt
from src.utils.text import marked_article
from src.core.editor import plan_key
from src.core.scope import source_parts as long_source_parts


def long_execution_prompt(tokenizer, question, text, parts, span, style, guidance, *, profile='task_guided'):
    prefix,suffix,ranges=base_execution_prompt(tokenizer,question,text,parts,span,style,guidance,profile=profile)
    if profile!='long_factual':
        return prefix,suffix,ranges
    a,b=span
    if not 0<=a<b<=len(parts):
        raise ValueError('Invalid long execution span')
    left,right=parts[a].start,parts[b-1].end
    # Present reference and replacement as different fields. The previous
    # in-place delimiter was ignored on real long passages: output continued
    # into later source. Each original character still occurs exactly once.
    chunks=[]
    coordinates=[]
    cursor=0
    def field(label,start,end,indices):
        nonlocal cursor
        heading=f"\n{label}:\n"
        chunks.append(heading);cursor+=len(heading)
        origin=cursor
        chunks.append(text[start:end]);cursor+=end-start
        coordinates.extend((origin+parts[i].start-start,origin+parts[i].end-start,i)
                           for i in indices)
        ending=f"\nEND {label}\n"
        chunks.append(ending);cursor+=len(ending)
    field('READ-ONLY EARLIER CONTEXT',0,left,range(0,a))
    field('READ-ONLY LATER CONTEXT',right,len(text),range(b,len(parts)))
    field('PASSAGE TO REWRITE',left,right,range(a,b))
    old_article,_=marked_article(text,parts)
    if prefix.count(old_article)!=1:
        raise ValueError('Ambiguous long source coordinates')
    offset=prefix.index(old_article)
    tail=prefix[offset+len(old_article):]
    location=f'Replace ONLY sentences S{a+1} through S{b} in the article. '
    if tail.count(location)!=1:
        raise ValueError('Missing unique long replacement instruction')
    tail=tail.replace(location,
        'Rewrite only PASSAGE TO REWRITE. Earlier and later context are read-only: '
        'use them to identify a speaker or reference, but do not retell their events. '
        "Preserve the selected passage's own claims and their attribution. ",1)
    prefix=prefix[:offset]+''.join(chunks)+tail
    coordinates=sorted((offset+start,offset+end,i) for start,end,i in coordinates)
    for start,end,i in coordinates:
        if prefix[start:end]!=text[parts[i].start:parts[i].end]:
            raise ValueError('Clean execution changed source evidence')
    suffix=suffix.replace('END INTERNAL CONTROL.',
        'END INTERNAL CONTROL.\nReturn the compact replacement for PASSAGE TO REWRITE only. '
        "Finish at that passage's end; do not continue into either read-only context. ",1)
    return prefix,suffix,coordinates


class ExactResponseMemo:
    """One last frozen question/text/probe result; failed plans do not change it."""
    def __init__(self,sensing):
        self.sensing=sensing
        self.key=None
        self.probe=None
        self.value=None
        self.hits=0
        self.misses=0
        self.saved_seconds=0.

    def __getattr__(self,name):
        return getattr(self.sensing,name)

    def measure(self,question,text,probe):
        key=(question,text)
        if self.probe is probe and self.key==key and self.value is not None:
            self.hits+=1
            self.saved_seconds+=self.value.details.get('seconds',0.)
            response=copy.deepcopy(self.value)
            response.details.update(seconds=0.,reused_exact_response=True)
            return response
        response=self.sensing.measure(question,text,probe)
        self.probe,self.key,self.value=probe,key,copy.deepcopy(response)
        self.misses+=1
        return response


class LongTaskEditor(SharedStateEditor):
    """Same decisions and latent handoff; long-only execution presentation/cache."""
    def __init__(self,compressor,receiver,config):
        if config['data'].get('format') != 'quality':
            raise ValueError('LongTaskEditor is only enabled for long validation')
        super().__init__(compressor,receiver,config)
        self.sensing=ExactResponseMemo(self.sensing)
        self._attempt=0
        self._generated_tokens=0

    def _generate(self,state,span,style):
        result=super()._generate(state,span,style)
        self._generated_tokens=len(result[2])
        return result

    def _execute(self,*args,**kwargs):
        self._attempt+=1
        start=time.perf_counter()
        print(json.dumps({'event':'long_rewrite_start','attempt':self._attempt,
            'response_cache_hits':self.sensing.hits,'response_cache_misses':self.sensing.misses}),flush=True)
        old=editor_module.execution_prompt
        editor_module.execution_prompt=long_execution_prompt
        try:
            result=super()._execute(*args,**kwargs)
        finally:
            editor_module.execution_prompt=old
        result['long_execution_adapter']='separate_reference_and_passage_v2'
        result['generated_token_count']=self._generated_tokens
        result['execution_seconds']=time.perf_counter()-start
        print(json.dumps({'event':'long_rewrite_complete','attempt':self._attempt,
            'completed':result['completed'],'generated_tokens':self._generated_tokens,
            'seconds':result['execution_seconds']}),flush=True)
        return result

    def _propose(self,question,text,probe,response,memory,rejected,generator):
        # Reuse the existing failed-plan conditioning. The source hash makes
        # the exclusion expire whenever the article changes; other ranges and
        # styles are still chosen by the same response-conditioned model.
        rejected.update(getattr(self,'_identity_plans',set()))
        return super()._propose(question,text,probe,response,memory,rejected,generator)

    def compress(self,question,text,*,observer=None,**kwargs):
        self._attempt=0
        self._identity_plans=set()
        def note_progress(state,current,trace):
            # An observer also disables the shared loop's exact-identity memo:
            # an unchanged article now needs a DIFFERENT autonomous plan.
            before=state['text']
            parts=None
            added=[]
            for candidate in trace.get('candidates',[]):
                if candidate.get('completed') and candidate.get('candidate_text')==before:
                    if parts is None:
                        parts=long_source_parts(self.lm.tokenizer,before,self.config)
                    key=plan_key(before,parts,candidate['span'],candidate['style'])
                    self._identity_plans.add(key)
                    added.append({'span':candidate['span'],'style':candidate['style']})
            trace['identity_plan_exclusions']=added
            if observer is not None:observer(state,current,trace)
        output,traces,probe=super().compress(question,text,observer=note_progress,**kwargs)
        if traces:
            traces[-1]['exact_response_cache']={'hits':self.sensing.hits,'misses':self.sensing.misses,
                'estimated_compute_saved_seconds':self.sensing.saved_seconds}
        return output,traces,probe

base_clean_prompt = long_execution_prompt
import re
from src.utils.text import Segment
from src.core.scope import capacity, count


def paragraph_parts(tokenizer,text,config):
    """Exact original spans, with paragraph boundaries and existing token cap.

    Single layout newlines do not split a speaker from the rest of an utterance.
    Exceptionally long paragraphs are split only to respect the current output
    budget. Nothing is normalized, summarized, generated or taken from an answer.
    """
    boundaries=[0]+[m.end() for m in re.finditer(r'\n[ \t\r]*\n(?:[ \t\r]*\n)*',text)]+[len(text)]
    budget=capacity(config)
    result=[]
    for a,b in zip(boundaries,boundaries[1:]):
        if not text[a:b].strip():continue
        while a<b:
            if not text[a:b].strip():break
            if count(tokenizer,text[a:b])<=budget:
                result.append(Segment(a,b));break
            low,high=a,b
            while high-low>1:
                middle=(low+high)//2
                if count(tokenizer,text[a:middle])<=budget:low=middle
                else:high=middle
            if low==a:raise ValueError('A narrative character exceeds the edit budget')
            # Prefer a complete source sentence; a long sentence falls back to
            # a word boundary. Both use exactly the same existing token budget.
            matches=list(re.finditer(r'[.!?]["\'”’]?(?:\s+|$)',text[a:low]))
            if matches:
                end=a+matches[-1].end()
            else:
                spaces=list(re.finditer(r'\s+',text[a+(low-a)//2:low]))
                end=a+(low-a)//2+spaces[-1].end() if spaces else low
            while end>a and count(tokenizer,text[a:end])>budget:end-=1
            if end==a:raise ValueError('Cannot split a long narrative paragraph')
            result.append(Segment(a,end));a=end
    return result


QUALITY_IDENTITY_BINDING = (
    "Keep the source's explicit name-to-identity links. At the first mention of a "
    "retained person or object, attach the distinguishing role, affiliation or "
    "identity supplied by the source; compact name[role/group] notation is suitable. "
    "Resolve a title or pronoun to its named referent using the source context. "
    "Then shorten later mentions to the name instead of repeating the role. "
    "Do not merge people just because they share a title, and do not invent a role "
    "or copy one from the answer choices. Remove redundant wording and unrelated "
    "description; retaining an identity link does not require keeping its whole scene. "
)

QUALITY_RELATION_BINDING = (
    "Shorten descriptions and repeated claims, not the operators connecting retained "
    "claims. Keep subjects, negation, conditions and counterfactuals explicit in "
    "words or unambiguous notation. A stated reason, a contrast and a subsequent "
    "action are different relations; do not make them interchangeable by dropping "
    "their connectors. In retained quotations, keep the speaker and those links; "
    "do not replace them with an ellipsis. Keep a short source clause intact when "
    "removing its grammar would change that relation. "
)

def quality_execution_prompt(tokenizer,question,text,parts,span,style,guidance,*,profile='long_factual'):
    prefix,suffix,ranges=base_clean_prompt(tokenizer,question,text,parts,span,style,guidance,profile=profile)
    if profile!='long_factual':return prefix,suffix,ranges
    marker='Internal continuous evidence control follows; it is not text to reproduce.\n'
    position=prefix.rfind(marker)
    if position<0 or any(end>position for start,end,index in ranges):
        raise ValueError('Missing post-source QuALITY execution instruction boundary')
    prefix=prefix[:position]+QUALITY_IDENTITY_BINDING+QUALITY_RELATION_BINDING+'\n'+prefix[position:]
    return prefix,suffix,ranges


class QualityTaskEditor(LongTaskEditor):
    """Same latent controller; coherent narrative units for sensing and gates."""
    def __init__(self,compressor,receiver,config):
        if config['data'].get('format')!='quality':raise ValueError('QuALITY adapter requires narrative data')
        super().__init__(compressor,receiver,config)
        self.sensing.sensing.segmenter=lambda text:paragraph_parts(self.lm.tokenizer,text,self.config)


    def _execute(self,*args,**kwargs):
        import src.tasks.quality as execution
        previous=execution.long_execution_prompt
        execution.long_execution_prompt=quality_execution_prompt
        try:
            result=super()._execute(*args,**kwargs)
        finally:
            execution.long_execution_prompt=previous
        result['quality_execution_adapter']='compact_source_identity_v1'
        return result

    def compress(self,*args,**kwargs):
        import src.tasks.quality as execution
        previous=execution.long_source_parts
        execution.long_source_parts=paragraph_parts
        try:return super().compress(*args,**kwargs)
        finally:execution.long_source_parts=previous

from src.core.editor import LatentEditor

_original_execute=SharedStateEditor._execute

def contextual_execute(self,question,text,parts,scores,memory,plan,body_beta,
                       execution_latent,*,latent_control=None):
    if self.config['data'].get('format')!='quality':
        return _original_execute(self,question,text,parts,scores,memory,plan,
            body_beta,execution_latent,latent_control=latent_control)
    if not execution_latent or memory is None or latent_control is not None:
        raise ValueError('QuALITY contextual control requires current response memory and latent execution')
    result=LatentEditor._execute(self,question,text,parts,scores,memory,plan,
                                body_beta,True,latent_control=None)
    result['execution_control']='quality_contextual_response_v1'
    return result

def install_contextual():
    SharedStateEditor._execute=contextual_execute

from src.core.strategies import EXPRESSION_GUIDANCE
from src.utils.text import splice

ADAPTIVE_POLICY = 'source_copy_eos_with_context_chunking_v1'


def budget_for(source_tokens, input_tokens, max_context):
    if min(source_tokens, input_tokens) < 0 or max_context < 1:
        raise ValueError('Invalid output-capacity inputs')
    requested = source_tokens + 1
    available = max(0, max_context - input_tokens)
    return {'policy': ADAPTIVE_POLICY, 'source_tokens': source_tokens,
            'input_tokens': input_tokens, 'max_context': max_context,
            'requested_tokens': requested, 'available_tokens': available,
            'allocated_tokens': min(requested, available),
            'copy_headroom_fits': requested <= available}


def execution_spans(span, estimate):
    """Partition only on physical capacity; never change the selected outer span.

    Every source segment is executed once, in order, with the same chosen style.
    A minimal unit that still cannot fit copy headroom uses actual remaining room;
    its completion must still be confirmed by EOS, never by exhausting the budget.
    """
    a, b = span
    if not 0 <= a < b:
        raise ValueError('Invalid selected span')
    out = []
    while a < b:
        end = b
        info = estimate((a, end))
        while not info['copy_headroom_fits'] and end - a > 1:
            end = a + max(1, (end - a) // 2)
            info = estimate((a, end))
        out.append(((a, end), info))
        a = end
    return out


class AdaptiveOutputQualityEditor(QualityTaskEditor):
    """Shared response/latent/gates and autonomous decisions, bounded execution."""
    def __init__(self, compressor, receiver, config):
        if config['editing'].get('output_budget_policy') != ADAPTIVE_POLICY:
            raise ValueError('Explicit dynamic-output task configuration required')
        if config['selection'].get('scope_profile') != 'standard':
            raise ValueError('Dynamic execution must not impose a selected-scope cap')
        super().__init__(compressor, receiver, config)

    def _capacity(self, question, text, parts, memory, span, style):
        prefix, suffix, _ = quality_execution_prompt(self.lm.tokenizer,
            question, text, parts, span, style, EXPRESSION_GUIDANCE[style],
            profile=self.config['editing'].get('prompt_profile', 'task_guided'))
        tokens = len(self.lm.ids(prefix)) + len(self.lm.ids(suffix))
        chunks = self._memory_chunks(memory, span, 'Evidence for executing this particular plan')
        tokens += sum(len(self.lm.ids(c)) if isinstance(c, str) else c.shape[1] for c in chunks)
        tokens += self.config['latent']['steps']
        source = text[parts[span[0]].start:parts[span[1]-1].end]
        return budget_for(self.lm.count(source), tokens, self.lm.config['max_context'])

    def _generate(self, state, span, style):
        info = budget_for(self._capacity_source_tokens, state.length, self.lm.config['max_context'])
        # Verify against the actual body cache, not just a prompt-length guess.
        info['estimated_input_tokens'] = self._capacity_estimate['input_tokens']
        info['input_estimate_matches'] = state.length == info['estimated_input_tokens']
        self._last_output_capacity = info
        if not info['allocated_tokens']:
            self._generated_tokens = 0
            info['termination'] = 'no_context_headroom'
            return '', False, [], state
        result = self.lm.generate(state, info['allocated_tokens'])
        self._generated_tokens = len(result[2])
        info['generated_tokens'] = self._generated_tokens
        info['termination'] = 'eos' if result[1] else 'output_or_context_limit'
        return result

    def _execute(self, question, text, parts, scores, memory, plan, body_beta,
                 execution_latent, *, latent_control=None):
        if memory is None or not execution_latent or latent_control is not None:
            raise ValueError('Current response memory and contextual execution latent required')
        span, style = tuple(plan['span']), plan['style']
        allocations = execution_spans(span, lambda s: self._capacity(
            question, text, parts, memory, s, style))
        records = []
        started = time.perf_counter()
        for subspan, estimate in allocations:
            self._capacity_source_tokens = estimate['source_tokens']
            self._capacity_estimate = estimate
            if estimate['input_tokens'] >= self.lm.config['max_context']:
                record = {**plan, 'span': list(subspan), 'replacement': '',
                    'completed': False, 'generated_token_count': 0,
                    'output_capacity': {**estimate, 'termination': 'no_context_headroom'}}
            else:
                record = super()._execute(question, text, parts, scores, memory,
                    {**plan, 'span': list(subspan)}, body_beta, execution_latent,
                    latent_control=None)
                record['output_capacity'] = dict(self._last_output_capacity)
            records.append(record)
            if not record['completed']:
                break
        if len(allocations) == 1:
            record = records[0]
            record['execution_partition'] = [list(s) for s, _ in allocations]
            record['output_capacity_policy'] = ADAPTIVE_POLICY
            return record
        # All chunks use the same original current-state evidence and read-only
        # context. Reverse splicing preserves exact original coordinates/gaps.
        combined = text
        for record in reversed(records):
            if record['completed']:
                combined = splice(combined, parts, tuple(record['span']), record['replacement'])
        left, right = parts[span[0]].start, parts[span[1]-1].end
        replacement = combined[left:len(combined)-(len(text)-right)]
        finished = len(records) == len(allocations) and all(r['completed'] for r in records)
        result = {**plan, 'replacement': replacement, 'completed': finished,
            'body_cache_fresh': True, 'execution_input': 'selected_scope_partition_v1',
            'execution_control': 'quality_contextual_response_v1',
            'execution_prompt_profile': self.config['editing']['prompt_profile'],
            'output_capacity_policy': ADAPTIVE_POLICY,
            'execution_partition': [list(s) for s, _ in allocations],
            'execution_chunks': records, 'execution_latent': [], 'attention': {},
            'generated_token_count': sum(r['generated_token_count'] for r in records),
            'execution_seconds': time.perf_counter()-started,
            'all_chunks_required_for_application': True}
        # The outer editor's existing completed/nonempty/shorter check applies
        # atomically. An incomplete partition is never partially installed.
        return result

original_paragraph_parts = paragraph_parts
from dataclasses import dataclass
from src.utils.text import segments

COMPLETION_POLICY = 'physical_capacity_complete_partition_v1'
EVIDENCE_PROFILE = 'single_paragraph_sentence_fallback_v1'


def compact_evidence_parts(tokenizer, text, config):
    """Retain paragraph evidence except when one unit contains multiple claims.

    A single scalar over the whole document cancels under the existing
    document-mass-preserving gate. Reuse the sentence splitter on a same-length
    layout view only in that case. Original source characters/coordinates stay
    unchanged; no answer, gold, length target or new learned component.
    """
    parts = original_paragraph_parts(tokenizer, text, config)
    if (config.get('data', {}).get('format') != 'quality'
            or config.get('editing', {}).get('evidence_profile') != EVIDENCE_PROFILE
            or len(parts) != 1):
        return parts
    part = parts[0]
    layout = text[part.start:part.end].replace('\n', ' ').replace('\r', ' ')
    finer = [Segment(part.start+p.start, part.start+p.end) for p in segments(layout)]
    return finer if len(finer) > 1 else parts


def repetitive_tail(ids):
    # Only exact, sustained periodic degeneration; not ordinary repeated names.
    for period in range(1, 17):
        required = max(64, 4 * period)
        if len(ids) >= required and all(ids[-j-1] == ids[-j-period-1]
                                       for j in range(required-period)):
            return period
    return None


def generate_complete(lm, state):
    available = max(0, lm.config['max_context'] - state.length)
    info = {'policy': COMPLETION_POLICY, 'input_tokens': state.length,
            'allocated_tokens': available, 'max_context': lm.config['max_context']}
    ids = []; finished = False
    reason = 'context_limit'
    # Test EOS at the last cache position too. Never declare a token limit EOS.
    for step in range(available + 1):
        token = int(state.logits[0].argmax())
        if token in lm.eos:
            finished = True; reason = 'eos'; break
        if step == available:
            break
        ids.append(token)
        period = repetitive_tail(ids)
        if period is not None:
            reason = 'periodic_generation'; info['repeat_period'] = period; break
        state = lm.append_ids(state, [token])
    output = lm.tokenizer.decode(ids, skip_special_tokens=True)
    if finished and not output.strip():
        finished = False; reason = 'empty_output'
    info.update(termination=reason, generated_tokens=len(ids), completed=finished)
    return output, finished, ids, state, info


def split_position(text, start, end):
    """Exact coverage; prefer paragraphs, then sentences, then word boundaries."""
    value = text[start:end]; middle = (start + end) / 2
    for pattern in (r'\n\s*\n', r'[.!?][\"\u201d\u2019]?\s+', r'\s+'):
        choices = [start + m.end() for m in re.finditer(pattern, value)
                   if value[:m.end()].strip() and value[m.end():].strip()]
        if choices:
            return min(choices, key=lambda p: abs(p-middle))
    raise RuntimeError('Unfinished indivisible source unit; no partial result may be scored')


def complete_interval(text, start, end, attempt, attempts, leaves):
    began = time.perf_counter()
    record = attempt(start, end)
    valid = bool(record['completed'] and record['replacement'].strip())
    attempts.append({'source_start': start, 'source_end': end,
        'completed': valid, 'seconds': time.perf_counter()-began,
        'output_capacity': record.get('output_capacity'),
        'generated_tokens': record.get('generated_token_count', 0)})
    if valid:
        leaves.append({'source_start': start, 'source_end': end, **record})
        return
    cut = split_position(text, start, end)
    complete_interval(text, start, cut, attempt, attempts, leaves)
    complete_interval(text, cut, end, attempt, attempts, leaves)


def merge_leaves(leaves, start, end):
    cursor = start
    for record in leaves:
        if (record['source_start'] != cursor or not record['completed']
                or not record['replacement'].strip()):
            raise RuntimeError('Missing, reordered, or unfinished compression interval')
        cursor = record['source_end']
    if cursor != end:
        raise RuntimeError('Incomplete source coverage')
    if len(leaves) == 1:
        return leaves[0]['replacement']
    return '\n'.join(record['replacement'].strip() for record in leaves)






@dataclass
class IntervalMemory:
    """Keep parent-segment response anchors when execution splits a paragraph."""
    parent: object
    owners: list

    def _bounds(self, span):
        a, b = (0, len(self.owners)) if span is None else span
        if not 0 <= a < b <= len(self.owners):
            raise ValueError('Invalid execution memory interval')
        return a, b

    def slots(self, span=None):
        a, b = self._bounds(span)
        return self.parent.slots((self.owners[a], self.owners[b-1]+1))


def interval_view(parts, scores, memory, start, end):
    refined = []; owners = []
    for i, part in enumerate(parts):
        bounds = sorted({part.start, part.end, *[p for p in (start, end) if part.start < p < part.end]})
        for a, b in zip(bounds, bounds[1:]):
            refined.append(Segment(a, b)); owners.append(i)
    indices = [i for i, p in enumerate(refined) if p.start >= start and p.end <= end]
    if not indices or refined[indices[0]].start != start or refined[indices[-1]].end != end:
        raise ValueError('Execution interval does not cover source boundaries')
    return refined, [scores[i] for i in owners], IntervalMemory(memory, owners), (indices[0], indices[-1]+1)


class CompleteQualityEditor(AdaptiveOutputQualityEditor):
    def __init__(self, compressor, receiver, config):
        if config['editing'].get('output_budget_policy') != COMPLETION_POLICY:
            raise ValueError('Complete-output policy must be explicit in configuration')
        if config['selection'].get('scope_profile') != 'standard':
            raise ValueError('Completion repair must not restrict autonomous scope selection')
        if config['editing'].get('evidence_profile') != EVIDENCE_PROFILE:
            raise ValueError('Complete QuALITY run requires explicit compact-evidence profile')
        QualityTaskEditor.__init__(self, compressor, receiver, config)
        self.sensing.sensing.segmenter = lambda text: compact_evidence_parts(
            self.lm.tokenizer, text, self.config)

    def compress(self, *args, **kwargs):
        import src.tasks.quality as quality_execution
        previous = quality_execution.paragraph_parts
        quality_execution.paragraph_parts = compact_evidence_parts
        try:
            return super().compress(*args, **kwargs)
        finally:
            quality_execution.paragraph_parts = previous

    def _generate(self, state, span, style):
        output, complete, ids, state, info = generate_complete(self.lm, state)
        self._generated_tokens = len(ids); self._last_output_capacity = info
        return output, complete, ids, state

    def _execute(self, question, text, parts, scores, memory, plan, body_beta,
                 execution_latent, *, latent_control=None):
        if memory is None or not execution_latent or latent_control is not None:
            raise ValueError('Current response memory and contextual execution required')
        a, b = plan['span']; start, end = parts[a].start, parts[b-1].end
        attempts = []; leaves = []; began = time.perf_counter()
        def attempt(left, right):
            local_parts, local_scores, local_memory, span = interval_view(
                parts, scores, memory, left, right)
            estimate = self._capacity(question, text, local_parts, local_memory, span, plan['style'])
            if estimate['input_tokens'] >= self.lm.config['max_context']:
                return {'replacement': '', 'completed': False, 'generated_token_count': 0,
                        'output_capacity': {**estimate, 'termination': 'input_capacity'}}
            # Original source, shared gradients, same chosen style, fresh body
            # context + six latent steps; no new range/style sampling.
            record = QualityTaskEditor._execute(self, question, text, local_parts, local_scores,
                local_memory, {**plan, 'span': list(span)}, body_beta, execution_latent,
                latent_control=None)
            record['output_capacity'] = dict(self._last_output_capacity)
            return record
        complete_interval(text, start, end, attempt, attempts, leaves)
        replacement = merge_leaves(leaves, start, end)
        return {**plan, 'replacement': replacement, 'completed': True,
            'body_cache_fresh': True, 'execution_control': 'quality_contextual_response_v1',
            'execution_input': 'complete_selected_interval',
            'execution_prompt_profile': self.config['editing']['prompt_profile'],
            'execution_completion': COMPLETION_POLICY, 'execution_chunks': leaves,
            'execution_attempts': attempts, 'recovered_attempts': sum(not a['completed'] for a in attempts),
            'generated_token_count': sum(a['generated_tokens'] for a in attempts),
            'execution_seconds': time.perf_counter()-began,
            'execution_latent': leaves[0].get('execution_latent', []),
            'attention': leaves[0].get('attention', {}),
            'all_chunks_required_for_application': True}
