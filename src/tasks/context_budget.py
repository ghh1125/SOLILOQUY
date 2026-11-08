"""Token-accurate initial capacity accounting for the full-coverage adapter.

Only local tokenizers are needed. No gold answer, generated text or
method score enters partitioning.
The runner continues checking actual lengths on every append and generation.
"""
from functools import lru_cache

from src.tasks.overflow import evidence_prompt, partition_source, reader_answer_input
from src.core.prompts import MEMORY_CUES, EVIDENCE_CUE, RANGE_CUE, STYLE_CUE, answer_input, execution_prompt, source_prompt
from src.core.strategies import STYLE_NAMES, EXPRESSION_GUIDANCE
from src.utils.text import segments, candidate_ranges
from src.core.scope import source_parts, options as scope_options, cue as scope_cue


def count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


class ContextBudget:
    def __init__(self, compressor_tokenizer, receiver_tokenizer, config):
        self.compressor = compressor_tokenizer
        self.receiver = receiver_tokenizer
        self.config = config
        self.capacity = {role: config['models'][role]['max_context']
                         for role in ('compressor', 'receiver')}
        if any(type(value) is not int or value < 1 for value in self.capacity.values()):
            raise ValueError('Positive context capacities required')
        self.steps = config['latent']['steps'] if config['rung'] == 'latent' else 0
        self.direct = config['latent'].get('direct_response', False)

    @lru_cache(maxsize=4)
    def _memory(self, title):
        c = lambda value: count(self.compressor, value)
        return c('\n' + title + '\n') + sum(c(cue) + 1 + c('\n') for cue in MEMORY_CUES)

    @lru_cache(maxsize=8)
    def _options(self, descriptions, stage):
        c = lambda value: count(self.compressor, value)
        cue = scope_cue(self.config) if stage == 'range' else STYLE_CUE
        orderings = [descriptions, tuple(reversed(descriptions))]
        sizes = []
        for ordering in orderings:
            if self.direct:
                size = (self._memory('Evidence for the selected span')
                        if stage == 'expression' else 0)
                for index, description in enumerate(ordering):
                    size += c(f'\n{chr(65 + index)}: {description}\n')
                    if stage == 'range':
                        size += self._memory('Evidence for this candidate')
                size += c('\n' + cue)
            else:
                table = '\n'.join(f'{chr(65 + index)}: {description}'
                                  for index, description in enumerate(ordering))
                size = c('\n' + table + '\n' + cue)
            size += self.steps + c(f'\nSelect one listed option. {stage.title()} label:')
            sizes.append(size)
        return max(sizes)

    @lru_cache(maxsize=4)
    def _decision(self, question, text):
        c = lambda value: count(self.compressor, value)
        parts = source_parts(self.compressor, text, self.config)
        spans, descriptions = scope_options(self.compressor, text, parts, self.config)
        if not spans:
            spans, descriptions = [(0, 0)], ['sentences S1 through S0']
        descriptions = tuple(descriptions)
        prompt, _ = source_prompt(self.compressor, question, text, parts, EVIDENCE_CUE)
        decision = c(prompt) + self.steps + self._options(descriptions, 'range')
        decision += 1 + max(c('\nSelected option: ' + value + '\n') for value in descriptions)
        styles = tuple(style + ': ' + EXPRESSION_GUIDANCE[style] for style in STYLE_NAMES)
        decision += self._options(styles, 'expression')
        return decision, parts, spans

    @lru_cache(maxsize=4)
    def requirements(self, question, text):
        """Reserve full configured outputs, every option and all continuous slots.

        Reverse-order readouts branch from the same prefix, so their costs take
        a maximum rather than being added twice. The return is an upper bound
        over current range/style choices, not an execution or choice of a plan.
        """
        cfg = self.config
        c = lambda value: count(self.compressor, value)
        r = lambda value: count(self.receiver, value)
        decision, parts, spans = self._decision(question, text)

        # Range indices only affect a short instruction suffix. Checking every
        # actual current span/style is CPU tokenization, never model enumeration.
        prefixes, suffixes = [], []
        memory = self._memory('Evidence for executing this particular plan') if self.direct else 0
        for span in spans:
            for style in STYLE_NAMES:
                prefix, suffix, _ = execution_prompt(self.compressor, question, text, parts,
                                                     span, style, EXPRESSION_GUIDANCE[style],
                                                     profile=cfg['editing'].get('prompt_profile','task_guided'))
                prefixes.append(prefix)
                suffixes.append(suffix)
        encoded = self.compressor(prefixes, add_special_tokens=False)['input_ids']
        suffix_cost = {suffix: c(suffix) for suffix in set(suffixes)}
        executions = [len(ids) + memory + self.steps + suffix_cost[suffix] +
                      cfg['editing']['rewrite_tokens'] for ids, suffix in zip(encoded, suffixes)]
        source_response = r(answer_input(self.receiver, question, text,
                                         cfg['evaluation'].get('answer_format','qa')))
        # make_probe adds at most seven continuous positions after the input.
        response = source_response + 7
        profile = cfg['evaluation'].get('reader_profile','standard')
        answer = r(reader_answer_input(self.receiver, question, text,
            cfg['evaluation'].get('answer_format','qa'), profile)) + cfg['evaluation']['answer_tokens']
        evidence = r(evidence_prompt(self.receiver, question, text,
            reader_profile=profile)) + cfg['editing']['rewrite_tokens']
        return {'compressor': max(decision, max(executions)),
                'receiver': max(response, answer, evidence),
                'decision': decision, 'rewrite': max(executions),
                'native_response': response,
                'final_answer': answer, 'window_reader': evidence}

    def fits(self, question, text):
        # Avoid segment construction and dozens of rendered prompts on a
        # multi-million-token source that already exceeds a role's raw capacity.
        if any(count(tokenizer, text) > self.capacity[role]
               for role, tokenizer in (('compressor', self.compressor), ('receiver', self.receiver))):
            return False
        if self._decision(question, text)[0] > self.capacity['compressor']:
            return False
        sizes = self.requirements(question, text)
        return all(sizes[role] <= limit for role, limit in self.capacity.items())

    def windows(self, question, text):
        return partition_source(text, lambda value: self.fits(question, value),
                                initial_characters=min(self.capacity.values()))
