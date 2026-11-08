"""Shared source-window planning and reading for static QA comparisons.

This adapter changes execution only for inputs that cannot fit complete prompts.
The source partition is independent of the compression method and its outputs.
No reader-generated evidence is fed back to the compressor.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from src.tasks.context_budget import ContextBudget
from src.tasks.overflow import PROTOCOL, SourceWindow, answer_windows, compress_windows, validate_windows


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class WindowedQA:
    def __init__(self, compressor_tokenizer, receiver, config, source_hash, *, cache_dir):
        self.receiver = receiver
        self.config = config
        self.budget = ContextBudget(compressor_tokenizer, receiver.tokenizer, config)
        self.cache_dir = Path(cache_dir)
        self.identity = {
            'protocol': PROTOCOL,
            'source_hash': source_hash,
            'models': {role: {key: config['models'][role][key]
                              for key in ('path', 'max_context')}
                       for role in ('compressor', 'receiver')},
            'policy_budget': {key: config[key] for key in
                             ('rung', 'latent', 'selection', 'editing', 'evaluation')},
        }

    def plan(self, question, text):
        identity = {**self.identity, 'question_sha256': digest(question),
                    'source_sha256': digest(text), 'source_characters': len(text)}
        key = digest(json.dumps(identity, sort_keys=True, ensure_ascii=False))
        path = self.cache_dir / (key + '.json')
        if path.exists():
            record = json.loads(path.read_text(encoding='utf-8'))
            if record['identity'] != identity:
                raise ValueError('Source-window cache identity mismatch')
            windows = []
            for entry in record['windows']:
                if any(type(entry[field]) is not int for field in ('index', 'start', 'end')):
                    raise ValueError('Source-window offsets must be integers')
                window = SourceWindow(entry['index'], entry['start'], entry['end'],
                                      text[entry['start']:entry['end']])
                if window.metadata() != entry:
                    raise ValueError('Cached source-window contents changed')
                windows.append(window)
            validate_windows(text, windows)
            return windows, key, True
        windows = self.budget.windows(question, text)
        validate_windows(text, windows)
        record = {'identity': identity, 'windows': [window.metadata() for window in windows]}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Disjoint method/shard workers may prepare the same deterministic plan.
        # Never expose partial JSON or share one temporary filename across them.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                    dir=self.cache_dir, prefix=key + '.', suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(record, handle, ensure_ascii=False, allow_nan=False)
                handle.write('\n')
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return windows, key, False

    def compress(self, editor, question, text, *, identity=False):
        windows, key, cached = self.plan(question, text)
        output, trace, probe, outputs = compress_windows(
            editor, question, text, windows, identity=identity)
        metadata = {
            'protocol': PROTOCOL, 'plan_sha256': key,
            'source_sha256': digest(text), 'source_characters': len(text),
            'source_windows': [window.metadata() for window in windows],
            'output_windows': outputs, 'plan_cache_hit': cached,
            'windowed': len(windows) > 1,
        }
        return output, trace, probe, windows, metadata

    def answer(self, question, windows, metadata, *, answer_tokens=None, cached_original=None):
        original = [window.text for window in windows]
        outputs = metadata['output_windows']
        if len(outputs) != len(original):
            raise ValueError('A source window is missing its actual output')
        budget=self.config['evaluation']['answer_tokens'] if answer_tokens is None else answer_tokens
        if type(budget) is not int or not 1<=budget<=self.config['evaluation']['answer_tokens']:
            raise ValueError('Task answer budget exceeds the reserved capacity')
        options = {'answer_tokens': budget,
                   'evidence_tokens': self.config['editing']['rewrite_tokens'],
                   'force_windowed': len(windows) > 1,
                   'answer_format': self.config['evaluation'].get('answer_format','qa'),
                   'reader_profile': self.config['evaluation'].get('reader_profile','standard')}
        if cached_original is None:
            answer0, complete0, trace0 = answer_windows(self.receiver, question, original, **options)
        else:
            answer0, complete0, trace0 = cached_original
        if original == outputs:
            answer1, complete1, trace1 = answer0, complete0, trace0
        else:
            answer1, complete1, trace1 = answer_windows(self.receiver, question, outputs, **options)
        return answer0, complete0, answer1, complete1, {
            'original': trace0, 'compressed': trace1, 'identical_input_reused': original == outputs}


def validate_window_result(row, *, original_condition=False):
    """Validate recorded coverage at export, without retokenizing model inputs."""
    value = row['source_windowing']
    windows, outputs = value['source_windows'], value['output_windows']
    if value['protocol'] != PROTOCOL or not windows or len(windows) != len(outputs):
        raise ValueError('Missing or incompatible source-window coverage')
    if value['windowed'] != (len(windows) > 1) or value['source_characters'] <= 0:
        raise ValueError('Inconsistent source-window protocol')
    cursor = 0
    for index, (window, output) in enumerate(zip(windows, outputs)):
        if (window['index'] != index or window['start'] != cursor or
                type(window['end']) is not int or window['end'] <= cursor or
                not isinstance(output, str)):
            raise ValueError('Missing, overlapping or invalid source windows')
        cursor = window['end']
        if original_condition and (len(output) != window['end'] - window['start'] or
                                   digest(output) != window['source_sha256']):
            raise ValueError('The original condition altered a source window')
    if cursor != value['source_characters']:
        raise ValueError('Incomplete source-window coverage')
    unchanged = all(len(output) == window['end'] - window['start'] and
                    digest(output) == window['source_sha256']
                    for window, output in zip(windows, outputs))
    joined = (''.join(outputs) if original_condition or unchanged or len(outputs) == 1
              else '\n\n'.join(outputs))
    if joined != row['compressed']:
        raise ValueError('Article differs from its recorded window outputs')
    if original_condition and digest(joined) != value['source_sha256']:
        raise ValueError('Uncompressed source contents changed')
    reader = row.get('window_reader')
    if reader is not None:
        for condition in ('original', 'compressed'):
            trace = reader[condition]
            if not trace or trace[-1]['stage'] != 'final_answer':
                raise ValueError('Missing final answer in the common window reader')
            read = [entry['window'] for entry in trace if entry['stage'] == 'read_window']
            if value['windowed'] and set(read) != set(range(len(windows))):
                raise ValueError('The receiver did not read every source window')
            if not value['windowed'] and (read or len(trace) != 1):
                raise ValueError('A short source must keep the original direct read')
            completed = all(entry['completed'] for entry in trace)
            if completed != row['answer_complete_' + condition]:
                raise ValueError('Reader completion state differs from actual generations')
    elif row.get('answer_original') is not None or row.get('answer_compressed') is not None:
        raise ValueError('Missing common-reader trace for evaluated source windows')
    return {key: value[key] for key in ('protocol', 'plan_sha256', 'source_sha256',
                                       'source_characters', 'source_windows', 'windowed')}
