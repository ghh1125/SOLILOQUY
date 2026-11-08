"""Reuse completed original-context answers, never expose them to compression."""
import hashlib
import json
from pathlib import Path


def input_identity(example):
    return hashlib.sha256(json.dumps(
        [example.question, example.context, example.answers], ensure_ascii=False).encode()).hexdigest()


def answer_contract(cfg):
    contract = {
        'receiver': {k: v for k, v in cfg['models']['receiver'].items() if k != 'device'},
        'sensing': cfg['sensing'],
        'execution': cfg['execution'],
        'answer_format': cfg['evaluation'].get('answer_format', 'qa'),
        'answer_tokens': cfg['evaluation']['answer_tokens'],
    }
    if cfg['execution'].get('full_coverage_windows', False):
        contract.update(evidence_tokens=cfg['editing']['rewrite_tokens'],
                        seed=cfg.get('seed'), gate=cfg.get('gate'))
    profile = cfg['evaluation'].get('reader_profile', 'standard')
    if profile != 'standard':
        contract['reader_profile'] = profile
    return contract


class OriginalAnswers:
    def __init__(self, cfg):
        self.rows = {}
        self.sources = []
        self.window_rows = {}
        directories = cfg.get('evaluation', {}).get('reuse_original_from', [])
        windowed = cfg['execution'].get('full_coverage_windows', False)
        for directory in directories:
            root = Path(directory)
            manifest = json.loads((root / 'manifest.json').read_text())
            if not (root / 'complete.json').exists():
                raise ValueError('Original-answer reuse requires a completed run')
            if answer_contract(manifest['config']) != answer_contract(cfg):
                raise ValueError('Original-answer protocol mismatch')
            results = root / 'results.jsonl'
            digest = hashlib.sha256()
            with results.open('rb') as handle:
                for line in handle:
                    digest.update(line)
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row['answer_original'] is None:
                        raise ValueError('Missing original answer')
                    value = (row['input_hash'], row['answer_tokens_budget'],
                             row['answer_original'], row['answer_complete_original'])
                    previous = self.rows.get(row['id'])
                    if previous is not None and previous != value:
                        raise ValueError('Conflicting cached original answers')
                    self.rows[row['id']] = value
                    if windowed:
                        from src.tasks.qa_windows import validate_window_result
                        validate_window_result(row)
                        window_value = {'source_windows':row['source_windowing']['source_windows'],
                                        'trace':row['window_reader']['original']}
                        if row['id'] in self.window_rows and self.window_rows[row['id']] != window_value:
                            raise ValueError('Conflicting cached original window readers')
                        self.window_rows[row['id']] = window_value
            self.sources.append({'path': str(root.resolve()), 'results_sha256': digest.hexdigest(),
                                 'source_hash': manifest['source_hash']})

    def get(self, example, answer_tokens):
        value = self.rows.get(example.id)
        if value is None:
            if self.sources:
                raise ValueError(f'Missing cached original answer: {example.id}')
            return None
        if value[:2] != (input_identity(example), answer_tokens):
            raise ValueError('Original-answer input or budget mismatch')
        return value[2:]

    def get_windowed(self, example, answer_tokens, windows):
        value = self.get(example, answer_tokens)
        if value is None:
            return None
        stored = self.window_rows.get(example.id)
        if stored is None or stored['source_windows'] != [w.metadata() for w in windows]:
            raise ValueError('Cached original source-window partition mismatch')
        return value[0], value[1], stored['trace']
