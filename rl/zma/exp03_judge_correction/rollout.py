"""Persistent two-turn rollout orchestration, with injected trainer/GPU operations."""
import copy

from common import build_messages, ENABLE_THINKING
from .feedback import GENERIC, PROMPT, VERSION, REVISION, digest, revision_messages, validate


def encode(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=ENABLE_THINKING)
    return tok(text, add_special_tokens=False)['input_ids']


def summarize(records):
    n = len(records)
    initial_ok = sum(r['correction']['initial']['answer_ok'] for r in records)
    final = [sum(s['answer_ok'] for s in r['samples']) / len(r['samples']) for r in records]
    wrong = [v for r, v in zip(records, final) if not r['correction']['initial']['answer_ok']]
    right = [1-v for r, v in zip(records, final) if r['correction']['initial']['answer_ok']]
    skipped = [r for r in records if r['correction']['skip_reason']]
    valid = [v for r, v in zip(records, final) if not r['correction']['skip_reason']]
    revisions = [s for r in records for s in r['samples'] if not s.get('correction_fallback')]
    return {'contexts': n, 'initial_accuracy': initial_ok / n if n else None,
            'revision_accuracy': sum(final) / n if n else None,
            'wrong_to_right': sum(wrong) / len(wrong) if wrong else None,
            'right_to_wrong': sum(right) / len(right) if right else None,
            'initial_wrong_contexts': len(wrong), 'initial_correct_contexts': len(right),
            'skipped_contexts': len(skipped),
            'valid_context_accuracy': sum(valid) / len(valid) if valid else None,
            'revision_truncation_rate': sum(s['finish_reason'] == 'length' for s in revisions) / len(revisions) if revisions else None,
            'mean_revision_tokens': sum(s['n_tokens'] for s in revisions) / len(revisions) if revisions else None,
            'skip_reasons': {reason: sum(r['correction']['skip_reason'] == reason for r in records)
                             for reason in sorted({r['correction']['skip_reason'] for r in skipped})},
            'uncertain_feedback': sum(r['correction']['feedback'] is not None and
                                      r['correction']['feedback']['assessment'] == 'uncertain' for r in records),
            'initial_tokens': sum(r['correction']['initial']['n_tokens'] for r in records),
            'revision_tokens': sum(s['n_tokens'] for r in records for s in r['samples']
                                   if not s.get('correction_fallback'))}


class Pipeline:
    def __init__(self, config, args, llm, tok, rank, world, dist, sample, gather,
                 load, save, judge, run_tag):
        self.config, self.args, self.llm, self.tok = config, args, llm, tok
        self.rank, self.world, self.dist = rank, world, dist
        self.sample, self.gather, self.load, self.save, self.judge = sample, gather, load, save, judge
        self.run_tag = run_tag
        from pathlib import Path
        paths = [getattr(args, 'problems', None)] + [spec.split('=', 1)[1].rsplit(':', 1)[0]
                if spec.rsplit(':', 1)[-1].isdigit() else spec.split('=', 1)[1]
                for spec in (getattr(args, 'eval_task', None) or [])]
        data_hashes = {path: digest(Path(path).read_text()) for path in paths if path}
        self.signature = digest({'config': config, 'world_size': world, 'datasets': data_hashes, 'prompt': PROMPT, 'version': VERSION,
                                 'revision_prompt': REVISION, 'generic': GENERIC,
                                 'solver_prompt': build_messages('{problem}')})

    def collective(self, fn):
        """Propagate rank-local generation/tokenization errors before the next collective."""
        try:
            value = {'value': fn()}
        except Exception as exc:
            value = {'error': type(exc).__name__ + ': ' + str(exc)}
        values = [None] * self.world
        self.dist.all_gather_object(values, value)
        errors = [v['error'] for v in values if 'error' in v]
        if errors:
            raise RuntimeError('Correction rollout failed: ' + '; '.join(errors))
        return [v['value'] for v in values]

    def stage(self, key, signature, build):
        saved = self.load(key, self.rank)
        if saved is not None:
            if len(saved) != 1 or saved[0].get('signature') != signature:
                raise ValueError('Correction saved stage/config mismatch: ' + key)
            return saved[0]['records']
        records = build()
        self.save(key, [{'signature': signature, 'records': records}], self.rank)
        return records

    def run(self, problems, key, n, seed, arm, evaluation=False):
        if n % self.world:
            raise ValueError('Revision group size must be divisible by world size')
        base = digest({'manifest': self.signature, 'problems': problems, 'key': key, 'seed': seed})
        lookup = {p['id']: p for p in problems}
        if len(lookup) != len(problems):
            raise ValueError('Duplicate problem IDs in correction chunk')

        def initial_rollout():
            def local():
                mine = problems[self.rank::self.world]
                accepted, overflow = [], []
                for p in mine:
                    ids = encode(self.tok, build_messages(p['problem']))
                    if len(ids) + self.config['initial_max_tokens'] > self.config['max_context_tokens']:
                        overflow.append({'id': p['id'], 'gt': p['answer'], 'prompt_ids': ids,
                            'initial_skip': 'initial_context_overflow', 'samples': [
                            {'text': '', 'response_ids': [], 'finish_reason': 'context_overflow',
                             'n_tokens': 0, 'pred': None, 'answer_ok': False, 'sample_idx': 0}]})
                    else:
                        accepted.append(p)
                result = self.sample(self.llm, self.tok, accepted, 1,
                                     self.config['initial_max_tokens'], seed + self.rank) if accepted else []
                for r in result:
                    r['samples'][0]['sample_idx'] = 0
                return result + overflow
            by_id = {r['id']: r for part in self.collective(local) for r in part}
            return [by_id[p['id']] for p in problems]

        initials = self.stage(key + '_initial', base, initial_rollout)
        context_sig = digest({'base': base, 'arm': arm, 'initials': initials})

        def contexts():
            # Initials were persisted before queuing; fresh=False safely reuploads a
            # missing task after interruption and reuses task hashes already judged.
            eligible = [r for r in initials if not r.get('initial_skip')]
            verdicts = {}
            if arm == 'kimi' and eligible:
                queue_args = copy.copy(self.args)
                queue_args._zma = self.config
                verdicts = self.judge(eligible, {p['id']: p['problem'] for p in problems},
                                      queue_args, f'{self.run_tag}_{key}_{arm}_feedback',
                                      self.rank, fresh=False)
                if not isinstance(verdicts, dict):
                    raise RuntimeError('Correction requires synchronous feedback, not WAIT')

            def construct():
                rows = []
                for rec in initials:
                    initial = rec['samples'][0]
                    f = copy.deepcopy(GENERIC) if arm == 'generic' else verdicts.get(f"{rec['id']}|0")
                    skip = rec.get('initial_skip')
                    if not skip:
                        try:
                            validate(f, initial['text'])
                        except (ValueError, KeyError, TypeError, AttributeError):
                            skip = 'invalid_or_missing_feedback'
                    messages = revision_messages(lookup[rec['id']]['problem'], initial['text'], f) if not skip else []
                    ids = encode(self.tok, messages) if messages else []
                    if not skip and len(ids) + self.args.max_tokens > self.config['max_context_tokens']:
                        skip = 'revision_context_overflow'
                    rows.append({'id': rec['id'], 'gt': rec['gt'], 'prompt_ids': ids,
                                 'messages': messages, 'initial_prompt_ids': rec['prompt_ids'],
                                 'correction': {'initial': initial, 'feedback': f, 'arm': arm,
                                    'skip_reason': skip, 'context_hash': digest(messages),
                                    'manifest_hash': self.signature}})
                return rows
            allrows = self.collective(construct)
            if any(rows != allrows[0] for rows in allrows[1:]):
                raise RuntimeError('Correction contexts differ across ranks')
            return allrows[0]

        frozen = self.stage(key + '_' + arm + '_contexts', context_sig, contexts)
        final_sig = digest({'contexts': frozen, 'n': n, 'evaluation': evaluation, 'base': base})

        def revisions():
            valid = [r for r in frozen if not r['correction']['skip_reason']]
            inputs = [{'id': r['id'], 'answer': r['gt'], 'problem': lookup[r['id']]['problem'],
                       '_messages': r['messages']} for r in valid]
            parts = self.collective(lambda: self.sample(self.llm, self.tok, inputs, n // self.world,
                                     self.args.max_tokens, seed + 100000 + self.rank) if inputs else [])
            # All ranks now know generation succeeded before entering gather_samples.
            generated = self.gather(parts[self.rank], self.world) if inputs else []
            by_id = {r['id']: r for r in generated}
            out = []
            for ctx in frozen:
                meta = ctx['correction']
                if meta['skip_reason']:
                    # Evaluation fallback preserves denominator. Training masks ALL
                    # replicas, so initial tokens never receive a revision loss.
                    samples = [dict(meta['initial'], sample_idx=i, correction_fallback=True) for i in range(n)]
                    rec = {'id': ctx['id'], 'gt': ctx['gt'],
                           'prompt_ids': ctx['initial_prompt_ids'], 'samples': samples}
                else:
                    rec = by_id[ctx['id']]
                    if rec['prompt_ids'] != ctx['prompt_ids'] or len(rec['samples']) != n:
                        raise ValueError('Revision prompt tokens or group size mismatch')
                rec['correction'] = meta
                out.append(rec)
            return out

        return self.stage(key + '_' + arm + '_revisions', final_sig, revisions)
