import ast
import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

RL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL))
from zma.cloud import plan
from zma.cloud_tasks import make_task, messages, decode
from zma.runtime import load_config
from zma.exp03_judge_correction.feedback import GENERIC, validate, revision_messages
from zma.exp03_judge_correction.rollout import Pipeline, encode, summarize


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages) + '<assistant>'

    def __call__(self, text, **kwargs):
        return {'input_ids': list(text.encode())}


class LocalDist:
    def all_gather_object(self, values, value):
        values[0] = value


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(RL / 'zma/exp03_judge_correction/config.json')
        self.store, self.calls = {}, []
        self.problems = [{'id': 'p1', 'problem': 'Solve 2x = 4.', 'answer': 2},
                         {'id': 'p2', 'problem': 'Compute 1 + 1.', 'answer': 2}]
        self.feedback = {'assessment': 'issues_found', 'issues': [
            {'evidence': 'x = 3', 'reason': 'Division error', 'suggestion': 'Recheck division'}],
            'instruction': 'Recheck and return the full solution.'}
        self.tok = Tokenizer()

    def pipeline(self, missing=False):
        def sample(llm, tok, problems, n, max_tokens, seed):
            self.calls.append(('revision' if problems[0].get('_messages') else 'initial', len(problems), n))
            out = []
            for p in problems:
                revision = '_messages' in p
                texts = [('x = 2.\nANSWER: 2' if (i % 2 == 0 if revision else p['id'] == 'p2')
                          else 'x = 3.\nANSWER: 3') for i in range(n)]
                from common import build_messages
                out.append({'id': p['id'], 'gt': p['answer'],
                    'prompt_ids': encode(tok, p.get('_messages') or build_messages(p['problem'])),
                    'samples': [{'text': t, 'response_ids': list(t.encode()), 'n_tokens': len(t),
                                 'finish_reason': 'stop', 'answer_ok': t.endswith('2'),
                                 'pred': int(t[-1]), 'sample_idx': i} for i, t in enumerate(texts)]})
            return out
        def judge(recs, text, args, task, rank, fresh):
            self.calls.append(('judge', task))
            self.assertFalse(fresh)  # initial stage is already durable
            self.assertIn('train_0_initial', self.store)
            return {f"{r['id']}|0": (None if missing else
                    self.feedback if not r['samples'][0]['answer_ok'] else GENERIC) for r in recs}
        def load(key, rank): return copy.deepcopy(self.store.get(key))
        def save(key, rows, rank): self.store[key] = copy.deepcopy(rows)
        return Pipeline(self.config, SimpleNamespace(max_tokens=16384), None, self.tok, 0, 1,
                        LocalDist(), sample, lambda local, world: local, load, save, judge, 'test')

    def test_two_turn_groups_and_durable_resume(self):
        pipeline = self.pipeline()
        rows = pipeline.run(self.problems, 'train_0', 16, 0, 'kimi')
        self.assertEqual(self.calls[0], ('initial', 2, 1))
        self.assertEqual(self.calls[-1], ('revision', 2, 16))
        self.assertEqual(len(rows[0]['samples']), 16)
        self.assertNotEqual(rows[0]['correction']['context_hash'], rows[1]['correction']['context_hash'])
        for p, row in zip(self.problems, rows):
            meta = row['correction']
            self.assertEqual(row['prompt_ids'], encode(self.tok, revision_messages(
                p['problem'], meta['initial']['text'], meta['feedback'])))
            self.assertEqual(row['samples'][0]['response_ids'], list('x = 2.\nANSWER: 2'.encode()))
        count = len(self.calls)
        self.assertEqual(rows, pipeline.run(self.problems, 'train_0', 16, 0, 'kimi'))
        self.assertEqual(len(self.calls), count)
        # Resume after feedback persistence but before revision persistence.
        del self.store['train_0_kimi_revisions']
        pipeline.run(self.problems, 'train_0', 16, 0, 'kimi')
        self.assertEqual(len(self.calls), count + 1)
        self.assertEqual(self.calls[-1][0], 'revision')
        self.config['initial_max_tokens'] = 100
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.pipeline().run(self.problems, 'train_0', 16, 0, 'kimi')

    def test_failed_feedback_and_eval_fallback(self):
        rows = self.pipeline(missing=True).run(self.problems, 'train_0', 8, 0, 'kimi', evaluation=True)
        self.assertNotIn('revision', [c[0] for c in self.calls])
        self.assertTrue(all(r['correction']['skip_reason'] for r in rows))
        report = summarize(rows)
        self.assertEqual(report['revision_accuracy'], .5)
        self.assertEqual(report['wrong_to_right'], 0)
        self.assertEqual(report['right_to_wrong'], 0)
        self.assertEqual(report['revision_tokens'], 0)
        self.assertTrue(rows[0]['samples'][0]['correction_fallback'])

    def test_generic_does_not_request_feedback_and_overflow_is_not_truncated(self):
        pipeline = self.pipeline()
        self.config['max_context_tokens'] = 17000
        rows = pipeline.run(self.problems, 'train_0', 16, 0, 'generic')
        self.assertNotIn('judge', [c[0] for c in self.calls])
        self.assertTrue(all(r['correction']['skip_reason'] == 'revision_context_overflow' for r in rows))
        self.assertTrue(all(len(r['samples']) == 16 for r in rows))

    def test_two_rank_initial_assignment_and_revision_grouping(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        barrier = threading.Barrier(2, timeout=5)
        slots = [None, None]
        state, counts = {}, []
        lock = threading.Lock()
        class ThreadDist:
            def __init__(self, rank): self.rank = rank
            def all_gather_object(self, result, value):
                slots[self.rank] = copy.deepcopy(value)
                barrier.wait()
                result[:] = copy.deepcopy(slots)
                barrier.wait()
        def worker(rank):
            dist = ThreadDist(rank)
            def load(key, unused):
                barrier.wait()
                result = copy.deepcopy(state.get(key))
                barrier.wait()
                return result
            def save(key, value, unused):
                if rank == 0: state[key] = copy.deepcopy(value)
                barrier.wait()
            def sample(llm, tok, probs, n, max_tokens, seed):
                from common import build_messages
                with lock: counts.append((rank, len(probs), n))
                return [{'id': p['id'], 'gt': p['answer'],
                         'prompt_ids': encode(tok, p.get('_messages') or build_messages(p['problem'])),
                         'samples': [{'text': 'ANSWER: 2', 'response_ids': [rank + 20],
                                      'finish_reason': 'stop', 'answer_ok': True, 'pred': 2,
                                      'n_tokens': 1, 'sample_idx': i} for i in range(n)]} for p in probs]
            def gather(local, world):
                parts = [None, None]; dist.all_gather_object(parts, local)
                rows = []
                for i in range(len(local)):
                    row = copy.deepcopy(parts[0][i]); row['samples'] = []
                    for part in parts:
                        for sample_ in part[i]['samples']:
                            row['samples'].append(dict(sample_, sample_idx=len(row['samples'])))
                    rows.append(row)
                return rows
            pipeline = Pipeline(self.config, SimpleNamespace(max_tokens=16384), None, self.tok,
                                rank, 2, dist, sample, gather, load, save, None, 'test')
            return pipeline.run(self.problems, 'train_0', 16, 0, 'generic')
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, rank) for rank in range(2)]
            results = [f.result(timeout=15) for f in futures]
        self.assertEqual(results[0], results[1])
        self.assertEqual(sorted(counts), [(0, 1, 1), (0, 2, 8), (1, 1, 1), (1, 2, 8)])
        for row in results[0]:
            self.assertEqual([s['sample_idx'] for s in row['samples']], list(range(16)))

    def test_analysis_rejects_incomplete_comparisons(self):
        from zma.exp03_judge_correction.analyze import paired_difference
        rows = self.pipeline().run(self.problems, 'train_0', 8, 0, 'generic', evaluation=True)
        base = {r['id']: r for r in rows}
        self.assertEqual(paired_difference(base, base, iterations=100), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, 'IDs differ'):
            paired_difference(base, {rows[0]['id']: rows[0]}, iterations=100)
        bad = copy.deepcopy(base)
        bad['p1']['samples'].pop()
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            paired_difference(base, bad, iterations=100)

    def test_feedback_contract_and_no_ground_truth_in_task(self):
        rec = {'id': 'p', 'gt': 987}
        task = make_task(rec, {'sample_idx': 0, 'text': 'x = 3'}, 'Solve this.', self.config)
        self.assertIsNone(task['gt_answer'])
        self.assertNotIn('987', json.dumps(messages(task)))
        decoded = decode(task, json.dumps(self.feedback))
        for issue in decoded['issues']:
            self.assertTrue(issue.pop('evidence_verified'))      # amendment 12/7: verification flag recorded per issue
        self.assertEqual(decoded, self.feedback)
        bad = copy.deepcopy(self.feedback); bad['issues'][0]['evidence'] = 'invented'
        # amendment 12/7: an unverifiable quote is kept and flagged instead of rejecting the feedback
        self.assertFalse(validate(bad, 'x = 3')['issues'][0]['evidence_verified'])
        uncertain = {'assessment': 'uncertain', 'issues': [], 'instruction': 'Please verify.'}
        self.assertEqual(validate(uncertain, 'x = 3'), uncertain)
        task['zma']['version'] = 'old'
        with self.assertRaises(ValueError): messages(task)

    def test_launch_arms_and_baseline_guard(self):
        for arm in ('generic', 'kimi'):
            self.config['feedback_arm'] = arm
            jobs = plan(self.config, 'test', 'config.json')
            self.assertIn('--correction-config', jobs[-1]['command'][-1])
            self.assertNotIn('--zma-config', jobs[-1]['command'][-1])
            self.assertEqual(len(jobs), 5)  # both evaluation arms include Kimi
        self.config.update(feedback_arm='generic', eval_feedback_arms=['generic'])
        self.assertEqual(len(plan(self.config, 'test', 'config.json')), 1)
        with self.assertRaises(ValueError): plan(self.config, 'test', 'config.json', baseline=True)

    def test_actual_trainer_sampler_uses_revision_context(self):
        tree = ast.parse((RL / 'train_onpolicy.py').read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'sample']
        from common import build_messages, answer_ok, extract_answer_strict
        scope = dict(build_messages=build_messages, answer_ok=answer_ok,
                     extract_answer_strict=extract_answer_strict, ENABLE_THINKING=False)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), 'trainer_sample', 'exec'), scope)
        msgs = revision_messages('Q', 'initial text', GENERIC)
        class LLM:
            def generate(inner, prompts, params, **kwargs):
                self.assertEqual(prompts[0]['prompt_token_ids'], encode(self.tok, msgs))
                return [SimpleNamespace(outputs=[SimpleNamespace(index=0, text='ANSWER: 2',
                        token_ids=[99, 100], finish_reason='stop')])]
        with patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=lambda **kw: kw)}):
            rows = scope['sample'](LLM(), self.tok, [{'id': 'p', 'answer': 2, 'problem': 'Q',
                                                  '_messages': msgs}], 1, 20, 0)
        self.assertEqual(rows[0]['samples'][0]['response_ids'], [99, 100])
        self.assertGreater(len(rows[0]['prompt_ids']), 2)

    def test_reward_mask_and_loss_target_boundary_in_actual_trainer(self):
        # Execute the actual reward assignment: failed contexts must not train initial fallback tokens.
        tree = ast.parse((RL / 'train_onpolicy.py').read_text())
        assign = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'r' for t in n.targets)
                      and 'correction_config' in ast.unparse(n))
        scope = dict(correction_config=self.config, zma_config=None,
                     rec={'correction': {'skip_reason': 'invalid_feedback'}, 'samples': [{}, {}]})
        exec(compile(ast.Module(body=[assign], type_ignores=[]), 'rewards', 'exec'), scope)
        self.assertEqual(scope['r'], [None, None])
        # Evaluate the model's real target slice using a lightweight tensor spy.
        tree = ast.parse((RL / 'train_grpo.py').read_text())
        target = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'targets' for t in n.targets))
        class Tokens:
            def __getitem__(self, index):
                return ([10, 11, 12] + [90, 91])[index[1]]
        scope = {'input_ids': Tokens(), 'n_prompt': 3}
        exec(compile(ast.Module(body=[target], type_ignores=[]), 'targets', 'exec'), scope)
        self.assertEqual(scope['targets'], [90, 91])
