import json
import ast
import gzip
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

RL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL))
import judge_vllm
from zma.cloud import plan
from zma.cloud_tasks import make_task, messages, decode
from zma.runtime import load_config, Experiment
from zma.cloud_tasks import parse_verdict


class CloudTests(unittest.TestCase):
    def inputs(self, name):
        folder = RL / 'zma' / {'direction_progress': 'exp01_direction_progress', 'step_position': 'exp02_step_position', 'judge_correction': 'exp03_judge_correction'}[name]
        config = load_config(folder / 'config.json')
        fixture_name = 'direction_progress' if name == 'judge_correction' else name
        rec = json.loads((RL / 'zma/tests/fixtures' / (fixture_name + '.jsonl')).read_text())
        if name == 'judge_correction':
            rec['samples'][0]['zma_fixture'] = {'assessment': 'uncertain', 'issues': [], 'instruction': 'Check your derivation.'}
        task = make_task(rec, rec['samples'][0], rec['problem'], config)
        return config, rec, task

    def test_both_schemas_roundtrip_through_existing_worker(self):
        for name in ('direction_progress', 'step_position', 'judge_correction'):
            config, rec, task = self.inputs(name)
            fixture = rec['samples'][0]['zma_fixture']
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'tasks.jsonl'
                path.write_text(json.dumps(task) + '\n')
                resp = {'content': 'Analysis\n' + json.dumps(fixture), 'finish_reason': 'stop',
                        'prompt_tokens': 100, 'completion_tokens': 100, 'reasoning_chars': 50}
                argv = ['judge_vllm.py', '--tasks', str(path), '--out-dir', tmp,
                        '--urls', 'http://fake', '--concurrency', '1']
                with patch.object(sys, 'argv', argv), patch.object(judge_vllm, 'call', return_value=(resp, None)):
                    judge_vllm.main()
                row = json.loads((Path(tmp) / 'tasks.verdicts.jsonl').read_text())
                self.assertIsNone(row['judge_error'])
                self.assertEqual(row['zma_hash'], task['key']['zma_hash'])
                self.assertIsNone(row['process_ok'])  # Never pretend new labels are taxonomy C0.
                if name == 'judge_correction':
                    self.assertEqual(row['zma_verdict'], fixture)
                    self.assertIn('raw_feedback', row)
                    continue
                supplied = {f"{rec['id']}|0": row['zma_verdict']}
                exp = Experiment(config, Path(tmp) / 'trainer', supplied=supplied)
                stats = exp.score_records([rec], {rec['id']: rec['problem']}, 'chunk0')
                self.assertEqual(stats['zma_failed'], 0)
                self.assertGreater(rec['samples'][0]['zma_reward'], 0)

    def test_semantic_steps_receive_raw_solution_and_reject_bad_coverage(self):
        import copy
        _, rec, task = self.inputs('step_position')
        solution = rec['samples'][0]['text']
        payload = json.loads(messages(task)[1]['content'])
        self.assertEqual(payload['solution'], solution)
        self.assertNotIn('steps', payload)
        fixture = rec['samples'][0]['zma_fixture']
        self.assertEqual(len(decode(task, json.dumps(fixture))['steps']), 3)
        # amendment 12/7: small omissions ('omit' 5 chars, 'tail' one line) are tolerated by the 80% coverage rule
        # and recorded as verdict['coverage']; gross problems must still raise
        for mutation in ('duplicate', 'paraphrase', 'number', 'repair'):
            bad = copy.deepcopy(fixture)
            if mutation == 'omit':
                bad['steps'][0]['text'] = bad['steps'][0]['text'][5:]
            elif mutation == 'duplicate':
                bad['steps'][1]['text'] = bad['steps'][0]['text']
            elif mutation == 'paraphrase':
                bad['steps'][0]['text'] = 'An equivalent equation is 2x + 6 = 10.'
            elif mutation == 'tail':
                bad['steps'][-1]['text'] = bad['steps'][-1]['text'].split('\n')[0]
            elif mutation == 'number':
                bad['steps'][1]['step'] = 3
            else:
                bad['steps'][-1]['repaired_at'] = 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                decode(task, json.dumps(bad))

    def test_messages_hash_and_thinking(self):
        _, _, task = self.inputs('direction_progress')
        self.assertEqual(len(messages(task)), 2)
        task['solution'] += 'tampered'
        with self.assertRaises(ValueError):
            messages(task)

    def test_cloud_plan_has_workers_and_correct_queue(self):
        config, _, _ = self.inputs('direction_progress')
        jobs = plan(config, 'zma-test', 'rl/zma/run_configs/zma-test.json')
        self.assertEqual(len(jobs), 5)
        self.assertEqual(jobs[0]['env']['THINK'], '1')
        self.assertIn('--zma-config', jobs[-1]['command'][-1])
        baseline = plan(config, 'zma-base', 'config', baseline=True)
        self.assertEqual(len(baseline), 1)
        self.assertNotIn('--zma-config', baseline[0]['command'][-1])

    def test_vllm_request_parameters(self):
        _, _, task = self.inputs('direction_progress')
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self):
                return json.dumps({'choices':[{'finish_reason':'stop','message':{'content':'{}'}}]}).encode()
        class Args:
            served_name='judge'; max_tokens=10; temperature=0; top_p=1; seed=99; chat_kwargs=None; timeout=1
        def fake(request, timeout):
            body=json.loads(request.data)
            self.assertEqual(body['chat_template_kwargs'], {'thinking':True})
            self.assertEqual(body['max_tokens'],32768)
            self.assertEqual(body['temperature'],1.0)
            self.assertEqual(timeout,3600)
            return Response()
        with patch.dict(os.environ, {'MODEL':'Kimi-K2.6'}), patch('urllib.request.urlopen', side_effect=fake):
            response, error = judge_vllm.call('http://fake', task, Args())
        self.assertIsNone(error)

    def test_last_json_handles_braces_in_strings(self):
        value = parse_verdict('draft {"steps": []}\n{"steps": [{"reason": "{x}"}]}', {'steps'})
        self.assertEqual(value['steps'][0]['reason'], '{x}')

    def test_trainer_queue_roundtrip_without_gpu_import(self):
        # Execute the actual trainer's queue function with in-memory S3 and a fake
        # single-rank collective. No GPU model or network is involved.
        config, rec, task = self.inputs('direction_progress')
        for sample in rec['samples']:
            sample['pred'] = 3 if sample['sample_idx'] == 0 else 2
            sample['answer_ok'] = sample['sample_idx'] == 1
        uploaded, paths = [], []
        job = 'zma-test-' + uuid.uuid4().hex
        def ls(path):
            if 'judge_claims' in path: return ['0.done'] if uploaded else []
            if 'judge_bytask' in path: return ['worker.jsonl']
            return []
        def cp(src, dst):
            if src.startswith('s3:'):
                row = {**uploaded[0]['key'], 'judge_error': None,
                       'zma_verdict': rec['samples'][0]['zma_fixture']}
                Path(dst).write_text(json.dumps(row) + '\n')
                paths.append(dst)
            else:
                with gzip.open(src, 'rt') as f:
                    uploaded.extend(json.loads(line) for line in f)
                paths.append(src)
            return True
        scope = dict(gzip=gzip, json=json, time=time, os=os, s3ls=ls, s3cp=cp,
                     S3_EG='s3://bucket/aime', S3_IN='s3://bucket/aime/judge_in',
                     log=lambda *a: None, dist=SimpleNamespace(broadcast_object_list=lambda *a, **kw: None),
                     has_answer=lambda s: s['finish_reason'] == 'stop' and s['pred'] is not None)
        tree = ast.parse((RL / 'train_onpolicy.py').read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('judge_chunk', '_judge_chunk_impl')]
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(RL / 'train_onpolicy.py'), 'exec'), scope)
        args = SimpleNamespace(_zma=config, judge_all=True, judge_prefix='test', judge_shards=1,
                               judge_wait_exit=0, judge_timeout=60)
        try:
            result = scope['judge_chunk']([rec], {rec['id']:rec['problem']}, args, job, 0)
            self.assertEqual(len(uploaded), 1)
            self.assertEqual(uploaded[0]['key']['zma_hash'], task['key']['zma_hash'])
            self.assertEqual(result[f"{rec['id']}|0"]['progress_level'], 3)
            # All-correct Outcome-priority groups skip the queue entirely.
            empty = scope['judge_chunk']([{**rec, 'samples':[rec['samples'][1]]}],
                                         {rec['id']:rec['problem']}, args, job + '-empty', 0)
            self.assertEqual(empty, {})
        finally:
            for path in paths:
                Path(path).unlink(missing_ok=True)
