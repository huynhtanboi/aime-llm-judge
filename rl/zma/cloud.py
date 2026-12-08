"""Plan or explicitly submit Kraken training and Kimi thinking workers."""
import argparse
import copy
import json
import os
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .runtime import load_config

ROOT = Path(__file__).resolve().parents[2]
EGRESS = 's3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime'


def plan(config, name, config_path, baseline=False, kind='all'):
    cloud, train, api = config['cloud'], config['training'], config['judge_api']
    if api['backend'] != 's3' or config['judge_model'] != 'Kimi-K2.6':
        raise ValueError('Cloud launcher requires Kimi-K2.6 with the S3 backend')
    if cloud['judge_shards'] < 1 or cloud['judge_workers'] < 1:
        raise ValueError('Judge shards/workers must be positive')
    if api['chat_template_kwargs'] != {'thinking': True}:
        raise ValueError('Thinking must be enabled')
    # Existing pod code exits successfully on WAITING_JUDGE. Without a resubmission
    # controller, keep trainers waiting rather than silently ending an unfinished run.
    if cloud['judge_wait_exit'] != 0:
        raise ValueError('Use judge_wait_exit=0 unless you implement a resubmission controller')
    jobs = []
    correction = config['experiment'] == 'judge_correction'
    if correction and baseline:
        raise ValueError('Use --arm generic for the matched correction control, not --baseline')
    needs_workers = not baseline and (not correction or config['feedback_arm'] == 'kimi'
                                     or 'kimi' in config['eval_feedback_arms'])
    if needs_workers and kind in ('all', 'workers'):
        # units a worker judges per request pool: all of its share. With TAKE=2 a single worker needed two pools for a
        # 4-shard task and fed its server ~10 concurrent requests where the kimi26dp profile is sized for 160 (12/8).
        take = max(2, -(-cloud['judge_shards'] // cloud['judge_workers']))
        for i in range(cloud['judge_workers']):
            env = {'QUEUE': cloud['judge_queue'], 'QUEUE_PREFIX': cloud['judge_prefix'],
                   'JUDGE_IN': EGRESS + '/judge_in', 'THINK': '1',
                   'TEMP': str(api['temperature']), 'MAXTOK': str(api['max_tokens']),
                   'NSHARDS': str(cloud['judge_shards']), 'SHARD': str(i % cloud['judge_shards']),
                   'IDLE_MIN': '60', 'TAKE': str(take), 'PRIORITY': 'LOW',
                   # 16k-token solutions + the 8k judge prompt + 32k thinking output exceed the 49k default context
                   'MAXLEN': str(max(65536, api['max_tokens'] + 32768))}
            # kimi26dp (TP=1 x DP=8 + expert parallel): Kimi's MLA KV cache is replicated under TP=8, which cut the
            # throughput of the TP=8 variant to a quarter (10/26 measurement); CONC is set by the kimi26dp profile
            jobs.append({'kind': 'worker', 'env': env, 'command': [
                'bash', 'rl/kraken/submit_judge.sh', f'{name}-judge-{i}', 'kimi26dp', '']})
    if kind in ('all', 'train'):
        args = ['--problems', 'rl/data/splits/train_v1.jsonl',
                '--eval-task', 'dev=rl/data/splits/dev_v1.jsonl:8', '--eval-n', '8']
        if correction:
            args += ['--eval-at-start']
        for key, value in train.items():
            args += ['--' + key.replace('_', '-'), str(value)]
        if not baseline:
            args += ['--correction-config' if correction else '--zma-config', config_path, '--judge-all', '--judge-prefix', cloud['judge_prefix'],
                     '--judge-shards', str(cloud['judge_shards']), '--judge-timeout', str(cloud['judge_timeout'])]
        if 'p4' in cloud['training_queue']:
            args += ['--cpu-offload', '--vllm-sleep', '--gpu-mem', '0.85', '--max-num-seqs', '64']
        else:
            args += ['--vllm-sleep', '--gpu-mem', '0.45']
        jobs.append({'kind': 'train', 'env': {'QUEUE': cloud['training_queue'], 'PRIORITY': 'LOW'},
                     'command': ['bash', 'rl/kraken/submit_onpolicy.sh', name, cloud['solver_model'],
                                 'answer', str(config['seed']), ' '.join(args)]})
    return jobs


def main(default_config):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='Unique Kraken job name')
    parser.add_argument('--config', default=str(default_config))
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--smoke', action='store_true', help='4 updates, small dev eval, checkpoint every update')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--arm', choices=['generic', 'kimi'], help='exp03 feedback training arm')
    parser.add_argument('--kind', choices=['all', 'train', 'workers'], default='all')
    parser.add_argument('--worker-tag', default='', help='New suffix for replacement workers on the same run queue')
    parser.add_argument('--submit', action='store_true', help='Actually submit jobs; default only prints commands')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,49}', args.name):
        parser.error('Use a lowercase job name with digits/hyphens, at most 50 characters')
    if args.worker_tag and not re.fullmatch(r'[a-z0-9-]{1,8}', args.worker_tag):
        parser.error('worker-tag must be 1-8 lowercase letters, digits or hyphens')
    config = copy.deepcopy(load_config(args.config))
    if args.arm:
        if config['experiment'] != 'judge_correction':
            parser.error('--arm is only for exp03')
        config['feedback_arm'] = args.arm
    if args.seed is not None:
        config['seed'] = args.seed
    if args.smoke:
        config['training'].update(steps=4, eval_every=4, ckpt_every=1, eval_limit=4)
    if args.steps is not None:
        config['training']['steps'] = args.steps
    # A unique queue per run prevents cross-run claims and old-worker mixing.
    config['cloud']['judge_prefix'] = args.name
    rel = f'rl/zma/run_configs/{args.name}.json'
    jobs = plan(config, args.name, rel, args.baseline, args.kind)
    for job in jobs:
        if job['kind'] == 'worker' and args.worker_tag:
            job['command'][2] += '-' + args.worker_tag
    for job in jobs:
        print(' '.join(f'{key}={shlex.quote(value)}' for key, value in job['env'].items()),
              shlex.join(job['command']), flush=True)
    if not args.submit:
        print('PLAN ONLY. Add --submit on the configured dev machine to create these cloud jobs.')
        return
    config_path = ROOT / rel
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        parser.error('This run name already has a different frozen config')
    config_path.write_text(json.dumps(config, indent=2))
    logdir = ROOT / 'rl/zma/runs' / args.name
    logdir.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs):
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        with (logdir / f'{stamp}-{index}.log').open('w') as out:
            result = subprocess.run(job['command'], cwd=ROOT, env={**os.environ, **job['env']},
                                    stdout=out, stderr=subprocess.STDOUT)
        record = {'at': stamp, **job, 'exit_code': result.returncode, 'config': rel}
        with (logdir / 'submissions.jsonl').open('a') as out:
            out.write(json.dumps(record) + '\n')
        if result.returncode:
            parser.exit(result.returncode, f'Submission failed; see {logdir}. Earlier jobs may already be running.\n')
        print(f"Submitted {job['kind']}; logs: {logdir}", flush=True)


if __name__ == '__main__':
    raise SystemExit('Use the submit.py entry point in either experiment folder')
