"""Cloud verdict handling and trajectory rewards for ZMA experiments."""
import hashlib
import json
import math
import random
from pathlib import Path

from common import answer_ok, extract_answer_strict
from .exp01_direction_progress import judge as direction
from .exp01_direction_progress.reward import reward as direction_reward
from .exp02_step_position import judge as position


def load_config(path):
    config = json.loads(Path(path).read_text())
    if config.get('experiment') == 'judge_correction':
        from .exp03_judge_correction.feedback import validate_config
        return validate_config(config)
    if config.get('judge_api', {}).get('backend') != 's3':
        raise ValueError('Only the cloud S3 backend is supported')
    if config['experiment'] not in ('direction_progress', 'step_position'):
        raise ValueError('Unknown experiment')
    if config['mode'] not in ('outcome_progress', 'direction_gate'):
        raise ValueError('Unknown mode')
    if config['experiment'] == 'step_position' and config['mode'] != 'outcome_progress':
        raise ValueError('Step experiment uses outcome_progress')
    if not math.isfinite(config['beta']) or not 0 <= config['beta'] < 1:
        raise ValueError('Beta must be in [0, 1)')
    if config['boundary'] not in ('first', 'unrepaired'):
        raise ValueError('Unknown boundary')
    return config


class Experiment:
    def __init__(self, config, out, offline=False, supplied=None):
        self.config, self.offline = config, offline
        self.supplied = supplied
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.prompt = direction.PROMPT if config['experiment'] == 'direction_progress' else position.PROMPT
        self.version = direction.PROMPT_VERSION if config['experiment'] == 'direction_progress' else position.VERSION
        manifest = {'config': config, 'prompt': self.prompt, 'prompt_version': self.version,
                    'offline_fixtures': offline}
        target = self.out / 'experiment.json'
        if target.exists() and json.loads(target.read_text()) != manifest:
            raise ValueError('Output directory belongs to a different experiment configuration')
        target.write_text(json.dumps(manifest, indent=2))

    def needs_judge(self, case):
        if case['finish_reason'] != 'stop' or extract_answer_strict(case['solution']) is None:
            return False
        return (self.config['mode'] == 'direction_gate' or
                not answer_ok(case['solution'], case['gt_answer'], case['finish_reason']))

    def get_verdict(self, case, sample):
        key_data = {'case': case, 'prompt': self.prompt, 'model': self.config['judge_model'],
                    'judge_api': self.config.get('judge_api')}
        key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        if self.supplied is not None:
            verdict = self.supplied.get(f"{case['problem_id']}|{case['sample_idx']}")
            if verdict is None:
                raise ValueError('Cloud judge failed or returned no verdict')
            return verdict, key
        if self.offline:
            if 'zma_fixture' not in sample:
                raise ValueError('Missing offline fixture; offline mode never calls an API')
            return sample['zma_fixture'], key
        raise ValueError('Cloud rewards require supplied S3 judge results')

    def score(self, case, verdict):
        correct = answer_ok(case['solution'], case['gt_answer'], case['finish_reason'])
        finished = case['finish_reason'] == 'stop' and extract_answer_strict(case['solution']) is not None
        if not finished:
            return 0.0
        if self.config['mode'] == 'outcome_progress' and correct:
            return 1.0
        if self.config['experiment'] == 'direction_progress':
            return direction_reward(self.config['mode'], self.config['beta'], correct, finished, verdict)
        return position.calculate(case, verdict, self.config['beta'], self.config['boundary'])['reward']

    def score_records(self, records, problem_text, task):
        stats = {'zma_judged': 0, 'zma_failed': 0, 'zma_unknown': 0, 'zma_shuffleable_groups': 0}
        with (self.out / 'judgments.jsonl').open('a') as log:
            for rec in records:
                for sample in rec['samples']:
                    case = {'problem_id': rec['id'], 'problem': problem_text[rec['id']],
                            'gt_answer': rec['gt'], 'solution': sample['text'],
                            'sample_idx': sample['sample_idx'], 'finish_reason': sample['finish_reason']}
                    sample['pred'] = extract_answer_strict(sample['text'])
                    sample['answer_ok'] = answer_ok(sample['text'], rec['gt'], sample['finish_reason'])
                    verdict, cache_key = {}, None
                    try:
                        if self.needs_judge(case):
                            stats['zma_judged'] += 1
                            verdict, cache_key = self.get_verdict(case, sample)
                        value = self.score(case, verdict)
                    except Exception as exc:
                        verdict, value = {'judge_error': type(exc).__name__}, None
                        stats['zma_failed'] += 1
                    stats['zma_unknown'] += value is None
                    sample.update(zma_reward=value, zma_verdict=verdict, zma_cache_key=cache_key)
                    log.write(json.dumps({'task': task, 'case': case, 'cache_key': cache_key,
                        'verdict': verdict, 'reward': value, 'source': 'fixture' if self.offline else 'cloud_queue'}) + '\n')
                if self.config.get('shuffle'):
                    # Preserve correct rewards and only permute eligible wrong-answer rewards.
                    eligible = [s for s in rec['samples'] if not s['answer_ok'] and
                                s['finish_reason'] == 'stop' and s['pred'] is not None and s['zma_reward'] is not None]
                    values = [s['zma_reward'] for s in eligible]
                    stats['zma_shuffleable_groups'] += len(set(values)) > 1
                    donors = list(range(len(eligible)))
                    random.Random(f"{self.config['seed']}:{task}:{rec['id']}").shuffle(donors)
                    for i, sample in enumerate(eligible):
                        sample['zma_original_reward'] = values[i]
                        sample['zma_reward'] = values[donors[i]]
                        sample['zma_donor_sample_idx'] = eligible[donors[i]]['sample_idx']
        return stats


def centered_group(samples):
    rewards = [s['zma_reward'] for s in samples]
    if any(r is None for r in rewards):
        return [None] * len(rewards)
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]

