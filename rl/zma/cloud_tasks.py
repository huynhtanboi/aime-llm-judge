"""Versioned ZMA tasks carried by the existing Kraken/S3 judge queue."""
import hashlib
import json

from .exp01_direction_progress import judge as direction
from .exp02_step_position import judge as position
from .exp03_judge_correction import feedback


def parse_verdict(content, required):
    # Thinking models can draft JSON before the final answer. Keep the last matching object.
    decoder = json.JSONDecoder()
    found, offset = None, 0
    while offset < len(content):
        start = content.find('{', offset)
        if start < 0:
            break
        try:
            value, length = decoder.raw_decode(content[start:])
            if isinstance(value, dict) and required.issubset(value):
                found = value
            offset = start + length
        except json.JSONDecodeError:
            offset = start + 1
    if found is None:
        raise ValueError('No matching final verdict JSON found')
    return found

def specification(method):
    if method == 'judge_correction':
        return feedback.PROMPT, feedback.VERSION
    if method == 'direction_progress':
        return direction.PROMPT, direction.PROMPT_VERSION
    if method == 'step_position':
        return position.PROMPT, position.VERSION
    raise ValueError('Unknown ZMA method')


def task_hash(task):
    values = {key: task[key] for key in ('problem_idx', 'problem', 'gt_answer', 'solution', 'zma')}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def make_task(rec, sample, problem, config):
    prompt, version = specification(config['experiment'])
    task = {'key': {'id': rec['id'], 'sample_idx': sample['sample_idx']},
            'problem_idx': rec['id'], 'problem': problem,
            'gt_answer': None if config['experiment'] == 'judge_correction' else rec['gt'],
            'solution': sample['text'], 'zma': {'method': config['experiment'],
            'version': version, 'prompt_hash': hashlib.sha256(prompt.encode()).hexdigest(),
            'model': config['judge_model'], 'api': config['judge_api']}}
    task['key']['zma_hash'] = task_hash(task)
    return task


def messages(task):
    info = task['zma']
    prompt, version = specification(info['method'])
    if (version != info['version'] or info['prompt_hash'] != hashlib.sha256(prompt.encode()).hexdigest()
            or task_hash(task) != task['key']['zma_hash']):
        raise ValueError('ZMA task/code version mismatch; deploy workers from the same code package')
    if info['model'] != 'Kimi-K2.6' or info['api']['chat_template_kwargs'] != {'thinking': True}:
        raise ValueError('Cloud experiments require Kimi-K2.6 thinking')
    payload = {'problem': task['problem'], 'solution': task['solution']}
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]


def decode(task, content):
    if task['zma']['method'] == 'judge_correction':
        return feedback.validate(parse_verdict(content, {'assessment', 'issues', 'instruction'}), task['solution'])
    if task['zma']['method'] == 'direction_progress':
        verdict = parse_verdict(content, {'direction', 'progress_level', 'valid_achievements'})
        return direction.validate(verdict, task['solution'])
    verdict = parse_verdict(content, {'steps'})
    position.validate(verdict, task['solution'])
    return verdict
