"""Versioned ZMA tasks carried by the existing Kraken/S3 judge queue."""
import hashlib
import json

from .exp01_direction_progress import judge as direction
from .exp02_step_position import judge as position
from .exp03_judge_correction import feedback
from .text import repair_json_escapes, repair_json_glue


def _balanced_chunks(content):
    """Brace-balanced {...} chunks in order of appearance."""
    for start in (i for i, ch in enumerate(content) if ch == '{'):
        depth = 0
        for i, ch in enumerate(content[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    yield content[start:i + 1]
                    break


def parse_verdict(content, required, source=""):
    """Last JSON object in `content` that has all `required` keys. Thinking models draft objects before the final one;
    Kimi leaves LaTeX backslashes unescaped inside strings and sometimes glues two quoted excerpts with ` and `, so the
    text is repaired (text.repair_json_escapes with the solver text as oracle, text.repair_json_glue) before decoding.
    Objects are located with raw_decode from every `{` (robust to stray braces inside strings), falling back to
    brace-balanced chunks."""
    fixed = repair_json_glue(repair_json_escapes(content, source))
    decoder = json.JSONDecoder()
    found = None
    for text in (fixed, content):
        offset = 0
        while offset < len(text):
            start = text.find('{', offset)
            if start < 0:
                break
            try:
                value, length = decoder.raw_decode(text[start:])
                if isinstance(value, dict) and required.issubset(value):
                    found = value
                offset = start + length
            except json.JSONDecodeError:
                offset = start + 1
        if found is not None:
            return found
    for chunk in _balanced_chunks(fixed):
        try:
            value = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and required.issubset(value):
            found = value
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
        return feedback.validate(parse_verdict(content, {'assessment', 'issues', 'instruction'}, task['solution']), task['solution'])
    if task['zma']['method'] == 'direction_progress':
        verdict = parse_verdict(content, {'direction', 'progress_level', 'valid_achievements'}, task['solution'])
        return direction.validate(verdict, task['solution'])
    verdict = parse_verdict(content, {'steps'}, task['solution'])
    position.validate(verdict, task['solution'])
    return verdict
