"""Compare downloaded exp03 eval shards. No cloud access or third-party dependencies."""
import argparse
import gzip
import json
import random
from pathlib import Path


def read_records(root):
    rows = {}
    for path in sorted(Path(root).glob('shard_*.jsonl.gz')):
        with gzip.open(path, 'rt') as f:
            for line in f:
                row = json.loads(line)
                key = str(row['id'])
                if key in rows:
                    raise ValueError(f'Duplicate problem {key} in {root}')
                samples = row['samples']
                indices = [s['sample_idx'] for s in samples]
                if not samples or len(set(indices)) != len(indices):
                    raise ValueError(f'Invalid samples for {key}')
                if 'correction' not in row:
                    raise ValueError('Expected exp03 correction metadata')
                rows[key] = row
    if not rows:
        raise ValueError(f'No evaluation shards in {root}')
    return rows


def accuracy(row):
    return sum(s['answer_ok'] for s in row['samples']) / len(row['samples'])


def paired_difference(base, run, iterations=10000):
    if set(base) != set(run):
        raise ValueError('Problem IDs differ; do not silently drop missing evaluations')
    ids = sorted(base)
    for key in ids:
        if len(base[key]['samples']) != len(run[key]['samples']):
            raise ValueError('Evaluation sample counts differ')
        if base[key]['gt'] != run[key]['gt']:
            raise ValueError('Reference answers differ')
    differences = [accuracy(run[k]) - accuracy(base[k]) for k in ids]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(differences) for _ in ids) / len(ids) for _ in range(iterations))
    return sum(differences) / len(ids), boot[int(.025 * iterations)], boot[int(.975 * iterations)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, help='Downloaded baseline run directory containing eval32/')
    parser.add_argument('--run', action='append', required=True, help='NAME=downloaded_run_directory; repeat for comparisons')
    parser.add_argument('--step', type=int, default=144)
    parser.add_argument('--condition', choices=['generic', 'kimi'], default='kimi')
    parser.add_argument('--task', default='dev')
    args = parser.parse_args()
    suffix = Path('eval32') / f'step{args.step}' / f'{args.task}_{args.condition}'
    base = read_records(Path(args.baseline) / suffix)
    # Import only after adding rl/ for the common answer helpers.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from zma.exp03_judge_correction.rollout import summarize
    print(f'# Correction comparison: step {args.step}, feedback={args.condition}\n')
    print('| Run | Problems | Initial accuracy | Revision accuracy | Wrong→right | Right→wrong | Fallback contexts | Delta pp [95% CI] |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for label, rows in [('baseline', base)] + [(name, read_records(Path(path) / suffix))
                     for name, path in (value.split('=', 1) for value in args.run)]:
        stats = summarize(list(rows.values()))
        def pct(value): return 'N/A' if value is None else f'{100 * value:.2f}%'
        diff, lo, hi = paired_difference(base, rows)
        print(f"| {label} | {len(rows)} | {pct(stats['initial_accuracy'])} | {pct(stats['revision_accuracy'])} | "
              f"{pct(stats['wrong_to_right'])} | {pct(stats['right_to_wrong'])} | {stats['skipped_contexts']} | "
              f'{100*diff:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |')
    print('\nIntervals use 10,000 paired problem-level bootstrap replicates, seed 0. '
          'These are per-run comparisons, not confidence intervals across training seeds. '
          'Fallbacks retain the initial answer. Joint correctness requires separate process labels. '
          'Initial tokens are shared across feedback conditions; do not double-count them when totaling costs.')


if __name__ == '__main__':
    main()
