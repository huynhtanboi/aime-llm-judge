#!/usr/bin/env python3
"""Summarize on-policy training metrics per step window.

Usage: python rl/train_trend.py <job> [<job> ...] [--window 20]
Reads s3://.../aime/train/<job>/metrics.jsonl (needs AWS_PROFILE=dataprep).
"""
import argparse
import json
import statistics as st
import subprocess

B = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train"


def load(job):
    out = subprocess.run(["aws", "s3", "cp", f"{B}/{job}/metrics.jsonl", "-"],
                         capture_output=True, text=True)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.strip()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--window", type=int, default=20)
    a = ap.parse_args()
    for job in a.jobs:
        rows = load(job)
        tr = [r for r in rows if "batch_acc" in r and "tokens" in r and "entropy" in r]
        other = [r for r in rows if "batch_acc" not in r]
        if not tr:
            print(f"== {job}: no train rows")
            continue
        print(f"== {job}  rule={tr[-1].get('rule')}  last step {tr[-1]['step']}")
        print(f"{'steps':>9} {'acc':>6} {'trunc':>6} {'tok/ro':>7} {'groups':>6} {'allC':>5} {'allW':>5} {'ent':>6} {'reward':>7}")
        last = tr[-1]["step"]
        for s0 in range(0, last + 1, a.window):
            s = [r for r in tr if s0 <= r["step"] < s0 + a.window]
            if not s:
                continue
            m = lambda k: st.mean(r[k] for r in s)
            tok = st.mean(r["tokens"] / max(r["rollouts"], 1) for r in s)
            print(f"{s0:4d}-{s0 + a.window - 1:4d} {m('batch_acc'):6.3f} {m('batch_trunc'):6.3f} {tok:7.0f} "
                  f"{m('groups'):6.1f} {m('all_correct'):5.1f} {m('all_wrong'):5.1f} {m('entropy'):6.3f} {m('mean_reward'):7.3f}")
        for e in other:
            print("  other:", json.dumps(e)[:300])


if __name__ == "__main__":
    main()
