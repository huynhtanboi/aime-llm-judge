"""Collect on-cluster judge verdicts (rl/judge_vllm.py via rl/kraken/submit_judge.sh, sharded over several jobs) into
label files that rl/train_grpo.py --labels and rl/process_quality.py read.

    # progress of the running jobs (periodic uploads land every 5 min)
    python rl/collect_judge.py status "louislzh-aime-jk-buf-*" "louislzh-aime-jk-ev-*"

    # buffer labels: one file per rollout run     -> rl/data/labels/<run>__<judge>.jsonl
    python rl/collect_judge.py buffer judge_buf48_v1 louislzh-aime-ro-q9b-v1 --jobs "louislzh-aime-jk-buf-*" --judge kimi-k2.6

    # eval labels: the task key carries the model name  -> rl/data/labels/eval/<model>__<judge>.jsonl
    python rl/collect_judge.py eval judge_eval_base --jobs "louislzh-aime-jk-ev-*" --judge kimi-k2.6

Rows keep {id, sample_idx[, task, model], process_ok, num_steps, errors, judge_error, finish_reason, completion_tokens}.
If a key appears in several rows (resumed job), the last row without judge_error wins.
"""
import argparse
import fnmatch
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_out"
KEEP = ("process_ok", "num_steps", "errors", "judge_error", "finish_reason", "completion_tokens")


def s3(*args):
    return subprocess.run(["aws", "s3", *args], check=True, capture_output=True, text=True).stdout


def list_jobs(patterns):
    names = [l.split()[-1].rstrip("/") for l in s3("ls", OUT + "/").splitlines() if l.strip().endswith("/")]
    return sorted(n for n in names if any(fnmatch.fnmatch(n, p) for p in patterns))


def fetch(job, task):
    path = f"/tmp/judge_out/{job}/{task}/verdicts.jsonl"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        s3("cp", f"{OUT}/{job}/{task}/verdicts.jsonl", path, "--only-show-errors")
    except subprocess.CalledProcessError:
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def merge(rows):
    best = {}
    for r in rows:
        k = json.dumps({x: r[x] for x in r["_key"]}, sort_keys=True)
        if k not in best or not r.get("judge_error") or best[k].get("judge_error"):
            best[k] = r
    return list(best.values())


def summary(rows):
    ok = [r for r in rows if not r.get("judge_error")]
    trunc = sum("truncated" in (r.get("judge_error") or "") for r in rows)
    gc = sum(bool(r["process_ok"]) for r in ok)
    return (f"{len(rows)} judged, {len(ok)} usable (GC {gc}, SC {len(ok) - gc}, SC share {(len(ok) - gc) / max(1, len(ok)):.3f}), "
            f"{len(rows) - len(ok)} failed ({trunc} truncated)")


def cmd_status(args):
    for job in list_jobs(args.jobs):
        tasks = [l.split()[-1].rstrip("/") for l in s3("ls", f"{OUT}/{job}/").splitlines() if l.strip().endswith("/") and l.split()[-1] != "logs/"]
        for t in tasks:
            rows = fetch(job, t)
            if rows:
                print(f"{job:30s} {t:22s} {summary(rows)}")


def collect(args):
    rows = []
    for job in list_jobs(args.jobs):
        got = fetch(job, args.task)
        print(f"{job}: {len(got)} rows", file=sys.stderr)
        rows += got
    rows = merge(rows)
    print(f"{args.task}: {summary(rows)}")
    return rows


def strip(r):
    out = {x: r[x] for x in r["_key"]}
    out.update({x: r.get(x) for x in KEEP})
    return out


def cmd_buffer(args):
    rows = collect(args)
    path = os.path.join(HERE, "data", "labels", f"{args.run}__{args.judge}.jsonl")
    rows.sort(key=lambda r: (r["id"], r["sample_idx"]))
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(strip(r), ensure_ascii=False) + "\n")
    print(f"-> {path}")


def cmd_eval(args):
    rows = collect(args)
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    for model, rs in by_model.items():
        path = os.path.join(HERE, "data", "labels", "eval", f"{model}__{args.judge}.jsonl")
        rs.sort(key=lambda r: (r["task"], r["id"], r["sample_idx"]))
        with open(path, "w") as f:
            for r in rs:
                f.write(json.dumps(strip(r), ensure_ascii=False) + "\n")
        print(f"-> {path} ({summary(rs)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status"); s.add_argument("jobs", nargs="+"); s.set_defaults(func=cmd_status)
    for name, fn in (("buffer", cmd_buffer), ("eval", cmd_eval)):
        p = sub.add_parser(name); p.add_argument("task")
        if name == "buffer":
            p.add_argument("run")
        p.add_argument("--jobs", nargs="+", required=True); p.add_argument("--judge", default="kimi-k2.6"); p.set_defaults(func=fn)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
