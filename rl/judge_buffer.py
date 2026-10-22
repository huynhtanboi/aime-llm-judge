"""Judge the answer-correct rollouts of a buffer (GC / SC labels for settings A and B).

    python rl/judge_buffer.py louislzh-aime-ro-q9b-v1 [--workers 12] [--per-minute 50] [--retry-failed] [--limit N]

Reads the train shards of the rollout run from S3, keeps the groups with both correct and wrong rollouts (the only
groups GRPO can use) and judges every answer-correct rollout in them with judge.judge_solution (GPT-5.6-luna through
the gateway in .env). Output rl/data/labels/<run>__<judge>.jsonl, one line per rollout:
  {id, sample_idx, process_ok, num_steps, errors, judge_error}
process_ok = (no judge_error and errors == []), the GC/SC split read by train_grpo.py --labels. Resumable: rollouts
already in the file are skipped (--retry-failed re-judges those with a judge_error).

judge_items() is shared with rl/judge_eval.py (process quality of evaluation outputs).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(HERE), ".env"))
import judge as J  # noqa: E402
from common import load_problems_jsonl  # noqa: E402
from summarize_rollouts import EGRESS, iter_shards  # noqa: E402

JUDGE_NAME = J.DEFAULT_JUDGE_MODEL.rsplit("/", 1)[-1]
LABEL_DIR = os.path.join(HERE, "data", "labels")


class RateLimiter:
    """At most `per_minute` call starts in any 60 s window, shared by all threads (the gateway allows 60/min)."""

    def __init__(self, per_minute):
        self.per_minute, self.starts, self.lock = per_minute, [], threading.Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.time()
                self.starts = [t for t in self.starts if now - t < 60]
                if len(self.starts) < self.per_minute:
                    self.starts.append(now)
                    return
                sleep_for = 60 - (now - self.starts[0]) + 0.05
            time.sleep(max(sleep_for, 0.05))


def judge_with_backoff(problem, gt, solution, pid, limiter, tries=6):
    delay = 5.0
    for attempt in range(tries):
        limiter.wait()
        try:
            # judge.py's default retries are needed: its first attempt only discovers that the model rejects
            # temperature=0 (a client-side litellm check, no request is sent) and the second attempt succeeds.
            return J.judge_solution(problem, gt, solution, problem_idx=pid), None
        except Exception as e:  # rate limits, gateway errors, unparseable verdicts
            err = f"{type(e).__name__}: {str(e)[:300]}"
            if attempt == tries - 1:
                return None, err
            time.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 120)


def read_labels(path):
    """{(id, sample_idx[, task]): row} of an existing label file (key = the row's 'key' fields)."""
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done[row_key(r)] = r
    return done


def row_key(r):
    return (r["id"], r["sample_idx"]) + ((r["task"],) if "task" in r else ())


def judge_items(items, problems, out_path, workers=12, per_minute=50, extra=None):
    """Judge items [(key, pid, text)] and append rows to out_path (jsonl). `extra` = dict of fields added per row
    (e.g. {"task": ...}); the key's fields must be id, sample_idx[, task] in that order."""
    done = read_labels(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = threading.Lock()
    limiter = RateLimiter(per_minute)
    stats = {"ok": 0, "c0": 0, "err": 0, "t0": time.time()}
    print(f"{len(done)} already judged, {len(items)} to judge with {JUDGE_NAME} via "
          f"{os.environ.get('OPENAI_API_BASE', 'default endpoint')}", flush=True)

    def work(item):
        key, pid, text = item
        p = problems[pid]
        verdict, err = judge_with_backoff(p["problem"], p["answer"], text, pid, limiter)
        row = {"id": key[0], "sample_idx": key[1], **(extra(key) if callable(extra) else (extra or {})),
               "process_ok": bool(verdict is not None and not verdict.get("errors")),
               "num_steps": verdict.get("num_steps") if verdict else None,
               "errors": verdict.get("errors", []) if verdict else [],
               "judge_error": err}
        with lock:
            if key in done:          # replaces a stale failed entry: rewrite the file
                done[key] = row
                with open(out_path, "w") as f:
                    for r in done.values():
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                done[key] = row
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["err" if err else "ok"] += 1
            stats["c0"] += row["process_ok"]
            n = stats["ok"] + stats["err"]
            if n % 50 == 0 or n == len(items):
                el = time.time() - stats["t0"]
                print(f"{n}/{len(items)} judged in {el / 60:.1f} min ({el / n:.1f} s each): "
                      f"C0 {stats['c0']}, errors {stats['err']}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(work, it) for it in items]):
            try:
                fut.result()
            except Exception as e:   # e.g. a failed file write; the row is then re-judged on the next run
                print(f"worker failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    rows = list(done.values())
    print(f"done: {len(rows)} labels in {out_path}; GC {sum(r['process_ok'] for r in rows)}, "
          f"SC {sum(1 for r in rows if not r['process_ok'] and not r['judge_error'])}, "
          f"judge errors {sum(1 for r in rows if r['judge_error'])}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--problems", default=os.path.join(HERE, "data", "train_pool.jsonl"))
    ap.add_argument("--task", default="train")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-minute", type=int, default=50, help="request-rate cap (gateway limit: 60/min)")
    ap.add_argument("--limit", type=int, default=None, help="judge at most N rollouts (smoke test)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--all-groups", action="store_true", help="also judge groups where every rollout is correct")
    args = ap.parse_args()

    out_path = os.path.join(LABEL_DIR, f"{args.run}__{JUDGE_NAME}.jsonl")
    done = read_labels(out_path)
    problems = {p["id"]: p for p in load_problems_jsonl(args.problems)}
    todo = []
    n_groups = n_mixed = 0
    for task, rec in iter_shards(f"{EGRESS}/{args.run}"):
        if task != args.task:
            continue
        n_groups += 1
        oks = [s["answer_ok"] for s in rec["samples"]]
        mixed = 0 < sum(oks) < len(oks)
        n_mixed += mixed
        if not (mixed or (args.all_groups and all(oks))):
            continue
        for s in rec["samples"]:
            if not s["answer_ok"]:
                continue
            key = (rec["id"], s["sample_idx"])
            if key in done and not (args.retry_failed and done[key].get("judge_error")):
                continue
            todo.append((key, rec["id"], s["text"]))
    todo.sort()
    if args.limit:
        todo = todo[: args.limit]
    print(f"{n_groups} groups, {n_mixed} mixed", flush=True)
    judge_items(todo, problems, out_path, args.workers, args.per_minute)


if __name__ == "__main__":
    main()
