"""PLAN_N 6.1 human-annotation pools: judge_cal / judge_test, split by problem family, from base-model calibration
rollouts on train_v1 (rl/kraken/submit_rollout.sh ... calib=rl/data/splits/train_v1.jsonl) plus, optionally, trained-model
training rollouts (train_rollouts/step<k>/train shards of PLAN_N runs) so the pools cover the trained conditions.

    python rl/make_human_pools.py --base s3://.../rollouts/louislzh-aime-n-calib-base \
        --trained s3://.../train/louislzh-aime-op-n02-o-s0-lr1kl0/train_rollouts/step48 ... \
        --per-pool 300 --quota 200,70,30 --seed 20261204

Per pool (target quota correct / wrong-with-answer / no-answer-or-truncated, PLAN_N 6.1): problems are first split into
two disjoint sets by family (seeded); within each set, trajectories are drawn uniformly at random within each
(outcome stratum x length tercile) cell, at most 2 per problem, ~70% from the base model and ~30% from trained models
when trained sources are given. Every row records its source, inclusion probability (cell draws / cell size) and the
Kimi label if the source already carried one (training snapshots do) -- never shown to annotators.

Outputs under rl/data/human/:
  judge_cal_v1.jsonl, judge_test_v1.jsonl    full records (sealed key: source, answer_ok, judge labels)
  sheet_cal_v1.csv,  sheet_test_v1.csv        blinded annotation sheets: blind_id, problem, solution, empty form columns
  gold_cal_v1.csv,   gold_test_v1.csv         blind_id -> gold answer (for the outcome check AFTER the process judgement)
  human_pools_manifest_v1.json                counts, quotas, seeds, sources, sha256 of every file
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_problems_jsonl  # noqa: E402
from summarize_rollouts import iter_shards  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FORM = ["process_valid (yes/no/unclear)", "first_error_type (E1-E6/other/none)", "first_error_step_or_anchor",
        "evidence_quote", "math_reason", "essential_justification_missing (yes/no)", "error_explicitly_retracted (yes/no/na)",
        "error_repaired_later (yes/no/na)", "final_derivation_depends_on_error (yes/no/na)", "answer_matches_gold (fill AFTER)",
        "unclear_reason", "annotator", "minutes"]


def stratum(s):
    if s["answer_ok"]:
        return "correct"
    if s.get("finish_reason") == "stop" and s.get("pred") is not None:
        return "wrong"
    return "noanswer"


def collect(root, source, problems):
    rows = []
    for task, rec in iter_shards(root):
        if rec["id"] not in problems:
            continue
        for s in rec["samples"]:
            if not s.get("text"):
                continue
            rows.append({"problem_id": rec["id"], "source": source, "task": task, "sample_idx": s["sample_idx"],
                         "text": s["text"], "n_tokens": s.get("n_tokens"), "finish_reason": s.get("finish_reason"),
                         "pred": s.get("pred"), "answer_ok": bool(s["answer_ok"]), "stratum": stratum(s),
                         "kimi_process_ok": s.get("process_ok"), "kimi_label": s.get("label"),
                         "kimi_errors": s.get("errors")})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="rollout dir of the base model on train_v1 (local or s3)")
    ap.add_argument("--trained", nargs="*", default=[], help="train_rollouts/step<k> dirs of trained runs (local or s3)")
    ap.add_argument("--problems", default=os.path.join(HERE, "data", "splits", "train_v1.jsonl"))
    ap.add_argument("--per-pool", type=int, default=300)
    ap.add_argument("--quota", default="200,70,30", help="correct,wrong,noanswer per pool")
    ap.add_argument("--trained-share", type=float, default=0.3)
    ap.add_argument("--max-per-problem", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    probs = {p["id"]: p for p in load_problems_jsonl(args.problems)}
    fam = {p["id"]: p.get("problem_family_id", p["id"]) for p in probs.values()}
    quota = dict(zip(("correct", "wrong", "noanswer"), map(int, args.quota.split(","))))
    assert sum(quota.values()) == args.per_pool

    rows = collect(args.base, "base", probs)
    for d in args.trained:
        rows += collect(d, "trained:" + d.rstrip("/").split("/")[-3] + "/" + d.rstrip("/").split("/")[-1], probs)
    print(f"candidates: {len(rows)} ({sum(r['source'] == 'base' for r in rows)} base, "
          f"{sum(r['source'] != 'base' for r in rows)} trained); strata "
          f"{ {k: sum(r['stratum'] == k for r in rows) for k in quota} }")

    # problem families -> two disjoint pools
    fams = sorted(set(fam.values())); rng.shuffle(fams)
    pool_of = {f: ("cal" if i % 2 == 0 else "test") for i, f in enumerate(fams)}
    # length terciles over all candidates with a token count
    lens = sorted(r["n_tokens"] for r in rows if r["n_tokens"])
    t1, t2 = lens[len(lens) // 3], lens[2 * len(lens) // 3]
    tercile = lambda n: 0 if (n or 0) < t1 else 1 if (n or 0) < t2 else 2  # noqa: E731

    pools, manifest_cells = {"cal": [], "test": []}, {}
    for pool in ("cal", "test"):
        cand = [r for r in rows if pool_of[fam[r["problem_id"]]] == pool]
        per_problem = {}
        for strat, q in quota.items():
            for src_kind, share in (("trained", args.trained_share if args.trained else 0.0), ("base", 1.0)):
                want = round(q * share) if src_kind == "trained" else q - sum(1 for r in pools[pool] if r["stratum"] == strat)
                if want <= 0:
                    continue
                cells = {}
                for r in cand:
                    if r["stratum"] != strat or (r["source"] == "base") != (src_kind == "base"):
                        continue
                    cells.setdefault(tercile(r["n_tokens"]), []).append(r)
                if not cells:
                    continue
                per_cell = {c: want // len(cells) + (1 if i < want % len(cells) else 0) for i, c in enumerate(sorted(cells))}
                for c, lst in sorted(cells.items()):
                    rng.shuffle(lst)
                    taken = 0
                    for r in lst:
                        if taken >= per_cell[c]:
                            break
                        if per_problem.get(r["problem_id"], 0) >= args.max_per_problem:
                            continue
                        r = dict(r, pool=pool, length_tercile=c, inclusion_prob=min(1.0, per_cell[c] / len(lst)), cell_size=len(lst))
                        pools[pool].append(r); per_problem[r["problem_id"]] = per_problem.get(r["problem_id"], 0) + 1; taken += 1
                    manifest_cells[f"{pool}/{strat}/{src_kind}/len{c}"] = {"size": len(lst), "drawn": taken, "wanted": per_cell[c]}
        got = {k: sum(r["stratum"] == k for r in pools[pool]) for k in quota}
        print(f"{pool}: {len(pools[pool])} rows, strata {got} (quota {quota}), problems {len(per_problem)}")

    out = os.path.join(HERE, "data", "human"); os.makedirs(out, exist_ok=True)
    files = {}
    for pool in ("cal", "test"):
        rows_p = pools[pool]; rng.shuffle(rows_p)
        for i, r in enumerate(rows_p):
            r["blind_id"] = f"{pool[0].upper()}{i:03d}"
        p_json = os.path.join(out, f"judge_{pool}_{args.version}.jsonl")
        with open(p_json, "w") as f:
            for r in rows_p:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        p_sheet = os.path.join(out, f"sheet_{pool}_{args.version}.csv")
        with open(p_sheet, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["blind_id", "problem", "solution"] + FORM)
            for r in rows_p:
                w.writerow([r["blind_id"], probs[r["problem_id"]]["problem"], r["text"]] + [""] * len(FORM))
        p_gold = os.path.join(out, f"gold_{pool}_{args.version}.csv")
        with open(p_gold, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["blind_id", "gold_answer"])
            for r in rows_p:
                w.writerow([r["blind_id"], probs[r["problem_id"]]["answer"]])
        for p in (p_json, p_sheet, p_gold):
            files[os.path.basename(p)] = {"n": len(rows_p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    manifest = {"version": args.version, "seed": args.seed, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "base_source": args.base, "trained_sources": args.trained, "quota_per_pool": quota,
                "trained_share": args.trained_share, "max_per_problem": args.max_per_problem,
                "length_terciles_tokens": [t1, t2], "cells": manifest_cells, "files": files,
                "annotation_policy_version": "v1 (PLAN_N 2.1/6.2: process first, outcome check after; E1-E6 new taxonomy; "
                                             "recovery_status fields; unclear allowed)"}
    with open(os.path.join(out, f"human_pools_manifest_{args.version}.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print("written to", out)


if __name__ == "__main__":
    main()
