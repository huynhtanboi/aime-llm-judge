"""Agreement of an on-cluster judge with the GPT-5.6-luna reference labels (validation task file).

    python rl/judge_agreement.py <verdicts.jsonl or s3 judge_out job name> [...]

Reports, per file: judged / failed, agreement on "process has an error" (accuracy, Cohen's kappa, confusion matrix,
agreement on each reference class), error-type set agreement on items both call erroneous, token usage.
"""
import json
import os
import subprocess
import sys

EG = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_out"


def load(arg):
    if os.path.exists(arg):
        rows = [json.loads(l) for l in open(arg) if l.strip()]
    else:
        data = subprocess.run(["aws", "s3", "cp", f"{EG}/{arg}/verdicts.jsonl", "-"], capture_output=True, check=True).stdout
        rows = [json.loads(l) for l in data.decode().splitlines() if l.strip()]
    return rows


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    for arg in sys.argv[1:]:
        rows = load(arg)
        ok = [r for r in rows if not r.get("judge_error") and "ref_process_ok" in r]
        failed = [r for r in rows if r.get("judge_error")]
        # "error" = process_ok False
        tp = sum(1 for r in ok if not r["ref_process_ok"] and not r["process_ok"])   # both: has error
        tn = sum(1 for r in ok if r["ref_process_ok"] and r["process_ok"])           # both: clean
        fp = sum(1 for r in ok if r["ref_process_ok"] and not r["process_ok"])       # ref clean, judge says error
        fn = sum(1 for r in ok if not r["ref_process_ok"] and r["process_ok"])       # ref error, judge says clean
        n = len(ok)
        print(f"=== {arg}: {len(rows)} rows, {len(failed)} failed" + (f" (e.g. {failed[0]['judge_error'][:80]})" if failed else ""))
        if not ok:
            continue
        print(f"  agreement on has-error: {(tp + tn) / n:.3f}   kappa {kappa(tp, fp, fn, tn):.3f}   (n={n})")
        print(f"  ref SC (error) -> judge says error: {tp / max(1, tp + fn):.3f}   ref GC (clean) -> judge says clean: {tn / max(1, tn + fp):.3f}")
        print(f"  judge's own C0 rate {sum(r['process_ok'] for r in ok) / n:.3f} vs reference C0 rate {sum(r['ref_process_ok'] for r in ok) / n:.3f}")
        both = [r for r in ok if not r["ref_process_ok"] and not r["process_ok"]]
        if both:
            same = sum(1 for r in both if {e["type"] for e in r["errors"]} == {e["type"] for e in r.get("ref_errors", [])}) if "ref_errors" in both[0] else None
            overlap = sum(1 for r in both if {e["type"] for e in r["errors"]} & {e["type"] for e in r.get("ref_errors", [])}) if "ref_errors" in both[0] else None
            if same is not None:
                print(f"  among {len(both)} both-error items: identical error-type set {same / len(both):.3f}, at least one shared type {overlap / len(both):.3f}")
        pt = [r.get("prompt_tokens") or 0 for r in ok]; ct = [r.get("completion_tokens") or 0 for r in ok]
        tr = sum(1 for r in ok if r.get("finish_reason") == "length")
        print(f"  tokens: prompt mean {sum(pt) / n:.0f}, completion mean {sum(ct) / n:.0f}; truncated outputs {tr}")


if __name__ == "__main__":
    main()
