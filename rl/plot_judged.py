"""Figure 4 of rl/EXPERIMENT.md section 7: judged reward rules on the chunked on-policy schedule (144 steps).
English labels (no CJK font on devdsk).

    python rl/plot_judged.py   -> rl/figures/fig4_judged_rules.png

Left: held-out accuracy (180 problems x 32) vs step for the matched standard-training control and the three judged
rules; extra checkpoint evaluations (rollouts/louislzh-aime-ev-*) are included where they exist. Middle: share of
solutions that stopped without giving an answer (the failure mode of the step-144 collapse). Right: process quality
(share of correct solutions with error-free reasoning, Kimi-K2.6, 8 correct per problem) at 48 / 96 / 144.
Run name -> result files is listed in RUNS below (the seed-0 runs changed job names after preemptions).
"""
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_evals import load  # noqa: E402

R = os.path.join(HERE, "results")
BASE = f"{R}/louislzh-aime-ro-q9b-ev32-16k"

# label, colour, {step: result-file stem}, {step: process-quality label name}
RUNS = [
    ("standard (control)", "C0",
     {k: f"louislzh-aime-op-j-answer-s0__eval32__step{k}" for k in (48, 96, 144)},
     {k: f"j-answer-s0-step{k}" for k in (48, 96, 144)}),
    ("reward clean only", "C2",
     {48: "louislzh-aime-op-j-clean-r5__eval32__step48", 96: "louislzh-aime-op-j-clean-mt__eval32__step96",
      108: "louislzh-aime-ev-clean-s108", 120: "louislzh-aime-ev-clean-s120", 132: "louislzh-aime-ev-clean-s132",
      144: "louislzh-aime-op-j-clean-mt__eval32__step144"},
     {48: "j-clean-r5-step48", 96: "j-clean-mt-step96", 144: "j-clean-mt-step144"}),
    ("reward flawed only", "C3",
     {48: "louislzh-aime-op-j-flawed-r4__eval32__step48", 96: "louislzh-aime-op-j-flawed-mt__eval32__step96",
      132: "louislzh-aime-ev-flawed-s132", 144: "louislzh-aime-ev-flawed-s144"},
     {48: "j-flawed-r4-step48", 96: "j-flawed-mt-step96", 144: "j-flawed-mt-step144"}),
    ("reward clean, penalise flawed", "C1",
     {48: "louislzh-aime-op-j-cpen-r5__eval32__step48", 96: "louislzh-aime-op-j-cpen-mt__eval32__step96",
      144: "louislzh-aime-op-j-cpen-nb__eval32__step144"},
     {48: "j-cpen-r5-step48", 96: "j-cpen-mt-step96", 144: "j-cpen-mt-step144"}),
]


def stats(stem):
    rows = load(f"{R}/{stem}__eval.csv+{R}/{stem}__eval18.csv")
    n = sum(int(r["n"]) for r in rows.values())
    acc = sum(int(r["n_correct"]) for r in rows.values()) / n
    # "None" in preds = no answer extracted; truncated solutions are counted separately, the rest stopped without an answer
    noans = sum(max(0, r["preds"].split().count("None") - int(r["n_truncated"])) for r in rows.values()) / n \
        if "preds" in next(iter(rows.values())) else None
    return acc, noans


def process_quality(name):
    p = os.path.join(HERE, "data", "labels", "eval", f"{name}__kimi-k2.6.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    ok = [r["process_ok"] for r in rows if not r.get("judge_error")]
    return sum(ok) / len(ok) if ok else None


def main():
    base_acc, base_noans = stats(os.path.basename(BASE))
    base_pq = process_quality("base16k")
    have_noans = base_noans is not None
    fig, axes = plt.subplots(1, 3 if have_noans else 2, figsize=(15 if have_noans else 10.5, 4.6))
    ax_acc, ax_pq = axes[0], axes[-1]
    width = 0.2
    for i, (label, col, evals, pqs) in enumerate(RUNS):
        pts = sorted((k, stats(stem)) for k, stem in evals.items()
                     if os.path.exists(f"{R}/{stem}__eval.csv") and os.path.exists(f"{R}/{stem}__eval18.csv"))
        if pts:
            ax_acc.plot([0] + [k for k, _ in pts], [base_acc] + [a for _, (a, _) in pts], "-o", color=col, ms=4, label=label)
            if have_noans:
                axes[1].plot([0] + [k for k, _ in pts], [base_noans] + [v for _, (_, v) in pts], "-o", color=col, ms=4, label=label)
        xs, ys = [], []
        for k, name in sorted(pqs.items()):
            v = process_quality(name)
            if v is not None:
                xs.append(k); ys.append(v)
        if xs:
            pos = [x + (i - 1.5) * width * 12 for x in xs]
            ax_pq.bar(pos, ys, width=width * 12, color=col, alpha=0.85, label=label)
            for x, y in zip(pos, ys):
                ax_pq.text(x, y + 0.003, f"{y:.3f}", ha="center", fontsize=6.5)
    ax_acc.axhline(base_acc, color="k", lw=0.8, ls=":", label=f"initial model ({base_acc:.3f})")
    ax_acc.set_xlabel("training step"); ax_acc.set_ylabel("held-out accuracy (180 problems x 32)")
    ax_acc.set_ylim(0.55, 0.8); ax_acc.set_xticks([0, 48, 96, 144]); ax_acc.legend(fontsize=8, loc="lower left")
    ax_acc.set_title("accuracy")
    if have_noans:
        axes[1].axhline(base_noans, color="k", lw=0.8, ls=":")
        axes[1].set_xlabel("training step"); axes[1].set_ylabel("share of solutions that stop without an answer")
        axes[1].set_xticks([0, 48, 96, 144]); axes[1].set_title("no-answer rate (collapse indicator)")
    if base_pq is not None:
        ax_pq.axhline(base_pq, color="k", lw=0.8, ls=":", label=f"initial model ({base_pq:.3f})")
    ax_pq.set_xticks([48, 96, 144]); ax_pq.set_xlabel("training step")
    ax_pq.set_ylabel("share of correct solutions with error-free reasoning")
    ax_pq.set_ylim(0.55, 0.75); ax_pq.legend(fontsize=8, loc="lower right")
    ax_pq.set_title("process quality (Kimi-K2.6 judge, 8 correct/problem)")
    fig.suptitle("Judged reward rules, chunked on-policy GRPO (96 problems x 16 per chunk, 12 steps/chunk), Qwen3.5-9B, seed 0",
                 fontsize=10)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig4_judged_rules.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
