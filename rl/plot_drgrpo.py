"""Figure 5 of rl/EXPERIMENT.md section 8: Dr. GRPO series (no std normalisation), answer-only vs clean/penalise-flawed vs
partial credit, 2-3 seeds, 144 steps. English labels (no CJK font on devdsk).

    python rl/plot_drgrpo.py   -> rl/figures/fig5_drgrpo.png

Same layout as rl/plot_judged.py: accuracy (thin = seeds, thick = mean), process quality, clean-correct rate (bars = mean,
dots = seeds). Result stems: louislzh-aime-op-d-<rule>-s<seed>__eval32__step<k>; labels d-<rule>-s<seed>-step<k>.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clean_accuracy import per_problem  # noqa: E402
from compare_evals import load  # noqa: E402

R = os.path.join(HERE, "results")
BASE_STEM = "louislzh-aime-ro-q9b-ev32-16k"
STEPS = (48, 96, 144)
RUNS = [("answer only (control)", "C0", "answer"),
        ("reward clean, penalise flawed", "C1", "cpen"),
        ("partial credit, alpha 0.2", "C4", "partial"),
        ("partial credit, alpha 0.5", "C6", "partial5"),
        ("partial 48 steps, then clean/penalise", "C2", "switch")]
SEEDS = (0, 1, 2)


def acc(stem):
    rows = load(f"{R}/{stem}__eval.csv+{R}/{stem}__eval18.csv")
    n = sum(int(r["n"]) for r in rows.values())
    return sum(int(r["n_correct"]) for r in rows.values()) / n


def pq(label):
    p = os.path.join(HERE, "data", "labels", "eval", f"{label}__kimi-k2.6.jsonl")
    if not os.path.exists(p):
        return None
    ok = [json.loads(l)["process_ok"] for l in open(p) if not json.loads(l).get("judge_error")]
    return sum(ok) / len(ok) if ok else None


def clean_rate(label, stem):
    d = per_problem(label, stem)
    return sum(v[1] for v in d.values()) / len(d)


def main():
    base_acc = acc(BASE_STEM); base_pq = pq("base16k"); base_clean = clean_rate("base16k", BASE_STEM)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    w = 7
    for i, (label, col, rule) in enumerate(RUNS):
        A, P, C = {}, {}, {}
        for sd in SEEDS:
            for k in STEPS:
                stem = f"louislzh-aime-op-d-{rule}-s{sd}__eval32__step{k}"; name = f"d-{rule}-s{sd}-step{k}"
                if not os.path.exists(f"{R}/{stem}__eval18.csv"):
                    continue
                A.setdefault(sd, {})[k] = acc(stem)
                v = pq(name)
                if v is not None:
                    P.setdefault(sd, {})[k] = v; C.setdefault(sd, {})[k] = clean_rate(name, stem)
        for sd, d in A.items():
            ks = sorted(d); axes[0].plot([0] + ks, [base_acc] + [d[k] for k in ks], "-", color=col, alpha=0.35, lw=1)
        ks = [k for k in STEPS if all(k in d for d in A.values())]
        axes[0].plot([0] + ks, [base_acc] + [sum(d[k] for d in A.values()) / len(A) for k in ks], "-o", color=col, ms=5, lw=2.2,
                     label=f"{label} (mean of {len(A)} seeds)")
        for ax, data in ((axes[1], P), (axes[2], C)):
            labelled = False
            for k in STEPS:
                vals = [d[k] for d in data.values() if k in d]
                if not vals:
                    continue
                x = k + (i - 2) * w; m = sum(vals) / len(vals)
                ax.bar(x, m, width=w, color=col, alpha=0.85, label=None if labelled else label); labelled = True
                ax.plot([x] * len(vals), vals, "o", color="k", ms=3, alpha=0.7)
                ax.text(x, m + 0.004, f"{m:.3f}", ha="center", fontsize=6.5)
    axes[0].axhline(base_acc, color="k", lw=0.8, ls=":", label=f"initial model ({base_acc:.3f})")
    axes[0].set_ylim(0.6, 0.78); axes[0].set_xticks([0, *STEPS]); axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].set_title("accuracy"); axes[0].set_ylabel("held-out accuracy (180 problems x 32)")
    axes[1].axhline(base_pq, color="k", lw=0.8, ls=":"); axes[1].set_ylim(0.55, 0.78)
    axes[1].set_title("process quality (clean share among correct; Kimi-K2.6)"); axes[1].legend(fontsize=7.5, loc="upper left")
    axes[2].axhline(base_clean, color="k", lw=0.8, ls=":"); axes[2].set_ylim(0.38, 0.60)
    axes[2].set_title("clean-correct rate (correct and error-free, all solutions)")
    for ax in axes:
        ax.set_xlabel("training step")
    for ax in axes[1:]:
        ax.set_xticks(STEPS)
    fig.suptitle("Dr. GRPO (advantage = r - mean, no std; lr 2e-6 unchanged), chunked schedule, all groups judged, Qwen3.5-9B; "
                 "dotted = initial model; dots = seeds, bars/thick lines = seed mean", fontsize=9.5)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig5_drgrpo.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
