"""Figure 4 of rl/EXPERIMENT.md section 7: judged reward rules on the chunked on-policy schedule (144 steps), three seeds.
English labels (no CJK font on devdsk).

    python rl/plot_judged.py   -> rl/figures/fig4_judged_rules.png

Left: held-out accuracy (180 problems x 32) vs step; thin lines = seeds, thick = seed mean. Middle: process quality
(share of correct solutions with error-free reasoning, Kimi-K2.6, 8 correct per problem). Right: clean-correct rate
(correct and error-free, over all solutions, estimated per problem as accuracy x judged clean share). Bars = seed mean,
dots = seeds. Run name -> result files is listed in RUNS below (seed-0 jobs changed names after preemptions).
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


def s0(rule, k):
    j = {"answer": {48: "answer-s0", 96: "answer-s0", 144: "answer-s0"},
         "clean": {48: "clean-r5", 96: "clean-mt", 144: "clean-mt"},
         "flawed": {48: "flawed-r4", 96: "flawed-mt"},
         "cpen": {48: "cpen-r5", 96: "cpen-mt", 144: "cpen-nb"}}[rule].get(k)
    if j is None:                      # flawed step 144 was evaluated as a separate rollout job
        return "louislzh-aime-ev-flawed-s144"
    return f"louislzh-aime-op-j-{j}__eval32__step{k}"


# label, colour, per seed: (label-name prefix, {step: result stem})
RUNS = [
    ("standard (control)", "C0", "answer"),
    ("reward clean only", "C2", "clean"),
    ("reward flawed only", "C3", "flawed"),
    ("reward clean, penalise flawed", "C1", "cpen"),
]
SEEDS = {
    0: lambda rule, k: (f"j-{ {'answer': 'answer-s0', 'clean': 'clean-r5' if k == 48 else 'clean-mt', 'flawed': 'flawed-r4' if k == 48 else 'flawed-mt', 'cpen': 'cpen-r5' if k == 48 else 'cpen-mt'}[rule]}-step{k}", s0(rule, k)),
    1: lambda rule, k: (f"j-{rule}-s1c-step{k}", f"louislzh-aime-op-j-{rule}-s1c__eval32__step{k}"),
    2: lambda rule, k: (f"j-{rule}-s2c-step{k}", f"louislzh-aime-op-j-{rule}-s2c__eval32__step{k}"),
}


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


def have(stem):
    return os.path.exists(f"{R}/{stem}__eval.csv") and os.path.exists(f"{R}/{stem}__eval18.csv")


def main():
    base_acc = acc(BASE_STEM); base_pq = pq("base16k"); base_clean = clean_rate("base16k", BASE_STEM)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    w = 9
    for i, (label, col, rule) in enumerate(RUNS):
        per_seed_acc, per_seed_pq, per_seed_clean = {}, {}, {}
        for seed, f in SEEDS.items():
            for k in STEPS:
                name, stem = f(rule, k)
                if have(stem):
                    per_seed_acc.setdefault(seed, {})[k] = acc(stem)
                    v = pq(name)
                    if v is not None:
                        per_seed_pq.setdefault(seed, {})[k] = v
                        per_seed_clean.setdefault(seed, {})[k] = clean_rate(name, stem)
        for seed, d in per_seed_acc.items():
            ks = sorted(d); axes[0].plot([0] + ks, [base_acc] + [d[k] for k in ks], "-", color=col, alpha=0.35, lw=1)
        ks = [k for k in STEPS if all(k in d for d in per_seed_acc.values())]
        axes[0].plot([0] + ks, [base_acc] + [sum(d[k] for d in per_seed_acc.values()) / len(per_seed_acc) for k in ks],
                     "-o", color=col, ms=5, lw=2.2, label=f"{label} (mean of {len(per_seed_acc)} seeds)")
        for ax, data, basev in ((axes[1], per_seed_pq, base_pq), (axes[2], per_seed_clean, base_clean)):
            for k in STEPS:
                vals = [d[k] for d in data.values() if k in d]
                if not vals:
                    continue
                x = k + (i - 1.5) * w
                ax.bar(x, sum(vals) / len(vals), width=w, color=col, alpha=0.85, label=label if k == 48 else None)
                ax.plot([x] * len(vals), vals, "o", color="k", ms=3, alpha=0.7)
                ax.text(x, sum(vals) / len(vals) + 0.004, f"{sum(vals) / len(vals):.3f}", ha="center", fontsize=6)
    axes[0].axhline(base_acc, color="k", lw=0.8, ls=":", label=f"initial model ({base_acc:.3f})")
    axes[0].set_ylim(0.55, 0.8); axes[0].set_xticks([0, *STEPS]); axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].set_title("accuracy"); axes[0].set_ylabel("held-out accuracy (180 problems x 32)")
    axes[1].axhline(base_pq, color="k", lw=0.8, ls=":"); axes[1].set_ylim(0.55, 0.78)
    axes[1].set_title("process quality (clean share among correct; Kimi-K2.6)"); axes[1].legend(fontsize=7.5, loc="upper left")
    axes[2].axhline(base_clean, color="k", lw=0.8, ls=":"); axes[2].set_ylim(0.40, 0.60)
    axes[2].set_title("clean-correct rate (correct and error-free, all solutions)")
    for ax in axes:
        ax.set_xlabel("training step")
    for ax in axes[1:]:
        ax.set_xticks(STEPS)
    fig.suptitle("Judged reward rules, chunked on-policy GRPO (96 problems x 16 per chunk, 12 steps/chunk), Qwen3.5-9B; "
                 "dotted = initial model; dots = seeds, bars/thick lines = seed mean", fontsize=9.5)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig4_judged_rules.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
