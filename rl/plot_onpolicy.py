"""Figure 3 of rl/EXPERIMENT.md section 6: on-policy GRPO at 16k over 400 steps. English labels (no CJK font on devdsk).

    python rl/plot_onpolicy.py   -> rl/figures/fig3_onpolicy_curves.png

Left: held-out accuracy (180 problems x 32) vs training step for standard training (3 seeds), random reward (3 seeds),
finish-only (3 seeds, where they stopped) and the matched chunked control. Right: the same runs' truncation rate.
Process-quality points (share of correct solutions with error-free reasoning, Kimi judge) are drawn where available.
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
BASE = load(f"{R}/louislzh-aime-ro-q9b-ev32-16k__eval.csv+{R}/louislzh-aime-ro-q9b-ev32-16k__eval18.csv")


def acc_trunc(rows):
    n = sum(int(r["n"]) for r in rows.values())
    return sum(int(r["n_correct"]) for r in rows.values()) / n, sum(int(r["n_truncated"]) for r in rows.values()) / n


def curve(job):
    pts = {}
    for p in glob.glob(f"{R}/{job}__eval32__step*__eval.csv"):
        k = int(re.search(r"step(\d+)__", p).group(1))
        rows = load(p + "+" + p.replace("__eval.csv", "__eval18.csv"))
        pts[k] = acc_trunc(rows)
    return sorted(pts.items())


def process_quality(name):
    p = os.path.join(HERE, "data", "labels", "eval", f"{name}__kimi-k2.6.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    ok = [r["process_ok"] for r in rows if not r.get("judge_error")]   # same definition as process_quality.py
    return sum(ok) / len(ok) if ok else None


def main():
    base_acc, base_tr = acc_trunc(BASE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    groups = [("standard (answer correct)", ["louislzh-aime-op-answer-s0b", "louislzh-aime-op-answer-s1b", "louislzh-aime-op-answer-s2b"], "C0"),
              ("random reward", ["louislzh-aime-op-random-s0b", "louislzh-aime-op-random-s1b", "louislzh-aime-op-random-s2b"], "C3"),
              ("finish only (self-stopped)", ["louislzh-aime-op-finish2-s0b", "louislzh-aime-op-finish2-s1b", "louislzh-aime-op-finish2-s2"], "C7")]
    for label, jobs, col in groups:
        for s, job in enumerate(jobs):
            c = curve(job)
            if not c:
                continue
            steps = [0] + [k for k, _ in c]
            axes[0].plot(steps, [base_acc] + [a for _, (a, _) in c], "-o", color=col, alpha=0.8, ms=4,
                         label=label if s == 0 else None)
            axes[1].plot(steps, [base_tr] + [t for _, (_, t) in c], "-o", color=col, alpha=0.8, ms=4,
                         label=label if s == 0 else None)
    c = curve("louislzh-aime-op-j-answer-s0")
    if c:
        steps = [0] + [k for k, _ in c]
        axes[0].plot(steps, [base_acc] + [a for _, (a, _) in c], "--s", color="C0", alpha=0.6, ms=4,
                     label="standard, chunked schedule (control for judged rules)")
        axes[1].plot(steps, [base_tr] + [t for _, (_, t) in c], "--s", color="C0", alpha=0.6, ms=4)
    for ax in axes[:2]:
        ax.axhline(base_acc if ax is axes[0] else base_tr, color="k", lw=0.8, ls=":")
        ax.set_xlabel("training step")
    axes[0].set_ylabel("held-out accuracy (180 problems x 32)")
    axes[0].set_ylim(0, 0.85)
    h, l = axes[0].get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    axes[0].legend(seen.values(), seen.keys(), fontsize=8, loc="lower left")
    axes[1].set_ylabel("truncation rate at 16k tokens")
    axes[1].set_ylim(0, 1)
    axes[0].set_title("accuracy")
    axes[1].set_title("truncation")

    # process quality: initial model, finish, standard at 100 (seeds 0, 2) and later steps when judged
    pq = [("initial", process_quality("base16k"), "k")]
    pq.append(("finish\n(step 147)", process_quality("finish2-s2-step147"), "C7"))
    for s in (0, 1, 2):
        for k in (100, 200, 300, 400):
            v = process_quality(f"answer-s{s}b-step{k}")
            if v is not None:
                pq.append((f"standard\ns{s} step {k}", v, "C0"))
    for k in (48, 96, 144):
        v = process_quality(f"j-answer-s0-step{k}")
        if v is not None:
            pq.append((f"chunked\nstep {k}", v, "C0"))
    pq = [x for x in pq if x[1] is not None]
    axes[2].bar(range(len(pq)), [v for _, v, _ in pq], color=[c for _, _, c in pq], alpha=0.8)
    axes[2].set_xticks(range(len(pq)))
    axes[2].set_xticklabels([n for n, _, _ in pq], fontsize=7)
    axes[2].set_ylim(0.5, 0.9)
    axes[2].set_ylabel("share of correct solutions with error-free reasoning")
    axes[2].set_title("process quality (Kimi-K2.6 judge, 8 correct/problem)")
    for i, (_, v, _) in enumerate(pq):
        axes[2].text(i, v + 0.005, f"{v:.2f}", ha="center", fontsize=7)
    fig.suptitle("On-policy GRPO, Qwen3.5-9B, 16k cap, 812 AIME problems (eval: 180 held-out)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig3_onpolicy_curves.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
