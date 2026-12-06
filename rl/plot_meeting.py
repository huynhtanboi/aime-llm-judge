"""The two figures of rl/EXPERIMENT.md (10/28 meeting). English labels: devdsk matplotlib has no CJK font.

    python rl/plot_meeting.py
      -> rl/figures/fig1_process_quality.png   does the reward rule change process quality?  (bars = rules, dots = seeds)
      -> rl/figures/fig2_rlvr_rounds.png       standard RLVR over 5 rounds: accuracy up, truncation down, finished-rollout
                                               accuracy flat, process quality down

Data: rl/data/labels/eval/<model>__kimi-k2.6.jsonl (judge verdicts) and rl/results/<job>__eval32__ckpt_epoch1__eval*.csv.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_evals import load, stats  # noqa: E402

# rule -> (short label, colour).  "clean" = correct answer with error-free reasoning, "flawed" = correct answer with a
# reasoning error.  Blues reward clean, reds reward flawed, grey rewards both (standard RLVR).
RULES = [("pc", "standard RLVR\n(reward both)", "#7f7f7f"), ("pa", "reward\nclean only", "#1f5fa8"),
         ("pan", "reward clean\n+ penalize flawed", "#6baed6"), ("pb", "reward\nflawed only", "#b2182b"),
         ("pbn", "reward flawed\n+ penalize clean", "#f4a582")]
R = os.path.join(HERE, "results")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11})


def job(rule, tag, seed):
    return "pan-k-s0b" if (rule, tag, seed) == ("pan", "k", 0) else f"{rule}-{tag}-s{seed}"


def c0(name):
    rows = [json.loads(l) for p in glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{name}__kimi-k2.6.jsonl"))
            for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get("judge_error")]
    return sum(r["process_ok"] for r in rows), len(rows)


def c0_pooled(names):
    g = n = 0
    for x in names:
        a, b = c0(x); g += a; n += b
    return g / n if n else float("nan")


def ev(name):
    if name == "base":
        return stats(load(f"{R}/louislzh-aime-ro-q9b-ev32__eval.csv+{R}/louislzh-aime-ro-q9b-ev32__eval18.csv"))
    p = f"{R}/louislzh-aime-tr-{name}__eval32__ckpt_epoch1"
    return stats(load(f"{p}__eval.csv+{p}__eval18.csv"))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


# ------------------------------------------------------------------ figure 1: process quality by reward rule
def fig1():
    base = c0_pooled(["base"])
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    for ax, tag, title in ((axes[0], "k", "(a) Round 1\n(truncated rollouts count as wrong)"),
                           (axes[1], "x48k", "(b) Round 1, truncated rollouts excluded\n(48 rollouts per problem)")):
        for i, (rule, label, color) in enumerate(RULES):
            names = [job(rule, tag, s) for s in (0, 1, 2)]
            vals = [a / n for a, n in (c0(x) for x in names) if n]
            m = c0_pooled(names)
            ax.bar(i, m - 0.60, bottom=0.60, color=color, width=0.64, zorder=2)
            ax.scatter([i - 0.14, i, i + 0.14][: len(vals)], vals, s=26, color="white", edgecolor="black", linewidth=1.2, zorder=4)
        h = ax.axhline(base, color="black", ls=(0, (4, 3)), lw=1.2, zorder=3, label=f"initial model ({base:.3f})")
        ax.legend(handles=[h], frameon=False, loc="upper left")
        ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in RULES], fontsize=10.5)
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(0.64, 0.78); ax.set_title(title)
        style(ax)
    axes[0].set_ylabel("share of correct answers whose reasoning has no error")

    ax = axes[2]
    for rule, label, color in [RULES[0], RULES[1], RULES[3]]:          # the three rules that ran 3 rounds
        pts = [c0_pooled([job(rule, "k", s) for s in (0, 1, 2)])]
        for k in (2, 3):
            a, n = c0(f"{rule}-k-r{k}")
            pts.append(a / n)
        ax.plot([1, 2, 3], pts, marker="o", ms=8, lw=2.4, color=color, label=label.replace("\n", " "))
    ax.axhline(base, color="black", ls=(0, (4, 3)), lw=1.2, zorder=1, label=f"initial model ({base:.3f})")
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["round 1\n(3 seeds)", "round 2\n(1 seed)", "round 3\n(1 seed)"], fontsize=10)
    ax.set_xlim(0.7, 3.3); ax.set_ylim(0.64, 0.78); ax.set_title("(c) Multi-round\n(re-sample, judge, train, repeat)")
    ax.legend(frameon=False, loc="upper left"); style(ax)
    fig.suptitle("Does the reward rule change process quality?   bar = 3 seeds pooled, dot = one seed   "
                 "(Qwen3.5-9B, 180 held-out AIME problems, judge: Kimi-K2.6)", fontsize=12.5, y=1.01)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig1_process_quality.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); print(out)


# ------------------------------------------------------------------ figure 2: standard RLVR over 5 rounds
def fig2():
    names = ["base", "c-q9b-v1", "cfull-r2", "cfull-r3", "cfull-r4", "cfull-r5"]
    pq_names = ["base", "c-s0-ep1", "cfull-r2", "cfull-r3", "cfull-r4", "cfull-r5"]
    e = [ev(n) for n in names]
    pq = [a / n for a, n in (c0(x) for x in pq_names)]
    x = range(6)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(x, [r["acc_finished"] for r in e], marker="s", ms=8, lw=2.4, color="#7b4fb3", label="accuracy among finished rollouts")
    ax.plot(x, [r["acc"] for r in e], marker="o", ms=8, lw=2.4, color="#2e8b57", label="accuracy (all rollouts)")
    ax.plot(x, [r["trunc"] for r in e], marker="^", ms=8, lw=2.4, color="#8c5a3c", label="truncation rate (hit the 8192-token limit)")
    for i in (0, 5):
        ax.annotate(f"{e[i]['acc']:.3f}", (i, e[i]["acc"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10, color="#2e8b57")
        ax.annotate(f"{e[i]['trunc']:.3f}", (i, e[i]["trunc"]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=10, color="#8c5a3c")
        ax.annotate(f"{e[i]['acc_finished']:.3f}", (i, e[i]["acc_finished"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10, color="#7b4fb3")
    ax.set_ylim(0.2, 1.0); ax.set_title("(a) Answer metrics: the gain is fewer truncations")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.72)); style(ax)
    ax = axes[1]
    ax.plot(x, pq, marker="o", ms=8, lw=2.4, color="#444444")
    for i in (0, 1, 5):
        ax.annotate(f"{pq[i]:.3f}", (i, pq[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10)
    ax.axhline(pq[0], color="black", ls=(0, (4, 3)), lw=1.2, label="initial model")
    ax.set_ylim(0.64, 0.76); ax.set_title("(b) Process quality: does not improve, drifts down")
    ax.set_ylabel("share of correct answers whose reasoning has no error"); style(ax)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(["initial\nmodel", "round 1", "round 2", "round 3", "round 4", "round 5"])
    fig.suptitle("Standard RLVR (reward = answer correct), 5 rounds of re-sample and train, 1 seed   "
                 "(Qwen3.5-9B, 180 held-out AIME problems x 32 rollouts)", fontsize=12.5, y=1.01)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig2_rlvr_rounds.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    fig1(); fig2()
