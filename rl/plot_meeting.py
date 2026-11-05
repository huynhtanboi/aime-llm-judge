"""The two figures of rl/EXPERIMENT.md (10/28 meeting). English labels: devdsk matplotlib has no CJK font.

    python rl/plot_meeting.py
      -> rl/figures/fig1_process_quality.png     process quality (error-free reasoning among correct answers) per reward rule
      -> rl/figures/fig2_accuracy_truncation.png  accuracy gains decompose into truncation; finished-rollout accuracy is flat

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

RULES = [("pc", "answer only\n(standard)", "#6e6e6e"), ("pa", "clean\nonly", "#1f77b4"),
         ("pan", "clean +\nflawed \u2212", "#2ca9c9"), ("pb", "flawed\nonly", "#d62728"),
         ("pbn", "flawed +\nclean \u2212", "#ff8c1a")]
LEGEND = {"pc": "answer only (standard RLVR)", "pa": "reward clean only", "pan": "reward clean, penalize flawed",
          "pb": "reward flawed only", "pbn": "reward flawed, penalize clean"}
KEY = ("clean = correct answer, error-free reasoning;  flawed = correct answer, reasoning error;  "
       "+ = reward 1,  \u2212 = reward 0 (treated like a wrong answer)")
R = os.path.join(HERE, "results")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9.5})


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


def seed_dots(ax, x, vals, color):
    off = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0]
    ax.scatter([x + o for o in off], vals, s=22, color="white", edgecolor=color, linewidth=1.3, zorder=4)


# ------------------------------------------------------------------ figure 1: process quality
def fig1():
    base = c0_pooled(["base"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, tag, title in ((axes[0], "k", "(a) Round 1: truncated = wrong\n16 rollouts per problem"),
                           (axes[1], "x48k", "(b) Truncated rollouts excluded\n48 rollouts per problem")):
        for i, (rule, label, color) in enumerate(RULES):
            names = [job(rule, tag, s) for s in (0, 1, 2)]
            vals = [a / n for a, n in (c0(x) for x in names) if n]
            m = c0_pooled(names)
            ax.bar(i, m - 0.60, bottom=0.60, color=color, width=0.62, zorder=2)
            seed_dots(ax, i, vals, "black")
            ax.text(i, max(vals + [m]) + 0.006, f"{m:.3f}", ha="center", fontsize=10, fontweight="bold")
        h = ax.axhline(base, color="black", ls=(0, (4, 3)), lw=1.1, zorder=1, label=f"initial model ({base:.3f})")
        ax.legend(handles=[h], frameon=False, loc="upper left")
        ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in RULES], fontsize=9.5)
        ax.set_ylim(0.64, 0.78); ax.set_title(title)
        style(ax)
    axes[0].set_ylabel("error-free reasoning among correct answers")

    ax = axes[2]
    for rule, label, color in RULES:
        pts = [c0_pooled([job(rule, "k", s) for s in (0, 1, 2)])]
        for k in (2, 3):
            a, n = c0(f"{rule}-k-r{k}")
            if n:
                pts.append(a / n)
        ax.plot(range(1, len(pts) + 1), pts, marker="o", ms=7, lw=2, color=color, label=LEGEND[rule])
    ax.axhline(base, color="black", ls=(0, (4, 3)), lw=1.1, zorder=1, label=f"initial model ({base:.3f})")
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["round 1\n(3 seeds pooled)", "round 2\n(1 seed)", "round 3\n(1 seed)"], fontsize=9.5)
    ax.set_xlim(0.8, 3.2); ax.set_ylim(0.64, 0.78); ax.set_title("(c) Multi-round: re-sample, judge, train, repeat\n")
    ax.legend(frameon=False, loc="upper right", ncol=1); style(ax)
    fig.suptitle("Process quality of the trained models under five reward rules  (Qwen3.5-9B, AIME, judge: Kimi-K2.6; "
                 "dots = seeds, bar = seeds pooled)", fontsize=12, y=1.0)
    fig.text(0.5, -0.03, KEY, ha="center", fontsize=9.5, color="#333333")
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig1_process_quality.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); print(out)


# ------------------------------------------------------------------ figure 2: accuracy = truncation
def fig2():
    b = ev("base")
    Q = [("acc", "accuracy (all rollouts)", "#2e8b57"), ("acc_finished", "accuracy among finished rollouts", "#7b4fb3"),
         ("trunc", "truncation rate", "#8c5a3c")]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, tag, title in ((axes[0], "k", "(a) Round 1: truncated = wrong"), (axes[1], "x48k", "(b) Truncated rollouts excluded")):
        w = 0.26
        for i, (rule, label, _) in enumerate(RULES):
            runs = [ev(job(rule, tag, s)) for s in (0, 1, 2)]
            for q, (key, qlabel, qc) in enumerate(Q):
                vals = [r[key] - b[key] for r in runs]
                x = i + (q - 1) * w
                ax.bar(x, np.mean(vals), width=w * 0.92, color=qc, alpha=0.85, label=qlabel if i == 0 else None, zorder=2)
                ax.scatter([x] * 3, vals, s=12, color="black", zorder=4)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in RULES], fontsize=9.5)
        ax.set_ylim(-0.06, 0.05); ax.set_title(title); style(ax)
    axes[0].set_ylabel("change from the initial model")
    axes[1].legend(frameon=False, loc="lower left", title="dots = seeds, bar = mean", title_fontsize=9)

    ax = axes[2]
    rounds = {"pc": ["pc-k-r2", "pc-k-r3"], "pa": ["pa-k-r2", "pa-k-r3", "pa-k-r4"], "pb": ["pb-k-r2", "pb-k-r3", "pb-k-r4"]}
    for rule, label, color in [RULES[1], RULES[3], RULES[0]]:    # pa, pb, then pc on top
        r1 = [ev(job(rule, "k", s)) for s in (0, 1, 2)]
        series = {k: [b[k], np.mean([r[k] for r in r1])] + [ev(x)[k] for x in rounds[rule]] for k, _, _ in Q}
        xs = range(len(series["acc"]))
        for key, qlabel, _ in Q:
            ls = {"acc": "-", "acc_finished": "--", "trunc": ":"}[key]
            ax.plot(xs, series[key], ls=ls, marker="o", ms=5, lw=2.0 if rule == "pc" else 1.8, color=color,
                    label=LEGEND[rule] if key == "acc" else None, zorder=3 if rule == "pc" else 2)
    for key, qlabel, _ in Q:
        y = {"acc": 0.625, "acc_finished": 0.935, "trunc": 0.30}[key]
        ax.text(0.0, y, qlabel + {"acc": "  (solid)", "acc_finished": "  (dashed)", "trunc": "  (dotted)"}[key],
                fontsize=9.5, color="#333333", va="center")
    ax.set_xticks(range(5)); ax.set_xticklabels(["initial", "round 1\n(3 seeds)", "round 2", "round 3", "round 4"], fontsize=9.5)
    ax.set_ylim(0.28, 0.96); ax.set_title("(c) Multi-round (line colour = reward rule)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.70)); style(ax)
    fig.suptitle("Answer accuracy rises the same under every rule, entirely through fewer truncations; accuracy among "
                 "finished rollouts does not move  (180 held-out AIME problems x 32 rollouts)", fontsize=12, y=1.0)
    fig.text(0.5, -0.03, KEY + f"\ninitial model: accuracy {b['acc']:.3f}, accuracy among finished rollouts "
             f"{b['acc_finished']:.3f}, truncation rate {b['trunc']:.3f}", ha="center", fontsize=9.5, color="#333333")
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig2_accuracy_truncation.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    fig1(); fig2()
