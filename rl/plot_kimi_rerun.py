"""Figure for the 10/28 meeting: process quality (share of correct eval rollouts whose reasoning has no error, Kimi-K2.6
judge) under the five reward rules.  (a) round 1, truncated = wrong;  (b) truncated excluded, 48 rollouts/problem;
(c) multi-round.  Labels in English (devdsk matplotlib has no CJK font).

    python rl/plot_kimi_rerun.py      -> rl/figures/kimi_rerun_process_quality.png
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = [("pc", "answer only\n(standard)"), ("pa", "clean only"), ("pan", "clean +\nflawed \u2212"),
         ("pb", "flawed only"), ("pbn", "flawed +\nclean \u2212")]
COLORS = {"pc": "#555555", "pa": "#1f77b4", "pan": "#17becf", "pb": "#d62728", "pbn": "#ff7f0e"}


def c0(name):
    rows = []
    for p in glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{name}__kimi-k2.6.jsonl")):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get("judge_error")]
    return (sum(r["process_ok"] for r in rows), len(rows))


def pooled(names):
    g = n = 0
    for x in names:
        a, b = c0(x); g += a; n += b
    return g / n


def seeds(rule, tag):
    out = []
    for s in (0, 1, 2):
        name = f"{rule}-{tag}-s{s}"
        if rule == "pan" and tag == "k" and s == 0:
            name = "pan-k-s0b"
        g, n = c0(name)
        if n:
            out.append(g / n)
    return out


base = pooled(["base"])
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for ax, tag, title in ((axes[0], "k", "(a) round 1: truncated = wrong, 16 rollouts/problem"),
                       (axes[1], "x48k", "(b) truncated excluded, 48 rollouts/problem")):
    for i, (rule, label) in enumerate(RULES):
        vals = seeds(rule, tag)
        m = pooled([f"{rule}-{tag}-s{s}" if not (rule == "pan" and tag == "k" and s == 0) else "pan-k-s0b" for s in (0, 1, 2)])
        ax.bar(i, m, color=COLORS[rule], alpha=0.75, width=0.6)
        ax.scatter([i] * len(vals), vals, color="black", s=14, zorder=3)
        ax.text(i, m + 0.012, f"{m:.3f}", ha="center", fontsize=8)
    ax.axhline(base, color="gray", ls="--", lw=1)
    ax.text(4.45, base + 0.003, f"base {base:.3f}", ha="right", fontsize=8, color="gray")
    ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in RULES], fontsize=8)
    ax.set_ylim(0.64, 0.78); ax.set_title(title, fontsize=10)
    ax.set_ylabel("share of correct answers with error-free reasoning")
    ax.spines[["top", "right"]].set_visible(False)

ax = axes[2]
for rule, label in RULES:
    pts = [pooled([f"{rule}-k-s{s}" if not (rule == "pan" and s == 0) else "pan-k-s0b" for s in (0, 1, 2)])]
    for k in (2, 3):
        g, n = c0(f"{rule}-k-r{k}")
        if n:
            pts.append(g / n)
    ax.plot(range(1, len(pts) + 1), pts, marker="o", color=COLORS[rule], label=label.replace("\n", " "))
ax.axhline(base, color="gray", ls="--", lw=1); ax.text(3.0, base + 0.003, f"base {base:.3f}", ha="right", fontsize=8, color="gray")
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["round 1\n(3 seeds)", "round 2\n(1 seed)", "round 3\n(1 seed)"], fontsize=8)
ax.set_ylim(0.64, 0.78); ax.set_title("(c) multi-round re-sampling", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Process quality of trained models under five reward rules (Qwen3.5-9B, AIME, judge: Kimi-K2.6)", fontsize=11)
fig.tight_layout()
out = os.path.join(HERE, "figures", "kimi_rerun_process_quality.png")
fig.savefig(out, dpi=150)
print(out)
