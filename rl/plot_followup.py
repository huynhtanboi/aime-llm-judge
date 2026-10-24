"""Figure for the follow-up experiments (rl/figures/followup.png).

    python rl/plot_followup.py

(a) plain-C multi-round: held-out accuracy, truncation rate and accuracy among finished rollouts per round;
(b) exp 1: on the same 48-rollout buffer, truncated-as-wrong vs truncated-excluded (3 seeds each), as differences to
    the base model with paired 95% CIs.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from accfin import load, pooled, diff, accfin  # noqa: E402
from plot_training import eval_rows, acc_diff_ci, trunc_rate, R, FIG  # noqa: E402

BASE = "louislzh-aime-ro-q9b-ev32"


def main():
    base = load(BASE)
    base_rows = eval_rows(os.path.join(R, BASE))
    rounds = ["louislzh-aime-tr-c-q9b-v1"] + [f"louislzh-aime-tr-cfull-r{k}" for k in range(2, 6)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # (a) multi-round
    ks = list(range(0, 6))
    acc = [accfin(base, sorted(base)) and sum(int(r["n_correct"]) for r in base_rows.values()) / sum(int(r["n"]) for r in base_rows.values())]
    tr = [trunc_rate(base_rows)]
    af = [accfin(base, sorted(base))]
    for j in rounds:
        rows = eval_rows(os.path.join(R, f"{j}__eval32__ckpt_epoch1"))
        acc.append(sum(int(r["n_correct"]) for r in rows.values()) / sum(int(r["n"]) for r in rows.values()))
        tr.append(trunc_rate(rows))
        af.append(accfin(load(f"{j}__eval32__ckpt_epoch1"), sorted(load(f"{j}__eval32__ckpt_epoch1"))))
    ax = axes[0]
    ax.plot(ks, acc, "o-", color="#2ca02c", label="accuracy (all rollouts)")
    ax.plot(ks, af, "s-", color="#9467bd", label="accuracy among finished rollouts")
    ax.plot(ks, tr, "^-", color="#8c564b", label="truncation rate")
    ax.set_xlabel("round (0 = initial model; each round: resample 812 x 16, train 1 epoch)")
    ax.set_title("(a) plain outcome reward, multi-round (C, 1 seed)", fontsize=10)
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")

    # (b) exp 1: differences vs base
    arms = {"truncated = wrong (c48)": ("louislzh-aime-tr-c48-s", "#2ca02c"),
            "truncated excluded (cx48)": ("louislzh-aime-tr-cx48-s", "#d62728")}
    for ax, key, title in ((axes[1], "acc", "(b) accuracy minus initial model, paired 95% CI"),
                           (axes[2], "af", "(c) acc. among finished rollouts minus initial model, paired 95% CI")):
        ax.axhline(0, color="black", lw=1)
        for i, (lab, (pre, col)) in enumerate(arms.items()):
            for s in range(3):
                x = i + (s - 1) * 0.15
                if key == "acc":
                    m, lo, hi = acc_diff_ci(eval_rows(os.path.join(R, f"{pre}{s}__eval32__ckpt_epoch1")), base_rows)
                else:
                    m, lo, hi = diff(load(f"{pre}{s}__eval32__ckpt_epoch1"), base)
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=5, capsize=3)
            if key == "acc":
                pm, plo, phi = acc_diff_ci(_pool_rows([f"{pre}{s}__eval32__ckpt_epoch1" for s in range(3)]), base_rows)
            else:
                pm, plo, phi = diff(pooled([f"{pre}{s}__eval32__ckpt_epoch1" for s in range(3)]), base)
            ax.errorbar(i + 0.4, pm, yerr=[[pm - plo], [phi - pm]], fmt="D", color=col, ms=7, capsize=4)
            ax.text(i + 0.4, phi + 0.002, "pooled", ha="center", fontsize=7, color=col)
        ax.set_xticks([0.1, 1.1])
        ax.set_xticklabels(list(arms), fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Follow-ups: (a) more rounds raise accuracy only through fewer truncations; "
                 "(b)(c) removing truncated rollouts from the reward trains correctness instead", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "followup.png"), dpi=130)
    print("wrote", os.path.join(FIG, "followup.png"))


def _pool_rows(prefixes):
    pool = {}
    for p in prefixes:
        for i, r in eval_rows(os.path.join(R, p)).items():
            q = pool.setdefault(i, {"id": i, "n": 0, "n_correct": 0, "n_truncated": 0})
            for k in ("n", "n_correct", "n_truncated"):
                q[k] += int(r[k])
    return {i: {k: str(v) for k, v in q.items()} for i, q in pool.items()}


if __name__ == "__main__":
    main()
