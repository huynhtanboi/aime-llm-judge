"""Training curves and reward curves for rl/EXPERIMENT.md (writes rl/figures/*.png).

    python rl/plot_training.py [--buffer /tmp/aime_buf/train]

Figures:
  train_c_4epochs.png  per-step trainer metrics of the 4-epoch setting-C run (seed 0)
  train_paired.png     per-step trainer metrics of A / B / C-paired (3 seeds each) and C-full (3 seeds), 1 epoch
  reward.png           (a) mean reward of each training batch (fixed buffer: flat by construction),
                       (b) held-out accuracy = reward on the evaluation problems at every saved checkpoint,
                       (c) held-out truncation rate, (d) judge C0 rate of correct evaluation outputs
Needs the per-problem CSVs in rl/results/, the metrics.jsonl files, the judge labels, and a local copy of the
buffer shards (for panel a; skipped if absent).
"""
import argparse
import csv
import glob
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

COLORS = {"A": "#d62728", "B": "#1f77b4", "C(paired)": "#7f7f7f", "C(full)": "#2ca02c", "base": "black"}
RUNS = {  # arm -> [(label, metrics job, eval csv prefix)]
    "C(full)": [(f"C seed {s}", f"louislzh-aime-tr-c-q9b-{j}") for s, j in ((0, "v1"), (1, "s1"), (2, "s2"))],
    "A": [(f"A seed {s}", f"louislzh-aime-tr-pa-q9b-s{s}") for s in range(3)],
    "B": [(f"B seed {s}", f"louislzh-aime-tr-pb-q9b-s{s}") for s in range(3)],
    "C(paired)": [(f"C-paired seed {s}", f"louislzh-aime-tr-pc-q9b-s{s}") for s in range(3)],
}


def metrics(job):
    with open(os.path.join(R, f"{job}__metrics.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def eval_rows(prefix):
    rows = {}
    for task in ("eval", "eval18"):
        p = f"{prefix}__{task}.csv"
        if os.path.exists(p):
            with open(p) as f:
                rows.update({r["id"]: r for r in csv.DictReader(f)})
    return rows


def acc_ci(rows, iters=4000, seed=0):
    ids = sorted(rows)
    per = [int(rows[i]["n_correct"]) / int(rows[i]["n"]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(per) for _ in per) / len(per) for _ in range(iters))
    return sum(per) / len(per), boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def acc_diff_ci(rows, base, iters=4000, seed=0):
    """Accuracy minus base, paired bootstrap over problems."""
    ids = sorted(set(rows) & set(base))
    d = [int(rows[i]["n_correct"]) / int(rows[i]["n"]) - int(base[i]["n_correct"]) / int(base[i]["n"]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(iters))
    return sum(d) / len(d), boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def c0_table(name):
    paths = glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{name}__*.jsonl"))
    if not paths:
        return None
    per = {}
    for pth in paths:
        for line in open(pth):
            r = json.loads(line)
            if r.get("judge_error"):
                continue
            per.setdefault((r["task"], r["id"]), [0, 0])
            per[(r["task"], r["id"])][0] += r["process_ok"]
            per[(r["task"], r["id"])][1] += 1
    return per


def c0_diff_ci(name, base_name="base", iters=4000, seed=0):
    """C0 rate minus base, paired bootstrap over problems (pooled rates)."""
    a, b = c0_table(name), c0_table(base_name)
    if not a or not b:
        return None
    keys = sorted(set(a) & set(b))
    rng = random.Random(seed)
    rate = lambda t, ks: sum(t[k][0] for k in ks) / sum(t[k][1] for k in ks)   # noqa: E731
    boots = []
    for _ in range(iters):
        ks = [rng.choice(keys) for _ in keys]
        boots.append(rate(a, ks) - rate(b, ks))
    boots.sort()
    return rate(a, keys) - rate(b, keys), boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def trunc_rate(rows):
    return sum(int(r["n_truncated"]) for r in rows.values()) / sum(int(r["n"]) for r in rows.values())


def c0_ci(name, iters=4000, seed=0):
    paths = glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{name}__*.jsonl"))
    if not paths:
        return None
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get("judge_error")]
    per = {}
    for r in rows:
        per.setdefault((r["task"], r["id"]), [0, 0])
        per[(r["task"], r["id"])][0] += r["process_ok"]
        per[(r["task"], r["id"])][1] += 1
    keys = sorted(per)
    rng = random.Random(seed)
    boots = []
    for _ in range(iters):
        ks = [rng.choice(keys) for _ in keys]
        boots.append(sum(per[k][0] for k in ks) / sum(per[k][1] for k in ks))
    boots.sort()
    return sum(v[0] for v in per.values()) / sum(v[1] for v in per.values()), boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def fig_c_4epochs():
    M = metrics("louislzh-aime-tr-c-q9b-v1")
    steps = [m["step"] for m in M]
    panels = [("loss", "surrogate loss (PPO-clip objective, token mean)"), ("clip_frac", "fraction of clipped tokens"),
              ("kl_k3", "KL to the initial model (k3 estimate)"), ("entropy", "per-token entropy"),
              ("grad_norm", "gradient norm (before clipping)"), ("ratio_mean", "mean importance ratio")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (k, title) in zip(axes.flat, panels):
        ax.plot(steps, [m[k] for m in M], color=COLORS["C(full)"], lw=1.2)
        for b in (32, 64, 96):
            ax.axvline(b, color="0.8", ls="--", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step (16 problems per step; dashed = epoch boundary)")
        ax.grid(alpha=0.3)
    fig.suptitle("Setting C (plain outcome reward), seed 0, 4 epochs, 16 problems x 16 rollouts per step", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "train_c_4epochs.png"), dpi=130)
    plt.close(fig)


def fig_paired():
    panels = [("loss", "surrogate loss"), ("clip_frac", "fraction of clipped tokens"),
              ("kl_k3", "KL to the initial model (k3)"), ("entropy", "per-token entropy")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (k, title) in zip(axes.flat, panels):
        for arm, runs in RUNS.items():
            for i, (label, job) in enumerate(runs):
                M = metrics(job)[:32]
                if arm == "C(full)":
                    M = [m for m in M if m["epoch"] == 1]
                ax.plot([m["step"] for m in M], [m[k] for m in M], color=COLORS[arm], lw=1.1,
                        alpha=0.9 if i == 0 else 0.45, ls="--" if arm == "C(full)" else "-",
                        label=arm if i == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("One epoch: A / B / C-paired (399 problems, 25 steps) and C-full (502 problems, 32 steps, dashed); 3 seeds per arm",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "train_paired.png"), dpi=130)
    plt.close(fig)


def batch_rewards(buffer_glob):
    """Mean reward (fraction of reward-1 rollouts) of each step's training batch, reconstructed from the schedule."""
    import train_grpo as T
    labels = {}
    with open(os.path.join(HERE, "data", "labels", "louislzh-aime-ro-q9b-v1__gpt-5.6-luna.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("judge_error"):
                labels[(r["id"], r["sample_idx"])] = bool(r["process_ok"])
    paths = glob.glob(buffer_glob)
    out = {}
    specs = {"C(full)": ("C", False, 4, 0), "A": ("A", True, 1, 0), "B": ("B", True, 1, 0), "C(paired)": ("C", True, 1, 0)}
    for arm, (setting, paired, epochs, seed) in specs.items():
        groups, _ = T.load_buffer(paths, setting, labels, paired=paired, pair_seed=0)
        sched = T.build_schedule(len(groups), epochs, 16, seed)
        rew, tot_pos, tot = [], 0, 0
        for _, gidx in sched:
            pos = sum(1 for gi in gidx for s in groups[gi]["seqs"] if s["reward"] > 0)
            n = sum(len(groups[gi]["seqs"]) for gi in gidx)
            rew.append(pos / n)
            tot_pos += pos
            tot += n
        out[arm] = (rew, tot_pos / tot)
    return out


def fig_reward(buffer_glob):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    # (a) training-batch reward
    ax = axes[0, 0]
    if glob.glob(buffer_glob):
        for arm, (rew, overall) in batch_rewards(buffer_glob).items():
            ax.plot(range(1, len(rew) + 1), rew, color=COLORS[arm], lw=1.1, ls="--" if arm == "C(full)" else "-",
                    label=f"{arm} (overall {overall:.2f})")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "buffer shards not found locally", ha="center", transform=ax.transAxes)
    ax.set_title("(a) Mean reward of each training batch (share of reward-1 rollouts)\nrollouts are generated once: no trend by design, only batch-to-batch variation", fontsize=9)
    ax.set_xlabel("step")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

    # (b)(c)(d): held-out metrics at checkpoints
    base_rows = eval_rows(os.path.join(R, "louislzh-aime-ro-q9b-ev32"))
    b_acc, b_lo, b_hi = acc_ci(base_rows)
    b_tr = trunc_rate(base_rows)
    b_c0 = c0_ci("base")
    points = []   # (arm, label, step, rows, c0name)
    for ep in range(1, 5):
        points.append(("C(full)", f"C seed 0 epoch {ep}", 32 * ep,
                       eval_rows(os.path.join(R, f"louislzh-aime-tr-c-q9b-v1__eval32__ckpt_epoch{ep}")),
                       "c-s0-ep1" if ep == 1 else None))
    for s, j in ((1, "s1"), (2, "s2")):
        points.append(("C(full)", f"C seed {s}", 32, eval_rows(os.path.join(R, f"louislzh-aime-tr-c-q9b-{j}__eval32__ckpt_epoch1")), f"c-s{s}-ep1"))
    for arm, tag in (("A", "pa"), ("B", "pb"), ("C(paired)", "pc")):
        for s in range(3):
            points.append((arm, f"{arm} seed {s}", 25, eval_rows(os.path.join(R, f"louislzh-aime-tr-{tag}-q9b-s{s}__eval32__ckpt_epoch1")), f"{tag}-s{s}"))
    jitter = {"A": -1.2, "B": 0.0, "C(paired)": 1.2, "C(full)": 0.0}
    seen = set()
    for ax, key in ((axes[0, 1], "acc"), (axes[1, 0], "trunc"), (axes[1, 1], "c0")):
        if key == "acc":
            ax.axhline(0, color="black", lw=1, label=f"initial model ({b_acc:.3f})")
        elif key == "trunc":
            ax.axhline(b_tr, color="black", lw=1, label=f"initial model {b_tr:.3f}")
        elif b_c0:
            ax.axhline(0, color="black", lw=1, label=f"initial model ({b_c0[0]:.3f})")
        for arm, label, step, rows, c0name in points:
            if not rows:
                continue
            x = step + jitter[arm] + (0.6 * (int(label[-1]) - 1) if "seed" in label and "epoch" not in label and arm != "C(full)" else 0)
            lab = arm if (arm, key) not in seen else None
            seen.add((arm, key))
            if key == "acc":
                m, lo, hi = acc_diff_ci(rows, base_rows)
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=COLORS[arm], ms=5, capsize=3, label=lab)
            elif key == "trunc":
                ax.plot(x, trunc_rate(rows), "o", color=COLORS[arm], ms=5, label=lab)
            else:
                c = c0_diff_ci(c0name) if c0name else None
                if c:
                    ax.errorbar(x, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt="o", color=COLORS[arm], ms=5, capsize=3, label=lab)
        # connect the 4 epochs of C seed 0
        xs, ys = [], []
        for arm, label, step, rows, c0name in points:
            if label.startswith("C seed 0 epoch") and rows:
                xs.append(step)
                ys.append(acc_diff_ci(rows, base_rows)[0] if key == "acc" else trunc_rate(rows))
        if key != "c0":
            ax.plot(xs, ys, color=COLORS["C(full)"], lw=0.8, ls=":")
        ax.set_xlabel("training step (0 = initial model; 25 = paired arms, 1 epoch; 32/64/96/128 = C epochs 1-4)")
        ax.set_xticks([0, 25, 32, 64, 96, 128])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 1].set_title("(b) Held-out reward: accuracy minus the initial model (180 problems x 32 rollouts), paired 95% CI", fontsize=9)
    axes[1, 0].set_title("(c) Held-out truncation rate (rollouts cut off at 8192 tokens)", fontsize=9)
    axes[1, 1].set_title("(d) Process quality: C0 rate minus the initial model (judge-verified share of correct rollouts), paired 95% CI", fontsize=9)
    fig.suptitle("Reward over training: fixed on the training batches by design; measured on held-out problems at each saved checkpoint", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "reward.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", default="/tmp/aime_buf/train/*.jsonl.gz")
    args = ap.parse_args()
    fig_c_4epochs()
    fig_paired()
    fig_reward(args.buffer)
    print("wrote", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
