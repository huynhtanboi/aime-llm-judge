"""One status line for a PLAN_N run from its metrics.jsonl on stdin (used by rl/kraken/nmon.sh)."""
import json
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "?"
rows = [json.loads(l) for l in sys.stdin if l.strip()]
if not rows:
    print(f"{name}: no metrics yet")
    sys.exit()
r = rows[-1]
n = len(rows)


def g(k, d="-"):
    v = r.get(k, d)
    return round(v, 4) if isinstance(v, float) else v


def mean(k):
    return sum(x.get(k, 0) for x in rows) / n


print(f"{name}: step {g('step')} | acc {g('batch_acc')} reward {g('mean_reward')} ent {g('entropy')} kl_old {g('kl_old')} "
      f"kl_ref {g('kl_ref')} gn {g('grad_norm')} peak {g('peak_gib')}G | groups pg {g('pg_active_groups')} "
      f"masked {g('n_masked_groups')} shuf {g('shuffleable_groups')}/{g('labels_changed')} | GC/SC/IC {g('n_GC')}/{g('n_SC')}/{g('n_IC')} "
      f"| mean sec gen/judge/train {mean('sec_gen'):.0f}/{mean('sec_judge'):.0f}/{mean('sec_train'):.0f}")
