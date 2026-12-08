#!/usr/bin/env bash
# Outcome-only arms that need no judge, pre-run under every lr/KL configuration the pilot left standing (12/2: lr 2e-6
# without KL excluded -- length blow-up; lr1kl0, lr1kl1, lr2kl1 stable). The configuration the pilot finally picks (by dev J
# over O and H, PLAN_N 10.4) gives the main-table O arm; the other two are reported as sensitivity, not chosen on.
#   rl/kraken/submit_o_arms.sh fresh     N02 O x 3 seeds x 3 configs on A100  (obsidian-2-p4d.24xlarge-us-east-1-tas)
#   rl/kraken/submit_o_arms.sh block     N05 Block O x 3 seeds x 3 configs on H200 (obsidian-2-p5e.48xlarge-us-east-1-tas)
# env: CONFIGS="lr1kl0 lr1kl1 lr2kl1", SEEDS="0 1 2", DRY=1
set -euo pipefail
cd "$(dirname "$0")/../.."
SCHED=${1:?fresh|block}
case "$SCHED" in
  fresh) export QUEUE=${QUEUE:-obsidian-2-p4d.24xlarge-us-east-1-tas}; tag=n02-o;;
  block) export QUEUE=${QUEUE:-obsidian-2-p5e.48xlarge-us-east-1-tas};     tag=n05-blk-o;;
  *) echo "fresh or block" >&2; exit 1;;
esac
for cfg in ${CONFIGS:-lr1kl0 lr1kl1 lr2kl1}; do
  lr=$([ "${cfg:2:1}" = 1 ] && echo 1e-6 || echo 2e-6); kl=$([ "${cfg:5:1}" = 0 ] && echo 0 || echo 0.01)
  for seed in ${SEEDS:-0 1 2}; do
    name=louislzh-aime-op-$tag-s$seed-$cfg
    echo "== $name  ($SCHED, lr $lr, kl $kl, seed $seed, 144 rounds)"
    [ -n "${DRY:-}" ] && continue
    SCHED=$SCHED LR=$lr KL=$kl rl/kraken/submit_n.sh "$name" O "$seed" 2>&1 | tail -1
  done
done
