#!/usr/bin/env bash
# PLAN_N 10.4 pilot: lr in {1e-6, 2e-6} x KL in {0, 0.01} on O and H, seed 0, 48 rounds -> 8 short runs.
#   rl/kraken/submit_pilot.sh [TAG]        names: louislzh-aime-op-n-pilot<TAG>-<o|h>-lr<1|2>-kl<0|1> (job names must be lowercase)
# env: ONLY="O H" (conditions), LRS="1e-6 2e-6", KLS="0 0.01", QUEUE, JUDGE_PREFIX (qn), JUDGE_SHARDS (8), DRY=1 (print only)
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=${1:-}
for cond in ${ONLY:-O H}; do
  for lr in ${LRS:-1e-6 2e-6}; do
    for kl in ${KLS:-0 0.01}; do
      l=${lr%e-6}; k=$([ "$kl" = 0 ] && echo 0 || echo 1)
      name=louislzh-aime-op-n-pilot$TAG-$(echo "$cond" | tr A-Z a-z)-lr$l-kl$k
      echo "== $name  (cond $cond, lr $lr, kl $kl, 48 rounds, seed 0)"
      [ -n "${DRY:-}" ] && continue
      STEPS=48 LR=$lr KL=$kl rl/kraken/submit_n.sh "$name" "$cond" 0 2>&1 | tail -1
    done
  done
done
