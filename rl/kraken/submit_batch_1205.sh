#!/usr/bin/env bash
# 12/4 (PST) batch to the A100 queue, submitted under the reclaim deadline. Interim common configuration lr 1e-6, KL 0
# (rule: best mean dev accuracy over the O and H pilot arms at round 24 among the configurations without a length
# blow-up -- lr1kl0 0.851, lr1kl1 0.847, lr2kl1 0.835, lr2kl0 excluded; see audit_report 5g). If the pilot's final
# rule (dev J at round 48) picks another configuration, these runs become the sensitivity set and the main table is rerun.
#   rl/kraken/submit_batch_1205.sh [DRY=1]
set -euo pipefail
cd "$(dirname "$0")/../.."
export QUEUE=o2-speech-p4-iad-sonic-tas
LR=1e-6; KL=0; J="--judge-timeout 28800"          # 16 judged runs share 7 Kimi workers: a task may wait hours for its turn
sub() {  # name cond seed sched extra
  echo "== $1 ($2, seed $3, $4)"; [ -n "${DRY:-}" ] && return 0
  SCHED=$4 LR=$LR KL=$KL rl/kraken/submit_n.sh "$1" "$2" "$3" "$5" 2>&1 | tail -1
}
for s in 0 1 2; do
  sub louislzh-aime-op-n02-h-s$s-lr1kl0    H    $s fresh "$J"            # N02 Hard gate
  sub louislzh-aime-op-n02-hpi-s$s-lr1kl0  Hpi  $s fresh "$J"            # N02 group-shuffled gate
  sub louislzh-aime-op-n03-c05-s$s-lr1kl0  c0.5 $s fresh "$J"            # N03 SC reward 0.5 (FAPO-style point)
  sub louislzh-aime-op-n05-blkh-s$s-lr1kl0 H    $s block "$J"            # N05 Block Hard gate
  sub louislzh-aime-op-n05-blkoa-s$s-lr1kl0 O   $s block ""              # N05 Block O rerun on A100 (hardware-matched to Block H)
  sub louislzh-aime-op-n05-g32o-s$s-lr1kl0 O    $s fresh "--group-size 32"   # N05 10.2: G=32 Outcome, exposure-matched 144 rounds
done
for s in 3 4; do
  sub louislzh-aime-op-n02-o-s$s-lr1kl0    O    $s fresh ""              # pre-registered extra seeds for the 5-seed plan
done
