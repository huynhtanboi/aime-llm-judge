#!/usr/bin/env bash
# Plain-C (no judge) multi-round: round k (k >= 2) trains from the round-(k-1) checkpoint on the round-k buffer and
# generates the round-(k+1) buffer.   rl/kraken/submit_cfull_round.sh <k>
set -euo pipefail
cd "$(dirname "$0")/../.."
k=$1
if [ "$k" = 2 ]; then prev=louislzh-aime-tr-c-q9b-v1; else prev=louislzh-aime-tr-cfull-r$((k - 1)); fi
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
NEXT_ROLLOUT=louislzh-aime-ro-cfull-r$((k + 1)) NEXT_SEED=$((k + 1)) \
  rl/kraken/submit_train.sh "louislzh-aime-tr-cfull-r$k" "$EG/train/$prev/ckpt_epoch1" "louislzh-aime-ro-cfull-r$k" C "--epochs 1 --seed $k"
