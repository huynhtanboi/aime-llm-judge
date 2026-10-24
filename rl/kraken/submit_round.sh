#!/usr/bin/env bash
# Multi-round RL: submit the round-k training of one arm (k >= 2), which also evaluates the new checkpoint and
# generates the round-(k+1) buffer.   rl/kraken/submit_round.sh <pa|pb|pc> <k>
# Requires the labels rl/data/labels/louislzh-aime-ro-<arm>-r<k>__gpt-5.6-luna.jsonl (judge_buffer.py) and the
# previous round's checkpoint (round 1: louislzh-aime-tr-<arm>-q9b-s0).
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=$1; k=$2
case $arm in pa) S=A;; pb) S=B;; pc) S=C;; *) echo "arm must be pa|pb|pc" >&2; exit 1;; esac
if [ "$k" = 2 ]; then prev=louislzh-aime-tr-$arm-q9b-s0; else prev=louislzh-aime-tr-$arm-r$((k - 1)); fi
L=rl/data/labels/louislzh-aime-ro-$arm-r$k__gpt-5.6-luna.jsonl
[ -s "$L" ] || { echo "missing labels $L" >&2; exit 1; }
n_err=$(grep -c '"judge_error": "' "$L" || true)
[ "$n_err" = 0 ] || { echo "$L has $n_err failed judgements; re-run judge_buffer.py --retry-failed" >&2; exit 1; }
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
NEXT_ROLLOUT=louislzh-aime-ro-$arm-r$((k + 1)) NEXT_SEED=$((k + 1)) \
  rl/kraken/submit_train.sh "louislzh-aime-tr-$arm-r$k" "$EG/train/$prev/ckpt_epoch1" "louislzh-aime-ro-$arm-r$k" "$S" \
    "--epochs 1 --seed $k --paired --pair-seed $k --labels $L"
