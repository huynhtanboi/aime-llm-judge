#!/usr/bin/env bash
# Multi-round RL: submit the round-k training of one arm (k >= 2), which also evaluates the new checkpoint and
# generates the round-(k+1) buffer.   rl/kraken/submit_round.sh <pa|pb|pc> <k>
# Names: round-1 checkpoint louislzh-aime-tr-<arm>-<TAG>-s0, buffers louislzh-aime-ro-<arm>-<TAG>-r<k>, training jobs
# louislzh-aime-tr-<arm>-<TAG>-r<k>; TAG=k (Kimi-K2.6 judge, default). The Luna-judged runs of 10/23-24 used no tag
# (louislzh-aime-tr-<arm>-q9b-s0, louislzh-aime-ro-<arm>-r<k>, louislzh-aime-tr-<arm>-r<k>).
# Requires the labels rl/data/labels/louislzh-aime-ro-<arm>-<TAG>-r<k>__<JUDGE>.jsonl (rl/collect_judge.py buffer ...).
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=$1; k=$2
TAG=${TAG:-k}; JUDGE=${JUDGE:-kimi-k2.6}
case $arm in pa) S=A;; pb) S=B;; pc) S=C;; pan) S=An;; pbn) S=Bn;; *) echo "arm must be pa|pb|pc|pan|pbn" >&2; exit 1;; esac
if [ "$k" = 2 ]; then prev=louislzh-aime-tr-$arm-$TAG-s0; else prev=louislzh-aime-tr-$arm-$TAG-r$((k - 1)); fi
run=louislzh-aime-ro-$arm-$TAG-r$k
L=rl/data/labels/${run}__$JUDGE.jsonl
[ -s "$L" ] || { echo "missing labels $L" >&2; exit 1; }
n_err=$(grep -c '"judge_error": "' "$L" || true)
[ "$n_err" = 0 ] || echo "warning: $L has $n_err failed judgements (those rollouts count as answer-correct, unlabelled)" >&2
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
NEXT_ROLLOUT=louislzh-aime-ro-$arm-$TAG-r$((k + 1)) NEXT_SEED=$((k + 1)) \
  rl/kraken/submit_train.sh "louislzh-aime-tr-$arm-$TAG-r$k" "$EG/train/$prev/ckpt_epoch1" "$run" "$S" \
    "--epochs 1 --seed $k --paired --pair-seed $k --labels $L"
