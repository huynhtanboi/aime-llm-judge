#!/usr/bin/env bash
# One-shot monitor for PLAN_N runs (devdsk, AWS_PROFILE=dataprep).   rl/kraken/nmon.sh [run suffixes...]
#   e.g. rl/kraken/nmon.sh n-pilot-O-lr1-kl0 n-pilot-H-lr1-kl0      (job = louislzh-aime-op-<suffix>)
# Prints per run: last step, round timings, judge/mask/shuffle counters, heartbeat age; then the pending qn judge units
# and the state of the qn judge workers.
set -uo pipefail
cd "$(dirname "$0")/../.."
export AWS_PROFILE=dataprep
E=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
PFX=${JUDGE_PREFIX:-qn}
RUNS=("$@")
[ ${#RUNS[@]} -gt 0 ] || RUNS=($(aws s3 ls "$E/train/" | awk '{print $2}' | tr -d / | sed 's/louislzh-aime-op-//' | grep "^n-"))
date -u
for r in "${RUNS[@]}"; do
  job=louislzh-aime-op-$r
  aws s3 cp "$E/train/$job/metrics.jsonl" - 2>/dev/null | python3 rl/nmon_row.py "$r"
  hb=$(aws s3 ls "$E/runs/$job/hb/" 2>/dev/null | sort | tail -1 | awk '{print $1" "$2}')
  echo "    hb $hb  $(aws s3 ls "$E/runs/$job/" 2>/dev/null | grep -o 'DONE')  evals: $(aws s3 ls "$E/train/$job/eval32/" 2>/dev/null | awk '{print $2}' | tr -d / | tr '\n' ' ')"
done
echo "--- $PFX pending: $(for t in $(aws s3 ls "$E/judge_claims/$PFX/" 2>/dev/null | awk '{print $2}' | tr -d /); do n=$(aws s3 ls "$E/judge_claims/$PFX/$t/" | grep -c '\.done'); [ "$n" -lt "${JUDGE_SHARDS:-8}" ] && echo -n "${t#louislzh-aime-op-}=$n "; done)"
echo "--- jobs:"; kraken jobs list -p obsidian -r louislzh -n 150 2>&1 | grep -v "^Job Name" | awk '{printf "%s %s\n",$1,$2}' | grep -E "op-n-|jqn" | sed 's/louislzh-aime-//' | sort | awk '{a[$2]=a[$2]" "$1} END{for(k in a) print "  "k":"a[k]}'
