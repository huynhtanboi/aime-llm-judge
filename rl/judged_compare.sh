#!/usr/bin/env bash
# Compare the judged-rule runs with the matched standard-training control at one checkpoint (devdsk, AWS_PROFILE=dataprep).
#   rl/judged_compare.sh 48 [suffix (s0c)] [control (j-answer-s0)]
# Summarizes any eval32/step<k> not yet in rl/results, prints accuracy vs base and the difficulty split, and builds the
# judge tasks (8 correct per problem) for process quality into judge_in/<EVALQ (q5)>/ when they do not exist yet.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_PROFILE=dataprep
K=$1; SUF=${2:-s0c}; CTRL=${3:-j-answer-s0}; EVALQ=${EVALQ:-q5}
B=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train
IN=s3://agi-dataprep-us-east-1/louislzh/aime/judge_in
R=rl/results
BASE=$R/louislzh-aime-ro-q9b-ev32-16k__eval.csv+$R/louislzh-aime-ro-q9b-ev32-16k__eval18.csv
runs=("$CTRL" "j-clean-$SUF" "j-flawed-$SUF" "j-cpen-$SUF")
args=()
for r in "${runs[@]}"; do
  job=louislzh-aime-op-$r
  if [ ! -f "$R/${job}__eval32__step${K}__eval18.csv" ]; then
    if aws s3 ls "$B/$job/eval32/step$K/eval18/" >/dev/null 2>&1; then
      python3 rl/summarize_rollouts.py "$B/$job/eval32/step$K" | grep -v per-problem | cut -c1-140
    else
      echo "$r: no eval at step $K yet"; continue
    fi
  fi
  args+=("$R/${job}__eval32__step${K}__eval.csv+$R/${job}__eval32__step${K}__eval18.csv")
done
[ ${#args[@]} -gt 0 ] || exit 0
echo; python3 rl/compare_evals.py "$BASE" "${args[@]}" | sed 's/louislzh-aime-op-//; s/__eval32__/ /; s/__eval.csv//' | cut -c1-120
echo; python3 rl/difficulty_split.py "$BASE" "${args[@]}" | sed 's/__eval32__/ /'
echo
for r in "${runs[@]}"; do
  job=louislzh-aime-op-$r; N=$r-step$K
  [ -f "$R/${job}__eval32__step${K}__eval18.csv" ] || continue
  if aws s3 ls "$IN/$EVALQ/judge_eval16_$N.jsonl.gz" >/dev/null 2>&1; then echo "judge task for $N already queued"; continue; fi
  mkdir -p /tmp/aime_eval16/$N
  aws s3 cp --recursive "$B/$job/eval32/step$K/" /tmp/aime_eval16/$N/ --only-show-errors
  python3 rl/make_judge_tasks.py eval /tmp/aime_eval16/$N --name "$N" --per-problem 8 --out "judge_eval16_$N" | tail -1
  aws s3 mv "$IN/judge_eval16_$N.jsonl.gz" "$IN/$EVALQ/judge_eval16_$N.jsonl.gz" --only-show-errors
done
echo "process quality once judged: python3 rl/collect_judge.py eval judge_eval16_<name> --jobs 'louislzh-aime-jq5*'; python3 rl/process_quality.py --judge=kimi-k2.6 base16k ${runs[*]/%/-step$K}"
