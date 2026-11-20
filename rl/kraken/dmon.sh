#!/usr/bin/env bash
# Monitor the Dr. GRPO series (devdsk, AWS_PROFILE=dataprep): trainer steps, pending judge units, worker states; summarizes new
# eval32/step<k> outputs into rl/results and posts their process-quality judge tasks into q11 (both regions).
#   rl/kraken/dmon.sh [run names...]     default: d-answer-s0 d-answer-s1 d-cpen-s0 d-cpen-s1 d-partial-s0 d-partial-s1
set -uo pipefail
cd "$(dirname "$0")/../.."
export AWS_PROFILE=dataprep
E=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
IN=s3://agi-dataprep-us-east-1/louislzh/aime/judge_in
RUNS=("$@"); [ ${#RUNS[@]} -gt 0 ] || RUNS=(d-switch-s0 d-switch-s1 d-partial5-s0 d-partial5-s1 d-partial5-s2 d-partial-s2 j-answer-s2c j-clean-s2c j-flawed-s2c j-cpen-s2c)
date -u
for r in "${RUNS[@]}"; do
  job=louislzh-aime-op-$r
  last=$(aws s3 cp "$E/train/$job/metrics.jsonl" - 2>/dev/null | tail -1)
  echo "$r: $(echo "$last" | python3 -c 'import sys,json; r=json.loads(sys.stdin.readline().strip() or "{}"); print("step", r.get("step"), "groups", r.get("usable_groups"), "reward", r.get("mean_reward"), "acc", r.get("batch_acc"), "ent", round(r.get("entropy",0),3), "kl", round(r.get("kl_old",0),3))') $(aws s3 ls "$E/runs/$job/" | grep -o DONE) hb $(aws s3 ls "$E/runs/$job/hb/" | sort | tail -1 | awk '{print $2}')"
  for k in $(aws s3 ls "$E/train/$job/eval32/" 2>/dev/null | awk '{print $2}' | tr -d / | sed 's/step//'); do
    [ -f "rl/results/${job}__eval32__step${k}__eval18.csv" ] && continue
    aws s3 ls "$E/train/$job/eval32/step$k/eval18/" >/dev/null 2>&1 || continue
    python3 rl/summarize_rollouts.py "$E/train/$job/eval32/step$k" 2>&1 | grep -v per-problem | cut -c1-120
    n=$r-step$k
    python3 rl/make_judge_tasks.py eval "$E/train/$job/eval32/step$k" --name "$n" --per-problem 8 --out "judge_eval16_$n" 2>&1 | tail -1 | cut -c1-40
    aws s3 cp "/tmp/judge_eval16_$n.jsonl.gz" "s3://agi-dataprep-ap-south-1/louislzh/aime/judge_in/q11/judge_eval16_$n.jsonl.gz" --only-show-errors &&
      aws s3 mv "$IN/judge_eval16_$n.jsonl.gz" "$IN/q11/judge_eval16_$n.jsonl.gz" --only-show-errors
  done
done
echo "--- q8 pending: $(for t in $(aws s3 ls "$E/judge_claims/q8/" | awk '{print $2}' | tr -d / | grep "op-d\|s2c"); do n=$(aws s3 ls "$E/judge_claims/q8/$t/" | grep -c done); [ "$n" -lt 8 ] && echo -n "${t#louislzh-aime-op-}=$n/8 "; done)"
echo "--- q11 pending: $(for t in $(aws s3 ls "$E/judge_claims/q11/" | awk '{print $2}' | tr -d / | grep -v _hb); do n=$(aws s3 ls "$E/judge_claims/q11/$t/" | grep -c '\.done'); [ "$n" -lt 4 ] && echo -n "${t#judge_eval16_}=$n/4 "; done) | posted: $(aws s3 ls "$IN/q11/" | grep -c "d-")"
echo "--- jobs: $(kraken jobs list -p obsidian -r louislzh -n 60 2>&1 | grep -v "^Job Name" | awk '{printf "%s %s\n",$1,$2}' | grep "jq8w\|jq11[abdvwxyz]\|op-d-switch\|op-d-partial5\|op-d-partial-s2\|op-j-.*-s2c" | awk '{print $2}' | sort | uniq -c | tr '\n' ';')"
kraken jobs list -p obsidian -r louislzh -n 60 2>&1 | grep -v "^Job Name" | awk '{printf "%s %s\n",$1,$2}' | grep "jq8w\|jq11[abdvwxyz]\|op-d-switch\|op-d-partial5\|op-d-partial-s2\|op-j-.*-s2c" | grep -v "RUNNING\|SUCCEEDED" | sed 's/louislzh-aime-//' | tr '\n' ';'; echo
