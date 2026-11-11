#!/usr/bin/env bash
# One scheduling tick for the judged on-policy runs (devdsk; needs kraken + dataprep credentials). Call it every 15-20 min.
#   rl/kraken/judged_tick.sh [state file (rl/kraken/judged_runs.tsv)]
# The trainer gives its node back while the judge works (--judge-wait-exit, marker WAITING_JUDGE under its S3 prefix).
# For every run in the state file (columns: run rule last_job seq), if the last job is no longer running and did not
# finish training, and its pending judge task has all shards done, a successor job is submitted with RESUME_JOB=<last>
# (checkpoint, saved chunk and run tag are inherited), and the state file is updated.
set -euo pipefail
cd "$(dirname "$0")/../.."
STATE=${1:-rl/kraken/judged_runs.tsv}
export AWS_PROFILE=dataprep
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
Q=${QUEUE:-o2-ermis-p6-b200.48xlarge-ap-south-1-nt-tas}
COMMON=${TRAIN_ARGS:-"--chunk-problems 96 --steps-per-chunk 12 --group-size 16 --steps 144 --eval-every 48 --ckpt-every 12 --snapshot-every 24 --judge-prefix q8 --judge-shards 8 --judge-timeout 14400 --judge-wait-exit 300"}
jobs=$(kraken jobs list -p obsidian -r louislzh -n 300 2>/dev/null | awk 'NR>1{print $1, $2}')
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
while read -r run rule last seq; do
  [ -n "$run" ] && [ "${run:0:1}" != "#" ] || { echo "$run $rule $last $seq" >> "$tmp"; continue; }
  st=$(echo "$jobs" | awk -v j="$last" '$1==j{print $2}' | head -1); st=${st:-UNKNOWN}
  line="$run $rule $last $seq"
  case "$st" in
    RUNNING|QUEUED|PENDING*|RESTARTING|CREATED|STOPPING)
      echo "$run: $last $st"; echo "$line" >> "$tmp"; continue;;
  esac
  if aws s3 ls "$EG/train/$last/TRAIN_DONE" >/dev/null 2>&1; then
    echo "$run: finished ($last)"; echo "$line" >> "$tmp"; continue
  fi
  wait_json=$(aws s3 cp "$EG/train/$last/WAITING_JUDGE" - 2>/dev/null || true)
  if [ -n "$wait_json" ]; then
    task=$(echo "$wait_json" | python3 -c 'import sys,json; print(json.load(sys.stdin)["task"])')
    prefix=$(echo "$COMMON" | grep -oE -- '--judge-prefix [a-z0-9]+' | awk '{print $2}')
    shards=$(echo "$COMMON" | grep -oE -- '--judge-shards [0-9]+' | awk '{print $2}')
    done=$(aws s3 ls "$EG/judge_claims/$prefix/$task/" 2>/dev/null | grep -c '\.done' || true)
    if [ "$done" -lt "$shards" ]; then
      echo "$run: $last exited ($st), judge $done/$shards on $task -> waiting"; echo "$line" >> "$tmp"; continue
    fi
    reason="judge done ($done/$shards on $task)"
  else
    reason="job $st without WAITING_JUDGE (preempted/failed): resume"
  fi
  next=$((seq + 1)); name="louislzh-aime-op-j-$run-r$next"
  echo "$run: $reason -> submitting $name (resume from $last)"
  out=$(QUEUE=$Q RESUME_JOB=$last rl/kraken/submit_onpolicy.sh "$name" Qwen3.5-9B "$rule" 0 "$COMMON" 2>&1 || true)
  echo "$out" | grep -E "Success|Error|failed" | cut -c1-200
  if echo "$out" | grep -q "Successfully submitted"; then echo "$run $rule $name $next" >> "$tmp"; else echo "$line" >> "$tmp"; fi
done < "$STATE"
cp "$tmp" "$STATE"
echo "--- state"; cat "$STATE"
