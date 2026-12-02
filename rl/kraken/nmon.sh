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
  aws s3 cp "$E/train/$job/metrics.jsonl" - 2>/dev/null | python3 -c '
import sys, json
rows = [json.loads(l) for l in sys.stdin if l.strip()]
if not rows:
    print("'"$r"': no metrics yet"); sys.exit()
r = rows[-1]; n = len(rows)
g = lambda k, d=0: r.get(k, d)
sg = sum(x.get("sec_gen", 0) for x in rows) / n; sj = sum(x.get("sec_judge", 0) for x in rows) / n; st = sum(x.get("sec_train", 0) for x in rows) / n
print(f"'"$r"': step {g(\"step\")} | acc {g(\"batch_acc\")} reward {g(\"mean_reward\")} ent {round(g(\"entropy\"),3)} kl_old {round(g(\"kl_old\"),4)} kl_ref {round(g(\"kl_ref\"),4)} gn {round(g(\"grad_norm\"),3)} peak {g(\"peak_gib\")}G"
      f" | groups pg {g(\"pg_active_groups\",\"-\")} masked {g(\"n_masked_groups\",\"-\")} shuf {g(\"shuffleable_groups\",\"-\")}/{g(\"labels_changed\",\"-\")}"
      f" | GC/SC/IC {g(\"n_GC\",\"-\")}/{g(\"n_SC\",\"-\")}/{g(\"n_IC\",\"-\")} | mean sec gen/judge/train {sg:.0f}/{sj:.0f}/{st:.0f}")
'
  hb=$(aws s3 ls "$E/runs/$job/hb/" 2>/dev/null | sort | tail -1 | awk '{print $1" "$2}')
  echo "    hb $hb  $(aws s3 ls "$E/runs/$job/" 2>/dev/null | grep -o 'DONE')  evals: $(aws s3 ls "$E/train/$job/eval32/" 2>/dev/null | awk '{print $2}' | tr -d / | tr '\n' ' ')"
done
echo "--- $PFX pending: $(for t in $(aws s3 ls "$E/judge_claims/$PFX/" 2>/dev/null | awk '{print $2}' | tr -d /); do n=$(aws s3 ls "$E/judge_claims/$PFX/$t/" | grep -c '\.done'); [ "$n" -lt "${JUDGE_SHARDS:-8}" ] && echo -n "${t#louislzh-aime-op-}=$n "; done)"
echo "--- jobs:"; kraken jobs list -p obsidian -r louislzh -n 80 2>&1 | grep -v "^Job Name" | awk '{printf "%s %s\n",$1,$2}' | grep -E "op-n-|jqn" | sed 's/louislzh-aime-//' | sort | awk '{a[$2]=a[$2]" "$1} END{for(k in a) print "  "k":"a[k]}'
