#!/usr/bin/env bash
# One-screen status of the on-policy judged runs (devdsk; needs kraken + dataprep credentials).
#   rl/kraken/status.sh [judge-prefix (q6)] [eval-judge-prefix (q5)]
Q=${1:-q6}; QE=${2:-q5}
# pods may run in either cluster (us-east-1 p5en queues, ap-south-1 B200 queue): query both contexts
kubectl() { for c in us-east-1 ap-south-1; do command kubectl --context "kraken-537124963878-ScientistRole-Obsidian-Leviathan-prod-11-$c" "$@" 2>/dev/null; done; }
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
export AWS_PROFILE=dataprep
date -u
echo "--- pods"
kubectl get pods -n obsidian 2>/dev/null | grep louislzh-aime | awk '{printf "%-44s %-10s restarts=%s age=%s\n", $1, $3, $4, $5}'
echo "--- trainers (last line)"
for p in $(kubectl get pods -n obsidian 2>/dev/null | awk '/louislzh-aime-op-/{print $1}'); do
  echo "== ${p%-worker-0}"
  kubectl logs -n obsidian "$p" --tail=4000 2>/dev/null | grep -E "^[0-9:]{8} |Traceback|Error" | grep -v EngineCore | tail -1 | cut -c1-200
done
echo "--- $Q claims (task: done/8, owners)"
aws s3 ls --recursive "$EG/judge_claims/$Q/" 2>/dev/null | awk '{print $4}' | sed "s#.*/judge_claims/$Q/##" | grep -v _hb |
  awk -F/ '{ if ($2 ~ /done/) d[$1]++; else c[$1]++ } END { for (t in c) printf "%-45s done %d/8 claimed %d\n", t, d[t]+0, c[t] }' | sort | tail -6
echo "--- $Q workers (last progress)"
for p in $(kubectl get pods -n obsidian 2>/dev/null | awk '/louislzh-aime-j'"${Q}"'/{print $1}'); do
  printf "%-32s " "${p%-worker-0}"; kubectl logs -n obsidian "$p" 2>/dev/null | grep -vE "it/s|EngineCore|WARNING|^\s*$" | grep -E "^[0-9]+/|judging units|requests in|exiting|vllm servers up|round:" | tail -1 | cut -c1-120; echo
done
echo "--- $QE eval judging: $(aws s3 ls --recursive "$EG/judge_claims/$QE/" 2>/dev/null | grep -c '\.done') units done of $(( $(aws s3 ls s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/$QE/ 2>/dev/null | wc -l) * 4 ))"
