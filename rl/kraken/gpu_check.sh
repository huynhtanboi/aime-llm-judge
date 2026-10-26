#!/usr/bin/env bash
# GPU utilization of all my running pods (devdsk; needs kubectl creds).   rl/kraken/gpu_check.sh [prefix]
# One line per pod: mean GPU util over the 8 GPUs, GPU memory, pod age, and the last progress line of its log, so idle
# nodes (model download / load phase, or a job that has finished its work and is waiting) are visible at a glance.
set -uo pipefail
P=${1:-louislzh-aime}
kubectl get pods -n obsidian --no-headers 2>/dev/null | awk -v p="$P" '$1 ~ "^"p && $3 == "Running" {print $1, $5}' | while read -r pod age; do
  u=$(kubectl exec -n obsidian "$pod" -- nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null |
      awk -F, '{u+=$1; m+=$2; n++} END {if (n) printf "%3d%% %4.0fGB", u/n, m/n/1024; else printf "  n/a      "}')
  last=$(kubectl logs -n obsidian "$pod" --tail=400 2>/dev/null | grep -E '/h\)|TASK_DONE|servers up|inputs ready|judging|no new work|step |eval|rollout' | tail -1 | cut -c1-70)
  printf "%-34s %s  age %-6s %s\n" "${pod%-worker-0}" "$u" "$age" "$last"
done
