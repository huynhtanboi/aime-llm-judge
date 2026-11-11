#!/usr/bin/env python3
"""Per-chunk training statistics of judged on-policy runs (label counts, usable groups, batch accuracy).

    python rl/judged_chunks.py louislzh-aime-op-j-flawed-r4 louislzh-aime-op-j-clean-r5 ...
Reads <job>/metrics.jsonl from S3 (AWS_PROFILE=dataprep); a resumed job's file contains its whole chain.
"""
import json
import subprocess
import sys

B = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train"

for job in sys.argv[1:]:
    out = subprocess.run(["aws", "s3", "cp", f"{B}/{job}/metrics.jsonl", "-"], capture_output=True, text=True).stdout
    rows = [json.loads(l) for l in out.splitlines() if l.strip()]
    print(f"== {job}")
    print(f"{'chunk':>5} {'steps':>8} {'acc':>6} {'usable':>6} {'allC':>5} {'GC':>5} {'SC':>5} {'SC/(GC+SC)':>10} {'reward':>7} {'ent':>6}")
    seen = set()
    for r in rows:
        c = r.get("chunk", (r["step"] - 1) // 12)
        if c in seen or "n_GC" not in r:
            continue
        seen.add(c)
        n = r["n_GC"] + r["n_SC"]
        print(f"{c:5d} {12 * c + 1:4d}-{12 * c + 12:3d} {r['batch_acc']:6.3f} {r.get('usable_groups', 0):6d} {r['all_correct']:5d} "
              f"{r['n_GC']:5d} {r['n_SC']:5d} {r['n_SC'] / max(n, 1):10.2f} {r['mean_reward']:7.2f} {r['entropy']:6.3f}")
