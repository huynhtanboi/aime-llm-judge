"""Devdsk watchdog for the S3 judge queues: when a queue has tasks that no live worker is judging, submit new Kimi
workers. Fixes the recurring trap where workers idle-exit (60 min, platform rule) while trainers are evicted or slow,
and the returning trainers then wait for a judge that no longer exists (12/5 and 12/6: N02 lost ~13 h each time).

    nohup setsid python3 rl/kraken/judge_watchdog.py --prefix qn --prefix zma-20261206-e03-kimi-s0 ... > ~/lamx/wd/watchdog.log 2>&1 &

Every --interval seconds, per prefix: list judge_in/<prefix>/*.jsonl.gz; a task is OPEN when fewer than --nshards .done
markers exist under judge_claims/<prefix>/<task>/ and no claim marker was written in the last --stale minutes. Live
workers = jobs named <worker-base>-* (recorded in ~/lamx/wd/<prefix>.workers) whose Kraken status is RUNNING/PENDING/
QUEUED/RESTARTING. If OPEN tasks exist and live workers < --min-workers, submit the difference (round-robin shards) via
rl/kraken/submit_judge.sh from --repo (a clean checkout; sync_code refuses dirty trees). AWS credentials come from
AWS_CONFIG_FILE=~/lamx/wd/aws_config, whose profile uses `ada credentials print` as credential_process (needs a valid
Midway cookie: run mwinit daily). Trainers are only resubmitted (--resume-file), never stopped; the only jobs it stops
are old workers listed in --retire-file once their replacement is up. Workers go to --queue (the H200 nodepool queue).
"""
import argparse
import json
import os
import subprocess
import time

HOME = os.path.expanduser("~")
WD = os.path.join(HOME, "lamx", "wd")
EG = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime"
ENV = {**os.environ, "AWS_CONFIG_FILE": os.path.join(WD, "aws_config"), "AWS_PROFILE": "wd",
       "AWS_SHARED_CREDENTIALS_FILE": "/nonexistent"}
ENV.pop("AWS_SESSION_TOKEN", None); ENV.pop("AWS_ACCESS_KEY_ID", None); ENV.pop("AWS_SECRET_ACCESS_KEY", None)


def _retry(fn, what):
    """devdsk's home file system intermittently fails with OSError 38 (ENOSYS); it killed this watchdog on 12/7 and
    again on 12/8 14:43 UTC (N02 then went 4 h without worker resubmission). Retry instead of dying."""
    for k in range(6):
        try:
            return fn()
        except OSError as e:
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), f"{what}: {e!r}, retry {k + 1}", flush=True)
            time.sleep(5 * (k + 1))
    return fn()


def load_json(path, default=None):
    def f():
        if not os.path.exists(path):
            return default
        with open(path) as fh:
            return json.load(fh)
    return _retry(f, f"read {path}")


def dump_json(path, obj, **kw):
    def f():
        with open(path + ".tmp", "w") as fh:
            json.dump(obj, fh, **kw)
        os.replace(path + ".tmp", path)
    return _retry(f, f"write {path}")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV, **kw)


def s3ls(prefix):
    out = sh(f"aws s3 ls '{prefix}'").stdout
    rows = []
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 4:
            rows.append((p[0] + " " + p[1], p[-1]))
        elif len(p) >= 2 and p[0] == "PRE":
            rows.append((None, p[1].rstrip("/")))
    return rows


def open_tasks(prefix, nshards, stale_min, max_age_h=72):
    """Tasks posted in the last max_age_h hours that are not finished and have had no claim activity for stale_min."""
    now = time.mktime(time.gmtime(time.time()))
    tasks = {}
    for ts, n in s3ls(f"{EG}/judge_in/{prefix}/"):
        if ts and n.endswith(".jsonl.gz") and not n.startswith("_"):
            posted = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
            if now - posted < max_age_h * 3600:
                tasks[n[:-len(".jsonl.gz")]] = posted
    if not tasks:
        return []
    # one recursive listing of all claim markers of this prefix instead of one listing per task
    out = sh(f"aws s3 ls --recursive '{EG}/judge_claims/{prefix}/'").stdout
    done, newest = {}, {}
    for line in out.splitlines():
        p = line.split()
        if len(p) < 4:
            continue
        key = p[-1]; parts = key.split("/")
        if len(parts) < 2:
            continue
        task, marker = parts[-2], parts[-1]
        ts = time.mktime(time.strptime(p[0] + " " + p[1], "%Y-%m-%d %H:%M:%S"))
        newest[task] = max(newest.get(task, 0.0), ts)
        if marker.endswith(".done"):
            done[task] = done.get(task, 0) + 1
    res = []
    for t, posted in tasks.items():
        if done.get(t, 0) >= nshards:
            continue
        age_min = (now - max(newest.get(t, 0.0), posted)) / 60
        if age_min > stale_min:
            res.append((t, done.get(t, 0), round(age_min)))
    return res


def job_status(name):
    out = sh(f"source ~/.lf_env >/dev/null 2>&1; kraken jobs describe -p obsidian -j {name} 2>&1 | grep -E '^\\s+status: ' | tail -1").stdout
    return out.strip().split(":")[-1].strip() if out.strip() else "UNKNOWN"


def resume_trainers(args):
    if not os.path.exists(args.resume_file):
        return
    entries = load_json(args.resume_file, [])
    changed = False
    for e in entries:
        run = e["run"]
        chain = e.setdefault("chain", [run])
        if sh(f"aws s3 ls '{EG}/runs/{run}/DONE'").stdout.strip():
            if not e.get("done"):
                print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), run, "DONE", flush=True); e["done"] = True; changed = True
            continue
        newest = chain[-1]
        st = job_status(newest)
        if st not in ("STOPPED", "FAILED"):
            continue
        # crash-loop guard (12/8: two Block runs stopped before their first checkpoint were resubmitted six times, each
        # burning 40 restarts): a STOPPED job is the expected idle kill; two FAILED jobs in a row block the run until a
        # human looks at it
        e["fails"] = e.get("fails", 0) + 1 if st == "FAILED" else 0
        if e["fails"] > 2:
            if not e.get("blocked"):
                e["blocked"] = True; changed = True
                print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), run, f"BLOCKED: {newest} FAILED {e['fails']} times in a row",
                      flush=True)
            continue
        nxt = f"{run}-r{len(chain)}"
        # ALLOW_FRESH=1: a predecessor stopped before its first checkpoint restarts at step 0 under the same run tag and
        # replays its saved chunks and verdicts (pod_onpolicy.sh refuses this by default)
        cmd = (f"source ~/.lf_env >/dev/null 2>&1; cd '{args.repo}' && ALLOW_FRESH=1 PRIORITY={e.get('priority', 'LOW')} QUEUE={e['queue']} "
               f"RESUME_JOB={newest} SCHED={e['sched']} "
               f"LR={e.get('lr', '1e-6')} KL={e.get('kl', '0.01')} bash rl/kraken/submit_n.sh {nxt} {e['cond']} {e['seed']} "
               f"'{e.get('extra', '--judge-timeout 28800')}'")
        r = sh(cmd)
        ok = "Successfully submitted" in r.stdout
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), run, f"newest {newest} is {st}: resubmitted as {nxt}",
              "OK" if ok else "FAILED: " + (r.stdout + r.stderr)[-300:], flush=True)
        if ok:
            chain.append(nxt); changed = True
    if changed:
        dump_json(args.resume_file, entries, indent=1)


def retire_workers(args):
    """Make-before-break replacement of workers whose settings are fixed at submission (TAKE, code version). Each entry
    {prefix, stop, after} of the retire file stops job `stop` once worker `after` has a fresh heartbeat and has uploaded
    verdicts (its model is loaded and it is judging), so the queue keeps its capacity during the swap and the two generations overlap for one
    model load only. Entries stay until the stop is confirmed."""
    if not os.path.exists(args.retire_file):
        return
    entries = load_json(args.retire_file, [])
    left = []
    for e in entries:
        hb = sh(f"aws s3 cp '{EG}/judge_claims/{e['prefix']}/_hb/{e['after']}' - 2>/dev/null").stdout.strip()
        # a heartbeat only proves the model server is up; the replacement must also have produced verdicts (uploaded
        # every 5 min while it judges), otherwise a worker that crashes in its claim loop would retire a working one
        judging = "verdicts.jsonl" in sh(f"aws s3 ls --recursive '{EG}/judge_out/{e['after']}/'").stdout
        if hb.isdigit() and time.time() - int(hb) < 900 and judging:
            sh(f"source ~/.lf_env >/dev/null 2>&1; kraken jobs stop -p obsidian -j {e['stop']} 2>&1")
            st = job_status(e["stop"])
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "retire", e["stop"], "(replaced by", e["after"] + "):", st,
                  flush=True)
            if st in ("STOPPED", "STOPPING", "FAILED", "SUCCEEDED"):
                continue
        left.append(e)
    if len(left) != len(entries):
        dump_json(args.retire_file, left, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", action="append", required=True, help="judge queue prefix, optionally prefix:nshards (repeatable)")
    ap.add_argument("--repo", default=os.path.join(HOME, "projects", "aime-llm-judge"))
    ap.add_argument("--repo-zma", default=None, help="clean checkout of the zma branch: workers of zma-* prefixes must run its "
                    "judge_vllm.py (ZMA task decoding); the rl checkout would mis-read their tasks as taxonomy verdicts")
    ap.add_argument("--queue", default="o2-ermis-p5e-sonic-int-tas", help="queue for new workers (user 12/8 PST: all experiments go to o2-ermis-p5e-sonic-int-tas)")
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--min-workers", type=int, default=4)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--stale", type=int, default=20, help="minutes without a new claim marker before a task counts as open")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--urgent-prefix", action="append", default=None,
                    help="judge prefixes of urgent experiments (default: qn = N02): their workers are submitted at NORMAL "
                    "priority, all others at LOW (user 12/8: non-urgent LOW, urgent NORMAL)")
    ap.add_argument("--take", type=int, default=8,
                    help="units (task, shard) a worker of a multi-worker queue judges per request pool. The old value 2 fed "
                    "the Kimi server ~27 concurrent N02 requests (13 per unit) where the kimi26dp profile is sized for 160, "
                    "and six open tasks needed six pool rounds with four workers (12/8). Single-worker queues take --nshards")
    ap.add_argument("--retire-file", default=os.path.join(WD, "retire.json"),
                    help="JSON list of {prefix, stop, after}: stop worker job `stop` once worker `after` has a fresh heartbeat")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--resume-file", default=os.path.join(WD, "resume.json"),
                    help="JSON list of PLAN_N trainer runs to keep alive: {run, cond, seed, sched, queue, extra}. When the "
                    "newest job of a run is STOPPED/FAILED (platform idle kill while waiting for the judge) and the run "
                    "has no DONE marker, resubmit <run>-r<k> with RESUME_JOB=<newest job> through rl/kraken/submit_n.sh")
    args = ap.parse_args()
    args.urgent_prefix = args.urgent_prefix or ["qn"]
    os.makedirs(WD, exist_ok=True)
    while True:
        try:
            tick(args)
        except Exception as e:      # noqa: BLE001 - keep watching; the error is in the log
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tick failed:", repr(e), flush=True)
        if args.once:
            break
        time.sleep(args.interval)


def tick(args):
    if True:
        resume_trainers(args)
        retire_workers(args)
        for spec in args.prefix:
            prefix, _, ns = spec.partition(":")
            nshards = int(ns) if ns else args.nshards
            base = "louislzh-aime-jqn" if prefix == "qn" else f"{prefix}-judge"
            state_path = os.path.join(WD, f"{prefix}.workers.json")
            state = load_json(state_path, {"workers": [], "counter": 0})
            alive = []
            for w in state["workers"]:
                st = job_status(w)
                if st in ("RUNNING", "PENDING", "QUEUED", "RESTARTING", "CREATED", "UNKNOWN"):
                    alive.append(w)
            state["workers"] = alive
            opened = open_tasks(prefix, nshards, args.stale)
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), prefix, f"open tasks {len(opened)}", opened[:3],
                  f"live workers {len(alive)}", flush=True)
            want = args.min_workers if prefix == "qn" else 1          # zma queues carry ~20 judgements per round
            if opened and len(alive) < want:
                need = want - len(alive)
                for i in range(need):
                    state["counter"] += 1
                    name = f"{base}-wd{state['counter']}"
                    shard = (state["counter"] - 1) % nshards
                    repo = args.repo_zma if (prefix.startswith("zma-") and args.repo_zma) else args.repo
                    # zma exp02 judgements need the 64k output budget its config asks for
                    maxtok = 65536 if "-e02-" in prefix else 32768
                    prio = "NORMAL" if prefix in args.urgent_prefix else "LOW"
                    take = nshards if want == 1 else args.take
                    cmd = (f"source ~/.lf_env >/dev/null 2>&1; cd '{repo}' && PRIORITY={prio} QUEUE={args.queue} QUEUE_PREFIX={prefix} "
                           f"JUDGE_IN={EG}/judge_in SHARD={shard} NSHARDS={nshards} TAKE={take} IDLE_MIN=60 MAXLEN={maxtok + 32768} "
                           f"MAXTOK={maxtok} THINK=1 bash rl/kraken/submit_judge.sh {name} kimi26dp ''")
                    r = sh(cmd)
                    ok = "Successfully submitted" in r.stdout
                    print("  submit", name, "shard", shard, "OK" if ok else "FAILED: " + (r.stdout + r.stderr)[-300:], flush=True)
                    if ok:
                        state["workers"].append(name)
            dump_json(state_path, state)


if __name__ == "__main__":
    main()
