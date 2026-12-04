"""Run crossover pairs only after matched idle checks and identical CLI/tool warmups."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from motivation.sustained96.environment import comparable, quiet, snapshot, window
from motivation.sustained96.summarize import LINUX, summarize
from runtime.bench_sustained import save


def sample(cpus, log, phase):
    point = snapshot(cpus)
    print(json.dumps(dict(phase=phase,**point)),file=log,flush=True)
    return point


def idle_window(cpus, log, phase):
    points = [sample(cpus,log,phase)]
    while points[-1]["unix"]-points[0]["unix"] < 60:
        time.sleep(5)
        points.append(sample(cpus,log,phase))
    state = window(points)
    state["at"] = points[-1]["unix"]
    return state


def wait_for_idle(cpus, log, phase, reference=None):
    """Return None if the host is repeatedly quiet in a new, unmatched state."""
    unmatched = 0
    while True:
        state = idle_window(cpus,log,phase)
        print(f"{phase}: {json.dumps(state)}",flush=True)
        if quiet(state):
            if reference is None or comparable(state,reference):
                return state
            unmatched += 1
            if unmatched == 3:
                return None
        else:
            unmatched = 0


def observe(command, cpus, log, phase):
    points = [sample(cpus,log,phase)]
    with subprocess.Popen(command) as proc:
        while proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            points.append(sample(cpus,log,phase))
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode,command)
    return points


def interference(points, initial):
    """Use host counters; exclude the workload's anonymous pages and CPU time."""
    outside = [p["outside_anon_gib"] for p in points]
    # Only compare CPU counters from the same continuously populated domain.
    busy = []
    for a,b in zip(points,points[1:]):
        if not a["groups"] or a["groups"]!=b["groups"]: continue
        dt = b["unix"]-a["unix"]
        if dt<1: continue
        busy.append(max(0,((b["host_cpu_s"]-a["host_cpu_s"])-(b["group_cpu_s"]-a["group_cpu_s"]))/dt))
    spikes = [abs(x-initial["external_anon_gib"])>16 for x in outside]
    cpu_spikes = [x>2.0 for x in busy]
    def persists(flags):
        return any(all(flags[i:i+6]) for i in range(len(flags)-5))
    return dict(outside_anon_median_gib=statistics.median(outside),outside_cpu_mean_cores=statistics.mean(busy) if busy else None,
                sustained_external_memory_shift=persists(spikes),sustained_external_cpu_load=persists(cpu_spikes))


def run_pair(args, plan, pair, attempt, log):
    cpus = plan["cpus"]
    ref = None
    results = []
    d = args.folder / f"pair-{pair}-attempt-{attempt}"
    d.mkdir()
    for mode in plan["arm_order"][pair-1]:
        label = f"p{pair}.a{attempt}.{mode}"
        warm_state=wait_for_idle(cpus,log,label+".before_warmup")
        common=[sys.executable,"-u","-m","motivation.sustained96.repeat_arm","--plan",str(args.folder/"plan.json"),
                "--new-recording-dir",str(args.recording),"--pair",str(pair)]
        observe(common+["--mode",LINUX,"--warmup","--output",str(d/f"{mode}-warmup.json")],cpus,log,label+".warmup")
        warm = json.loads((d/f"{mode}-warmup.json").read_bytes())
        if warm["failed_claude_agents"]:
            save(d/"rejected.json",dict(reason="fixed warmup CLI failed",arm=mode,initial=warm_state))
            return False
        pre=wait_for_idle(cpus,log,label+".before_measure",ref)
        if pre is None:
            save(d/"rejected.json",dict(reason="preflight environments did not match",arm=mode))
            return False
        save(d/f"{mode}-preflight.json",pre)
        if ref is None: ref=pre
        raw=d/f"pair-{pair}-{mode}.json"
        points=observe(common+["--mode",mode,"--output",str(raw)],cpus,log,label+".trial")
        diagnostics=interference(points,pre)
        save(d/f"{mode}-background.json",diagnostics)
        if diagnostics["sustained_external_memory_shift"] or diagnostics["sustained_external_cpu_load"]:
            save(d/"rejected.json",dict(reason="background changed during measured arm",arm=mode,**diagnostics))
            return False
        # Wait equally for teardown writeback, then measure a fixed, workload-free disk window.
        time.sleep(20)
        post = idle_window(cpus,log,label+".after_measure")
        save(d/f"{mode}-postflight.json",post)
        if not quiet(post) or not comparable(post,pre):
            save(d/"rejected.json",dict(reason="idle environment after trial differed",arm=mode,post=post))
            return False
        results.append((raw,diagnostics))
    a,b = [r[1] for r in results]
    if abs(a["outside_anon_median_gib"]-b["outside_anon_median_gib"])>12 or abs(a["outside_cpu_mean_cores"]-b["outside_cpu_mean_cores"])>0.75:
        save(d/"rejected.json",dict(reason="background differed between measured arms",first=a,second=b))
        return False
    # Keep all attempted arms. Publish the pair only after it passes the environment checks.
    for raw,_ in results:
        shutil.copyfile(raw,args.folder/raw.name)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","recording"):
        parser.add_argument("--"+name,required=True,type=Path)
    args=parser.parse_args()
    plan=json.loads((args.folder/"plan.json").read_bytes())
    with (args.folder/"environment.jsonl").open("a",buffering=1) as log:
        for pair in range(1,plan["pairs"]+1):
            attempt=max((int(p.name.rsplit("-",1)[1]) for p in args.folder.glob(f"pair-{pair}-attempt-*")),default=0)+1
            while not run_pair(args,plan,pair,attempt,log):
                print(f"Pair {pair} attempt {attempt} retained as environmentally unmatched",flush=True)
                attempt+=1
    summarize(args.folder)


if __name__=="__main__":
    main()
