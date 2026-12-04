"""Run crossover arms on one NUMA node, gated only by its available memory."""
import argparse
import json
import subprocess
import sys
import time

from pathlib import Path
from motivation.sustained96.environment import snapshot
from motivation.sustained96.summarize import summarize
from runtime.bench_sustained import save


def run_plan(folder, recording):
    plan=json.loads((folder/"plan.json").read_bytes())
    with (folder/"environment.jsonl").open("a",buffering=1) as log:
        for pair,policies in enumerate(plan["arm_order"],1):
            for mode in policies:
                label=f"pair-{pair}-{mode}"
                raw=folder/(label+".json")
                if raw.exists():
                    raise FileExistsError(raw)
                def record(phase):
                    point=snapshot(plan["cpus"],plan["numa_node"])
                    print(json.dumps(dict(phase=label+"."+phase,**point)),file=log)
                    return point
                initial=record("before")
                while initial["headroom_gib"] < plan["minimum_node_headroom_gib"]:
                    print(f"{label}: waiting for memory, {initial['headroom_gib']:.1f} GiB available",flush=True)
                    time.sleep(10)
                    initial=record("before")
                save(folder/(label+"-preflight.json"),initial)
                cmd=[sys.executable,"-u","-m","motivation.sustained96.repeat_arm","--plan",str(folder/"plan.json"),
                     "--new-recording-dir",str(recording),"--pair",str(pair),
                     "--mode",mode,"--output",str(raw)]
                with subprocess.Popen(cmd) as proc:
                    while proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        record("run")
                    if proc.returncode:
                        raise subprocess.CalledProcessError(proc.returncode,cmd)
    summarize(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    args = parser.parse_args()
    run_plan(args.folder, args.recording)
