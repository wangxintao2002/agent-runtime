"""Repeat one archived policy/seed combination without overwriting the original trial."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from runtime.bench_multilang_recorded_16c import (
    run_trial,
)
from runtime.bench_sustained import FAMILIES, engineering_tasks, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--new-recording-dir", type=Path, required=True)
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument("--mode", choices=["baseline_claude_unmanaged", "agentos_claude_managed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", action="store_true", help="Run one fixed example from each family before the timed arm")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = json.loads(args.plan.read_bytes())
    claude = shutil.which("claude")
    if not claude or subprocess.check_output([claude, "--version"],text=True).strip() != plan["claude_version"]:
        raise ValueError("The replay CLI must match the archived trial")
    recorded, _ = engineering_tasks(args.new_recording_dir, recording_dirs=plan.get("recording_dirs"))
    by_id = {row["task_id"]: row for row in recorded}
    unavailable = set(plan["task_ids"]) - by_id.keys()
    if unavailable:
        raise ValueError(f"The plan contains {len(unavailable)} IDs outside the engineering recordings")
    ml = [by_id[tid] for tid in plan["task_ids"]]
    if args.warmup:
        ml = [next(r for r in ml if r["family"] == family) for family in FAMILIES]
    seed = plan["order_seeds"][args.pair-1]
    print(f"BEGIN repeat {args.mode} pair={args.pair} seed={seed} unix={time.time():.0f}",flush=True)
    trial = run_trial(mode=args.mode,rep=args.pair-1,cpus=plan["cpus"],numa_node=plan.get("numa_node",1),
                      ml_tasks=ml,delay_scale=plan["model_wait_scale"],
                      memory_max_gib=plan["memory_gib"],claude_bin=claude,
                      copies=1 if args.warmup else plan["executions_per_arm"]//plan["unique_tasks"],
                      live_slots=None if args.warmup else plan["slots"],order_seed=seed,
                      steady_end_rank=plan.get("steady_end_rank"))
    save(args.output, trial)
    print(f"END repeat {args.mode} pair={args.pair}",flush=True)


if __name__=="__main__":
    main()
