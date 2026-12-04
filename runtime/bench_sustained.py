"""Compare Linux and AgentOS on five recorded engineering workloads at 96-way concurrency."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from runtime.bench_multilang_recorded_16c import DEFAULT_RECORDING_DIR, load_recorded_multilang_tasks
from runtime.cgroup_manager import parse_cpu_range

FAMILIES = ("cpp", "go", "rust", "node", "devops")
DEFAULT_CPUS = "0-1,3,5-7,9-10,12-16,19-21"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def engineering_tasks(new_recording_dir=None, recording_dirs=None):
    sources = [Path(p) for p in recording_dirs] if recording_dirs else [DEFAULT_RECORDING_DIR, Path(new_recording_dir)]
    tasks = []
    n_new = 0
    for idx, src_dir in enumerate(sources):
        loaded = load_recorded_multilang_tasks(src_dir)
        counts = Counter(t["family"] for t in loaded)
        if set(counts) != set(FAMILIES) or len(set(counts.values())) != 1:
            raise ValueError(f"Expected equal representation of the five engineering families, got {counts}")
        if idx > 0 or recording_dirs is not None:
            loaded = sorted(loaded, key=lambda t: (FAMILIES.index(t["family"]), t["task_id"]))
        tasks.extend(loaded)
        if idx == len(sources) - 1:
            n_new = len(loaded)
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique across all recordings")
    return tasks, n_new


def main():
    from motivation.sustained96.memory_ready import run_plan
    from motivation.sustained96.summarize import LINUX, MANAGED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-recording-dir", type=Path, default=None)
    parser.add_argument(
        "--recording-dirs",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit list of engineering recording dirs (e.g. a standalone 120-task held-out dataset)",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpus", default=DEFAULT_CPUS)
    parser.add_argument("--numa-node", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    if not args.recording_dirs and args.new_recording_dir is None:
        parser.error("Provide --new-recording-dir or --recording-dirs")
    cpus = parse_cpu_range(args.cpus)
    if len(set(cpus)) != 16 or len(cpus) != 16 or args.pairs < 1:
        parser.error("Select 16 distinct CPUs and at least one pair")
    rec_dirs = [p.resolve() for p in args.recording_dirs] if args.recording_dirs else None
    tasks, n_new = engineering_tasks(args.new_recording_dir, recording_dirs=rec_dirs)
    slots = 96
    copies = 3
    if len(tasks) <= slots:
        parser.error("Need more distinct tasks than live slots for sustained refill")
    plan = dict(task_ids=[t["task_id"] for t in tasks],
                family_counts=dict(Counter(t["family"] for t in tasks)), new_recorded=n_new,
                recording_dirs=[str(p) for p in rec_dirs] if rec_dirs else None,
                unique_tasks=len(tasks), executions_per_arm=len(tasks)*copies, slots=slots,
                steady_end_rank=240, cpus=cpus, numa_node=args.numa_node, memory_gib=96,
                minimum_node_headroom_gib=32, model_wait_scale=1,
                measured_window="after completion 96 through completion 240",
                pairs=args.pairs, order_seeds=[97135+i for i in range(args.pairs)],
                arm_order=[[MANAGED, LINUX] if i%2 == 0 else [LINUX, MANAGED] for i in range(args.pairs)],
                claude_version=subprocess.check_output(["claude", "--version"], text=True).strip())
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        raise FileExistsError(plan_path)
    save(plan_path, plan)
    run_plan(args.out, args.new_recording_dir or rec_dirs[0])


if __name__ == "__main__":
    main()
