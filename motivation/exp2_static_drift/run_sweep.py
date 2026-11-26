#!/usr/bin/env python3
"""Formal Experiment 2 Sweep: 12-core heterogeneous contention & static allocation drift.

Runs pre-registered heterogeneous regimes (different QA / BCB / SWE task mixes under the same
12-physical-core budget and paced arrival process) across OS sharing, global fixed tool
concurrency cap, and disjoint static cgroup v2 cpuset partitions, with randomized repeat order.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import threading
import time
from typing import Any

from cgroup_pool import CgroupDomain, FAMILIES, TrialTelemetry
from retrieval_pool import ManagedRetrievalPool
from trace_runner import TaskSpec, execute_agent_task, extract_task_spec, stage_workspace


DEFAULT_QA_PYTHON = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/.venv/bin/python")
DEFAULT_QA_DATA = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/data/wiki100k-hotpot128-20261019-v1")

BUDGET_CPUS: dict[int, list[int]] = {
    6: list(range(40, 46)),   # 6 distinct physical cores on Socket 1, NUMA node 1 (aligns with Resource Dynamics 6-core setup)
    12: list(range(40, 52)),  # 12 distinct physical cores on Socket 1, NUMA node 1
}

# Pre-registered static policies (zero post-hoc tuning)
POLICY_CATALOG: dict[str, dict[str, Any]] = {
    # --- 6-core budget policies ---
    "shared_6": {
        "label": "OS共享(6核)",
        "kind": "shared",
        "budget": 6,
        "allocation": None,
        "global_tool_cap": None,
    },
    "shared_6_cap3": {
        "label": "共享+全局限并发K=3",
        "kind": "fixed_cap",
        "budget": 6,
        "allocation": None,
        "global_tool_cap": 3,
    },
    "shared_6_cap4": {
        "label": "共享+全局限并发K=4",
        "kind": "fixed_cap",
        "budget": 6,
        "allocation": None,
        "global_tool_cap": 4,
    },
    "shared_6_cap6": {
        "label": "共享+全局限并发K=6",
        "kind": "fixed_cap",
        "budget": 6,
        "allocation": None,
        "global_tool_cap": 6,
    },
    "equal_2_2_2": {
        "label": "静态均分(2:2:2)",
        "kind": "static_partition",
        "budget": 6,
        "allocation": {"qa": 2, "bcb": 2, "swe": 2},
        "global_tool_cap": None,
    },
    "qa_heavy_4_1_1": {
        "label": "偏检索静态(4:1:1)",
        "kind": "static_partition",
        "budget": 6,
        "allocation": {"qa": 4, "bcb": 1, "swe": 1},
        "global_tool_cap": None,
    },
    "bcb_heavy_1_4_1": {
        "label": "偏代码生成静态(1:4:1)",
        "kind": "static_partition",
        "budget": 6,
        "allocation": {"qa": 1, "bcb": 4, "swe": 1},
        "global_tool_cap": None,
    },
    "swe_heavy_1_1_4": {
        "label": "偏代码修复静态(1:1:4)",
        "kind": "static_partition",
        "budget": 6,
        "allocation": {"qa": 1, "bcb": 1, "swe": 4},
        "global_tool_cap": None,
    },
    "code_heavy_1_3_2": {
        "label": "偏双代码静态(1:3:2)",
        "kind": "static_partition",
        "budget": 6,
        "allocation": {"qa": 1, "bcb": 3, "swe": 2},
        "global_tool_cap": None,
    },
    # --- 12-core budget policies ---
    "shared_12": {
        "label": "OS共享(12核)",
        "kind": "shared",
        "budget": 12,
        "allocation": None,
        "global_tool_cap": None,
    },
    "shared_12_cap4": {
        "label": "共享+全局限并发K=4",
        "kind": "fixed_cap",
        "budget": 12,
        "allocation": None,
        "global_tool_cap": 4,
    },
    "equal_4_4_4": {
        "label": "静态均分(4:4:4)",
        "kind": "static_partition",
        "budget": 12,
        "allocation": {"qa": 4, "bcb": 4, "swe": 4},
        "global_tool_cap": None,
    },
    "qa_heavy_8_2_2": {
        "label": "偏检索静态(8:2:2)",
        "kind": "static_partition",
        "budget": 12,
        "allocation": {"qa": 8, "bcb": 2, "swe": 2},
        "global_tool_cap": None,
    },
    "bcb_heavy_2_8_2": {
        "label": "偏代码生成静态(2:8:2)",
        "kind": "static_partition",
        "budget": 12,
        "allocation": {"qa": 2, "bcb": 8, "swe": 2},
        "global_tool_cap": None,
    },
    "swe_heavy_2_2_8": {
        "label": "偏代码修复静态(2:2:8)",
        "kind": "static_partition",
        "budget": 12,
        "allocation": {"qa": 2, "bcb": 2, "swe": 8},
        "global_tool_cap": None,
    },
    "code_heavy_2_5_5": {
        "label": "偏双代码静态(2:5:5)",
        "kind": "static_partition",
        "budget": 12,
        "allocation": {"qa": 2, "bcb": 5, "swe": 5},
        "global_tool_cap": None,
    },
}

DEFAULT_POLICIES_BY_BUDGET: dict[int, list[str]] = {
    6: [
        "shared_6",
        "shared_6_cap4",
        "equal_2_2_2",
        "qa_heavy_4_1_1",
        "code_heavy_1_3_2",
    ],
    12: [
        "shared_12",
        "shared_12_cap4",
        "equal_4_4_4",
        "qa_heavy_8_2_2",
        "code_heavy_2_5_5",
    ],
}

# Pre-registered heterogeneous regimes (same total task count=40, shifting family mix)
REGIME_CATALOG: dict[str, dict[str, Any]] = {
    "qa_dominant": {
        "label": "检索主导 (70% QA / 15% BCB / 15% SWE)",
        "counts": {"qa": 28, "bcb": 6, "swe": 6},
    },
    "balanced": {
        "label": "均衡混合 (35% QA / 35% BCB / 30% SWE)",
        "counts": {"qa": 14, "bcb": 14, "swe": 12},
    },
    "code_dominant": {
        "label": "代码主导 (5% QA / 60% BCB / 35% SWE)",
        "counts": {"qa": 2, "bcb": 24, "swe": 14},
    },
}


def build_regime_schedule(
    regime_name: str,
    qualified_by_fam: dict[str, list[dict[str, Any]]],
    arrival_span_s: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Build deterministic paced arrival sequence of distinct tasks for one regime."""
    counts = REGIME_CATALOG[regime_name]["counts"]
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for fam in FAMILIES:
        need = counts[fam]
        avail = sorted(qualified_by_fam[fam], key=lambda x: x["instance_id"])
        if len(avail) < need:
            raise ValueError(f"Regime {regime_name} needs {need} {fam} tasks, only {len(avail)} qualified")
        pool = list(avail)
        rng.shuffle(pool)
        for entry in pool[:need]:
            items.append({"family": fam, "instance_id": entry["instance_id"], "source": entry["source"]})
    # Interleave families deterministically and assign smooth jittered arrivals over [0, arrival_span_s]
    rng.shuffle(items)
    n = len(items)
    # Stratified exponential/uniform jitter over [0, arrival_span_s] so every repeat gets identical realistic pacing
    times = sorted(rng.uniform(0.0, arrival_span_s) for _ in range(n))
    if times:
        t_min = times[0]
        times = [t - t_min for t in times]
    schedule = []
    for idx, (item, arr_t) in enumerate(zip(items, times)):
        schedule.append({
            "slot": idx,
            "arrival_s": round(arr_t, 4),
            **item,
        })
    return schedule


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def run_one_trial(
    trial_id: str,
    regime_name: str,
    policy_name: str,
    rep: int,
    schedule: list[dict[str, Any]],
    specs_by_id: dict[str, TaskSpec],
    domain: CgroupDomain,
    pool: ManagedRetrievalPool,
    trial_dir: Path,
    delay_scale: float,
    tool_timeout_s: float,
) -> dict[str, Any]:
    trial_dir.mkdir(parents=True, exist_ok=False)
    policy = POLICY_CATALOG[policy_name]
    mapping = domain.apply_allocation(policy["allocation"])
    pool.check_alive()

    # Pre-stage all isolated workspaces BEFORE starting the trial clock
    ws_root = trial_dir / "workspaces"
    ws_root.mkdir()
    staged: list[tuple[dict[str, Any], TaskSpec, Path, dict[str, str]]] = []
    stage_t0 = time.monotonic()
    for item in schedule:
        spec = specs_by_id[item["instance_id"]]
        wdir = ws_root / f"{item['slot']:02d}-{spec.family}-{spec.instance_id.replace('/', '_')}"
        ws, _, env = stage_workspace(spec, wdir, pool.url)
        staged.append((item, spec, ws, env))
    stage_s = time.monotonic() - stage_t0

    sem = threading.Semaphore(policy["global_tool_cap"]) if policy["global_tool_cap"] else None
    pool.reset_trial_telemetry()
    telemetry = TrialTelemetry(domain, mapping, trial_dir / "resources.jsonl", interval_s=0.05)

    trial_results: list[dict[str, Any]] = []
    try:
        telemetry.start()
        trial_t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(staged)) as ex:
            futs = [
                ex.submit(
                    execute_agent_task,
                    spec,
                    ws,
                    env,
                    domain.groups[spec.family],
                    float(item["arrival_s"]),
                    trial_t0,
                    delay_scale,
                    sem,
                    tool_timeout_s,
                )
                for item, spec, ws, env in staged
            ]
            for fut in futs:
                trial_results.append(fut.result())
        makespan_s = time.monotonic() - trial_t0
        cgroup_summary = telemetry.stop()
        retrieval_reqs = pool.drain_trial_telemetry()
    finally:
        # Reclaim per-trial workspaces immediately to keep disk usage minimal
        shutil.rmtree(ws_root, ignore_errors=True)

    # Write per-task & retrieval request logs
    (trial_dir / "tasks.json").write_text(json.dumps(trial_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (trial_dir / "retrieval-requests.json").write_text(json.dumps(retrieval_reqs, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compute trial aggregate metrics (keeping every failed/timed-out task visible)
    ok_tasks = sum(1 for r in trial_results if r["ok"])
    timed_out_calls = sum(r["timed_out_calls"] for r in trial_results)
    resp_all = [r["response_s"] for r in trial_results]
    tool_all = [r["tool_total_s"] for r in trial_results]
    queue_all = [r["tool_queue_s"] for r in trial_results]
    exec_all = [r["tool_exec_s"] for r in trial_results]

    by_family: dict[str, Any] = {}
    for fam in FAMILIES:
        sub = [r for r in trial_results if r["family"] == fam]
        if not sub:
            continue
        r_vals = [r["response_s"] for r in sub]
        t_vals = [r["tool_total_s"] for r in sub]
        q_vals = [r["tool_queue_s"] for r in sub]
        e_vals = [r["tool_exec_s"] for r in sub]
        by_family[fam] = {
            "count": len(sub),
            "ok_count": sum(1 for r in sub if r["ok"]),
            "mean_response_s": sum(r_vals) / len(r_vals),
            "p50_response_s": percentile(r_vals, 0.50),
            "p95_response_s": percentile(r_vals, 0.95),
            "mean_tool_total_s": sum(t_vals) / len(t_vals),
            "p95_tool_total_s": percentile(t_vals, 0.95),
            "mean_tool_queue_s": sum(q_vals) / len(q_vals),
            "mean_tool_exec_s": sum(e_vals) / len(e_vals),
        }

    ret_lats = [r["latency_s"] for r in retrieval_reqs if r["status"] == 200]
    ret_errs = sum(1 for r in retrieval_reqs if r["status"] != 200)

    valid = (
        ok_tasks == len(trial_results)
        and timed_out_calls == 0
        and ret_errs == 0
        and not cgroup_summary["errors"]
        and not cgroup_summary["affinity_escapes"]
        and cgroup_summary["root"]["oom_kills"] == 0
    )

    result = {
        "trial_id": trial_id,
        "regime": regime_name,
        "policy": policy_name,
        "policy_kind": policy["kind"],
        "allocation": policy["allocation"],
        "global_tool_cap": policy["global_tool_cap"],
        "rep": rep,
        "delay_scale": delay_scale,
        "stage_s": stage_s,
        "makespan_s": makespan_s,
        "total_tasks": len(trial_results),
        "ok_tasks": ok_tasks,
        "timed_out_calls": timed_out_calls,
        "valid": valid,
        "overall": {
            "mean_response_s": sum(resp_all) / len(resp_all),
            "p50_response_s": percentile(resp_all, 0.50),
            "p95_response_s": percentile(resp_all, 0.95),
            "mean_tool_total_s": sum(tool_all) / len(tool_all),
            "p50_tool_total_s": percentile(tool_all, 0.50),
            "p95_tool_total_s": percentile(tool_all, 0.95),
            "mean_tool_queue_s": sum(queue_all) / len(queue_all),
            "mean_tool_exec_s": sum(exec_all) / len(exec_all),
        },
        "by_family": by_family,
        "retrieval_service": {
            "total_requests": len(retrieval_reqs),
            "error_requests": ret_errs,
            "mean_latency_s": (sum(ret_lats) / len(ret_lats)) if ret_lats else None,
            "p50_latency_s": percentile(ret_lats, 0.50),
            "p95_latency_s": percentile(ret_lats, 0.95),
            "max_latency_s": max(ret_lats) if ret_lats else None,
        },
        "cgroup": cgroup_summary,
    }
    (trial_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qualification", type=Path, required=True, help="Path to qualified-pool.json")
    p.add_argument("--out", type=Path, required=True, help="Output directory (must not exist)")
    p.add_argument("--budget-cores", type=int, choices=[6, 12], default=6, help="Total physical CPU cores")
    p.add_argument("--regimes", default="qa_dominant,balanced,code_dominant")
    p.add_argument("--policies", default="", help="Comma-separated policies (defaults to budget-matched set)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--arrival-span-s", type=float, default=8.0, help="Arrival window span (s) for 40-task cohort")
    p.add_argument("--max-wall-s", type=float, default=75.0, help="Pre-registered recorded task wall-time ceiling")
    p.add_argument("--delay-scale", type=float, default=1.0, help="Recorded LLM think-time multiplier (1.0 for perf)")
    p.add_argument("--tool-timeout-s", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--qa-python", type=Path, default=DEFAULT_QA_PYTHON)
    p.add_argument("--qa-data", type=Path, default=DEFAULT_QA_DATA)
    p.add_argument("--retrieval-workers", type=int, default=4)
    args = p.parse_args()

    if args.delay_scale <= 0:
        p.error("Performance sweep must use delay_scale > 0 (zero-delay is qualification only)")

    total_cpus = BUDGET_CPUS[args.budget_cores]
    qual = json.loads(args.qualification.read_text(encoding="utf-8"))
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    policies = (
        [x.strip() for x in args.policies.split(",") if x.strip()]
        if args.policies.strip()
        else list(DEFAULT_POLICIES_BY_BUDGET[args.budget_cores])
    )
    for r in regimes:
        if r not in REGIME_CATALOG:
            p.error(f"Unknown regime: {r}")
    for pol in policies:
        if pol not in POLICY_CATALOG:
            p.error(f"Unknown policy: {pol}")
        if POLICY_CATALOG[pol]["budget"] != args.budget_cores:
            p.error(f"Policy {pol} requires {POLICY_CATALOG[pol]['budget']} cores, got --budget-cores {args.budget_cores}")

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)

    # Freeze schedules & randomized trial order BEFORE starting any measurement
    filtered_qual = {
        fam: [e for e in qual["qualified"][fam] if float(e.get("recorded_wall_s", 0.0)) <= args.max_wall_s]
        for fam in FAMILIES
    }
    schedules = {
        r: build_regime_schedule(r, filtered_qual, args.arrival_span_s, args.seed + idx * 101)
        for idx, r in enumerate(regimes)
    }
    plan_items: list[dict[str, Any]] = []
    rng = random.Random(args.seed + 999)
    for rep in range(1, args.repeats + 1):
        block = [{"regime": r, "policy": pol, "rep": rep} for r in regimes for pol in policies]
        rng.shuffle(block)
        plan_items.extend(block)

    # Preload TaskSpec for every unique task in the frozen schedules
    specs_by_id: dict[str, TaskSpec] = {}
    for sched in schedules.values():
        for item in sched:
            iid = item["instance_id"]
            if iid not in specs_by_id:
                specs_by_id[iid] = extract_task_spec(item, str(args.qa_python))

    here = Path(__file__).resolve().parent
    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "cpus": total_cpus,
        "numa_node": 1,
        "memory_max_gib": 64,
        "swap_max": 0,
        "qualification_sha256": hashlib.sha256(args.qualification.read_bytes()).hexdigest(),
        "source_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(here.glob("*.py"))},
        "regimes": {r: REGIME_CATALOG[r] for r in regimes},
        "policies": {pol: POLICY_CATALOG[pol] for pol in policies},
        "schedules": schedules,
        "trials": plan_items,
    }
    (args.out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = {
        "phase": "starting",
        "total_trials": len(plan_items),
        "completed": 0,
        "valid": 0,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    domain = CgroupDomain.create(total_cpus=total_cpus, numa_node=1, memory_max_gib=64, prefix="exp2_sweep")
    pool: ManagedRetrievalPool | None = None
    try:
        domain.apply_allocation(None)
        pool = ManagedRetrievalPool(
            qa_cgroup=domain.groups["qa"],
            qa_python=args.qa_python,
            qa_data=args.qa_data,
            out_dir=args.out / "retrieval-service",
            num_workers=args.retrieval_workers,
        )
        print(f"Starting {args.retrieval_workers}-worker retrieval service in QA cgroup...", flush=True)
        pool.start()
        print(f"Retrieval service ready at {pool.url}; executing {len(plan_items)} trials.", flush=True)

        results_path = args.out / "results.jsonl"
        for i, item in enumerate(plan_items, 1):
            tid = f"{i:03d}-{item['regime']}-{item['policy']}-r{item['rep']}"
            status.update({"phase": "running", "current": tid, "updated_utc": datetime.now(timezone.utc).isoformat()})
            (args.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

            res = run_one_trial(
                trial_id=tid,
                regime_name=item["regime"],
                policy_name=item["policy"],
                rep=item["rep"],
                schedule=schedules[item["regime"]],
                specs_by_id=specs_by_id,
                domain=domain,
                pool=pool,
                trial_dir=args.out / "trials" / tid,
                delay_scale=args.delay_scale,
                tool_timeout_s=args.tool_timeout_s,
            )
            with results_path.open("a", encoding="utf-8") as rf:
                rf.write(json.dumps(res, ensure_ascii=False) + "\n")

            status["completed"] = i
            status["valid"] += int(res["valid"])
            status["last"] = tid
            status["updated_utc"] = datetime.now(timezone.utc).isoformat()
            (args.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

            ov = res["overall"]
            bf = res["by_family"]
            print(
                f"[{i:02d}/{len(plan_items)}] {tid:36s} | valid={str(res['valid']):5s} "
                f"resp={ov['mean_response_s']:5.1f}s(p95={ov['p95_response_s']:5.1f}s) "
                f"tool={ov['mean_tool_total_s']:5.2f}s "
                f"[QA={bf['qa']['mean_tool_total_s']:5.2f}s BCB={bf['bcb']['mean_tool_total_s']:5.2f}s SWE={bf['swe']['mean_tool_total_s']:5.2f}s] "
                f"cpu={res['cgroup']['root']['mean_cores']:4.1f}c",
                flush=True,
            )

        status["phase"] = "complete"
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as exc:
        status["phase"] = "stopped"
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if pool is not None:
            pool.stop()
        domain.close()
        status["cleaned"] = True
        (args.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
