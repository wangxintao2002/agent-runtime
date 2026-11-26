#!/usr/bin/env python3
"""16-Physical-Core Concurrency Ladder Benchmark (1 -> 2 -> 4 -> 8 Concurrent Agents).

Directly proves zero negative optimization at low concurrency (N=1 auto-scales to p=16!)
and strong latency + Peak RAM + PIDs + PSI gains as concurrency scales up to 8 agents,
across 4 real true-parallel ecosystems (C++ ninja, Go test, Node --test, zstd -T0).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP6_DIR = ROOT / "motivation" / "exp6_cross_eco_16c"
for p in (ROOT, EXP6_DIR):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import eco_workloads as ew  # noqa: E402
from runtime.cgroup_manager import parse_cpu_range  # noqa: E402
from runtime.models import ToolRequest  # noqa: E402
from runtime.scheduler import AgentOSRuntime  # noqa: E402


def stage_eco(eco: str, root: Path, count: int) -> tuple[list[Any], str]:
    if eco == "cpp":
        wls = [ew.stage_cpp_ninja_build(root / f"cpp_{i}", n_units=16) for i in range(count)]
        return wls, str(ew.NINJA_BIN)
    if eco == "go":
        wls = [ew.stage_go_test_module(root / f"go_{i}", n_pkgs=16, iters=240000) for i in range(count)]
        # Pre-warm Go stdlib cache cleanly once
        subprocess.run([ew.GO_BIN, "test", "-count=1", "./..."], cwd=wls[0].ws, env=wls[0].env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return wls, f"{ew.GO_BIN} test -count=1 ./..."
    if eco == "node":
        wls = [ew.stage_node_test_suite(root / f"node_{i}", n_files=24, rounds=18000) for i in range(count)]
        return wls, f"{ew.NODE_BIN} --test tests/*.test.mjs"
    if eco == "zstd":
        wls = [ew.stage_zstd_compress(root / f"zstd_{i}", size_mib=32) for i in range(count)]
        argv0, _ = wls[0].build_cmd(None)
        return wls, shlex.join(argv0)
    raise ValueError(f"Unknown eco: {eco}")


def run_cell(eco: str, concurrency: int, managed: bool, cpus: list[int], numa_node: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"ladder_{eco}_c{concurrency}_{'m' if managed else 'b'}_") as td:
        tdp = Path(td)
        wls, cmd = stage_eco(eco, tdp, concurrency)
        for w in wls:
            w.pre_run_clean()
        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=48.0,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            prefix=f"agentos_lad_{eco}_{'m' if managed else 'b'}",
        )
        try:
            rt.telemetry.reset_baseline()
            t0 = time.monotonic()

            def _one(idx: int) -> Any:
                req = ToolRequest(
                    call_id=f"{eco}_{idx}",
                    agent_id=f"agent_{idx}",
                    task_group="code",
                    tool_name="Bash",
                    command=cmd,
                    cwd=wls[idx].ws,
                )
                return rt.run_tool(req)

            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                results = list(ex.map(_one, range(concurrency)))
            makespan_s = time.monotonic() - t0
            tel = rt.telemetry.summary()
            return {
                "eco": eco,
                "concurrency": concurrency,
                "mode": "agentos_adaptive" if managed else "os_unmanaged",
                "ok_all": all(r.ok for r in results),
                "aligned_ps": [r.aligned_parallelism for r in results],
                "makespan_s": round(makespan_s, 3),
                "mean_s": round(statistics.mean(r.total_s for r in results), 3),
                "cpu_s": tel["cpu_s"],
                "cpu_psi_pct": tel["cpu_psi_some_pct"],
                "peak_ram_gib": round(tel["peak_mem_mib"] / 1024.0, 3),
                "peak_pids": tel["peak_pids"],
                "oom_kills": tel["oom_kills"],
            }
        finally:
            rt.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpus", type=str, required=True)
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--ecos", nargs="+", default=["cpp", "go", "node", "zstd"])
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runtime" / "out" / "scaling_ladder_16c")
    args = p.parse_args()

    cpus = parse_cpu_range(args.cpus)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for eco in args.ecos:
        for conc in args.levels:
            for rep in range(args.repeats):
                order = [False, True] if rep % 2 == 0 else [True, False]
                for managed in order:
                    r = run_cell(eco, conc, managed, cpus, args.numa_node)
                    r["rep"] = rep
                    rows.append(r)
                    print(
                        f"[{eco:4s} c={conc} r={rep} {'ADAPT' if managed else 'BASE ':5s}] "
                        f"ok={r['ok_all']} p={r['aligned_ps']} mean={r['mean_s']:.2f}s mk={r['makespan_s']:.2f}s "
                        f"RAM={r['peak_ram_gib']:.2f}G PIDs={r['peak_pids']:4d} PSI={r['cpu_psi_pct']:5.1f}%",
                        flush=True,
                    )

    # Aggregate mean by (eco, concurrency, mode)
    agg: dict[str, dict[str, Any]] = {}
    for eco in args.ecos:
        for conc in args.levels:
            key = f"{eco}_c{conc}"
            agg[key] = {}
            for mode in ("os_unmanaged", "agentos_adaptive"):
                sub = [r for r in rows if r["eco"] == eco and r["concurrency"] == conc and r["mode"] == mode]
                agg[key][mode] = {
                    "ok_all": all(x["ok_all"] for x in sub),
                    "aligned_ps_sample": sub[-1]["aligned_ps"],
                    "makespan_s": round(statistics.mean(x["makespan_s"] for x in sub), 3),
                    "mean_s": round(statistics.mean(x["mean_s"] for x in sub), 3),
                    "cpu_s": round(statistics.mean(x["cpu_s"] for x in sub), 2),
                    "cpu_psi_pct": round(statistics.mean(x["cpu_psi_pct"] for x in sub), 2),
                    "peak_ram_gib": round(statistics.mean(x["peak_ram_gib"] for x in sub), 3),
                    "peak_pids": round(statistics.mean(x["peak_pids"] for x in sub), 1),
                }

    out_path = args.out_dir / "ladder_summary.json"
    out_path.write_text(json.dumps({"cpus": cpus, "aggregate": agg, "trials": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
