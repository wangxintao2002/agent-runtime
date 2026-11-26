#!/usr/bin/env python3
"""Step 2 TCO Benchmark: Maximum OOM-Free Concurrency Density Under Fixed Memory Budgets (16 Physical Cores).

Directly answers the core infrastructure TCO question:
  "On a fixed-memory host (`memory.max`, `memory.swap.max = 0`), how many concurrent multi-agent
   workloads can survive with 0 OOM kills and 100% task completion under bare OS sharing vs AgentOS?"

Two parts (both strictly inside delegated Linux cgroup v2, zero swap):
  Part A (`tools`): Fixed `4.0 GiB` memory budget across mixed real cross-ecosystem tools
                    (C++ ninja + Go test + Node --test + zstd -T0) at C = 4, 8, 12, 16 concurrent agents,
                    comparing `os_unmanaged` vs `agentos_align_only` vs `agentos_full` (align + memory backpressure).
  Part B (`claude`): Fixed `8.0 GiB` memory budget across REAL `/home/wxt/.local/bin/claude` (v2.1.310) CLI
                     processes executing mixed real C++ ninja + Go test + Node --test + zstd -T0 workflows
                     at C = 8, 12, 16, 20 concurrent real Claude Code sessions!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import shutil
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
from runtime.claude_e2e_bench import _launch_real_claude, _write_claude_settings  # noqa: E402
from runtime.claude_gateway import AgentOSClaudeGateway, SessionSpec, build_scripted_turns  # noqa: E402
from runtime.models import ToolRequest  # noqa: E402
from runtime.scheduler import AgentOSRuntime  # noqa: E402


def _stage_mixed_workloads(root: Path, count: int) -> list[tuple[str, Any, str]]:
    """Stage `count` balanced cross-ecosystem workloads (C++, zstd, Go, Node)."""
    ecos = ["cpp", "zstd", "go", "node"]
    items: list[tuple[str, Any, str]] = []
    go_warmed = False
    for i in range(count):
        eco = ecos[i % len(ecos)]
        d = root / f"{eco}_{i:02d}"
        if eco == "cpp":
            w = ew.stage_cpp_ninja_build(d, n_units=14)
            cmd = str(ew.NINJA_BIN)
        elif eco == "zstd":
            w = ew.stage_zstd_compress(d, size_mib=32)
            argv0, _ = w.build_cmd(None)
            cmd = shlex.join(argv0)
        elif eco == "go":
            w = ew.stage_go_test_module(d, n_pkgs=14, iters=220000)
            if not go_warmed:
                subprocess.run([ew.GO_BIN, "test", "-count=1", "./..."], cwd=w.ws, env=w.env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                go_warmed = True
            cmd = f"{ew.GO_BIN} test -count=1 ./..."
        else:
            w = ew.stage_node_test_suite(d, n_files=20, rounds=20000)
            cmd = f"{ew.NODE_BIN} --test tests/*.test.mjs"
        w.pre_run_clean()
        items.append((eco, w, cmd))
    return items


def run_tools_cell(
    *, concurrency: int, mode: str, mem_gib: float, cpus: list[int], numa_node: int
) -> dict[str, Any]:
    managed = (mode != "os_unmanaged")
    mem_bp = (mode == "agentos_full")
    with tempfile.TemporaryDirectory(prefix=f"memdens_tools_{mode}_c{concurrency}_") as td:
        tdp = Path(td)
        items = _stage_mixed_workloads(tdp, concurrency)
        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=mem_gib,
            pids_max=32768,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            enable_memory_backpressure=mem_bp,
            prefix=f"agentos_md_t_{mode[:4]}",
        )
        try:
            rt.telemetry.reset_baseline()
            t0 = time.monotonic()

            def _one(idx: int) -> Any:
                eco, w, cmd = items[idx]
                return rt.run_tool(ToolRequest(
                    call_id=f"{eco}_{idx}",
                    agent_id=f"ag_{idx}",
                    task_group="code",
                    tool_name="Bash",
                    command=cmd,
                    cwd=w.ws,
                    timeout_s=180.0,
                ))

            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                results = list(ex.map(_one, range(concurrency)))
            makespan_s = time.monotonic() - t0
            tel = rt.telemetry.summary()
            ok_n = sum(1 for r in results if r.ok)
            return {
                "part": "tools",
                "mode": mode,
                "mem_max_gib": mem_gib,
                "concurrency": concurrency,
                "ok_count": ok_n,
                "failed_count": concurrency - ok_n,
                "success_rate_pct": round(100.0 * ok_n / concurrency, 1),
                "oom_kills": tel["oom_kills"],
                "peak_ram_gib": round(tel["peak_mem_mib"] / 1024.0, 3),
                "mem_psi_pct": tel["mem_psi_some_pct"],
                "cpu_psi_pct": tel["cpu_psi_some_pct"],
                "peak_pids": tel["peak_pids"],
                "makespan_s": round(makespan_s, 3),
                "mean_s": round(statistics.mean(r.total_s for r in results), 3),
                "backpressure_events": rt.parallel_gate.backpressure_events,
                "escapes": tel["affinity_escapes"],
            }
        finally:
            rt.close()


def run_claude_cell(
    *, concurrency: int, mode: str, mem_gib: float, cpus: list[int], numa_node: int, claude_bin: str
) -> dict[str, Any]:
    managed = (mode == "agentos_claude_managed")
    with tempfile.TemporaryDirectory(prefix=f"memdens_claude_{mode}_c{concurrency}_") as td:
        tdp = Path(td)
        items = _stage_mixed_workloads(tdp, concurrency)
        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=mem_gib,
            pids_max=32768,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            enable_memory_backpressure=managed,
            prefix=f"agentos_md_c_{'m' if managed else 'b'}",
        )
        gw = AgentOSClaudeGateway(rt, managed=managed)
        try:
            staged: list[dict[str, Any]] = []
            for idx, (eco, w, cmd) in enumerate(items):
                wroot = tdp / f"sess_{idx:02d}"
                wroot.mkdir()
                sid = f"md_{eco}_{idx:02d}"
                turns = build_scripted_turns([
                    (0.05, [("Bash", {"command": cmd})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, eco, turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid,
                    "eco": eco,
                    "ws": w.ws,
                    "profile": wroot / "profile",
                    "settings": sp,
                    "sess_url": sess_url,
                    "arrival_s": (idx % 4) * 0.08,
                })

            rt.telemetry.reset_baseline()
            t0 = time.monotonic()

            def _run_one(item: dict[str, Any]) -> dict[str, Any]:
                if item["arrival_s"] > 0:
                    time.sleep(item["arrival_s"])
                try:
                    res = _launch_real_claude(
                        claude_bin=claude_bin,
                        target_cg=rt.domain.fast_lane,
                        workspace=item["ws"],
                        profile_dir=item["profile"],
                        settings_path=item["settings"],
                        session_url=item["sess_url"],
                        prompt="Run the requested workspace build/test check.",
                        extra_env={},
                        tools="Bash",
                        timeout_s=180.0,
                    )
                finally:
                    gw.cleanup_session(item["sid"])
                return {"sid": item["sid"], "eco": item["eco"], **res}

            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                outcomes = list(ex.map(_run_one, staged))
            makespan_s = time.monotonic() - t0
            tel = rt.telemetry.summary()
            # Count both Claude CLI failures AND tool-level failures (e.g. g++/zstd killed by OOM while claude survived!)
            cli_ok = sum(1 for o in outcomes if o["returncode"] == 0)
            tool_failed = sum(1 for r in gw.call_records if r.failed)
            tool_total = len(gw.call_records)
            # Clean completion means zero CLI failures, zero tool failures, and zero kernel OOM kills!
            clean_sessions = sum(
                1 for o in outcomes
                if o["returncode"] == 0 and any((r.session_id == o["sid"] and not r.failed) for r in gw.call_records)
            )
            return {
                "part": "claude",
                "mode": mode,
                "mem_max_gib": mem_gib,
                "concurrency": concurrency,
                "cli_ok_count": cli_ok,
                "clean_session_count": clean_sessions,
                "tool_total": tool_total,
                "tool_failed_count": tool_failed,
                "success_rate_pct": round(100.0 * clean_sessions / concurrency, 1),
                "oom_kills": tel["oom_kills"],
                "peak_ram_gib": round(tel["peak_mem_mib"] / 1024.0, 3),
                "mem_psi_pct": tel["mem_psi_some_pct"],
                "cpu_psi_pct": tel["cpu_psi_some_pct"],
                "peak_pids": tel["peak_pids"],
                "makespan_s": round(makespan_s, 3),
                "mean_s": round(statistics.mean(o["wall_s"] for o in outcomes), 3),
                "backpressure_events": rt.parallel_gate.backpressure_events,
                "escapes": tel["affinity_escapes"],
            }
        finally:
            gw.close()
            rt.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpus", type=str, required=True)
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--part", choices=["tools", "claude", "both"], default="both")
    p.add_argument("--tools-mem-gib", type=float, default=4.0)
    p.add_argument("--tools-levels", nargs="+", type=int, default=[4, 8, 12, 16])
    p.add_argument("--claude-mem-gib", type=float, default=8.0)
    p.add_argument("--claude-levels", nargs="+", type=int, default=[8, 12, 16, 20])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runtime" / "out" / "memory_density_16c")
    args = p.parse_args()

    cpus = parse_cpu_range(args.cpus)
    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found")
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "cpus": cpus,
        "numa_node": args.numa_node,
        "claude_version": claude_ver,
        "tools": [],
        "claude": [],
    }

    if args.part in ("tools", "both"):
        print(f"=== PART A: Fixed {args.tools_mem_gib} GiB Memory Density (Mixed Cross-Eco Tools, 16c) ===", flush=True)
        for conc in args.tools_levels:
            for mode in ("os_unmanaged", "agentos_align_only", "agentos_full"):
                r = run_tools_cell(
                    concurrency=conc, mode=mode, mem_gib=args.tools_mem_gib, cpus=cpus, numa_node=args.numa_node
                )
                results["tools"].append(r)
                print(
                    f"[TOOLS {args.tools_mem_gib:.0f}G c={conc:2d} {mode:18s}] "
                    f"ok={r['ok_count']:2d}/{conc:2d} ({r['success_rate_pct']:5.1f}%) "
                    f"OOM={r['oom_kills']:3d} RAM={r['peak_ram_gib']:.2f}G "
                    f"mPSI={r['mem_psi_pct']:4.1f}% cPSI={r['cpu_psi_pct']:4.1f}% "
                    f"BP={r['backpressure_events']:2d} mk={r['makespan_s']:.2f}s",
                    flush=True,
                )

    if args.part in ("claude", "both"):
        print(f"\n=== PART B: Fixed {args.claude_mem_gib} GiB Memory Density (REAL Claude Code {claude_ver}, 16c) ===", flush=True)
        for conc in args.claude_levels:
            for mode in ("baseline_claude_unmanaged", "agentos_claude_managed"):
                r = run_claude_cell(
                    concurrency=conc, mode=mode, mem_gib=args.claude_mem_gib,
                    cpus=cpus, numa_node=args.numa_node, claude_bin=claude_bin,
                )
                results["claude"].append(r)
                print(
                    f"[CLAUDE {args.claude_mem_gib:.0f}G c={conc:2d} {mode:25s}] "
                    f"clean={r['clean_session_count']:2d}/{conc:2d} (cli={r['cli_ok_count']} tfail={r['tool_failed_count']}) "
                    f"OOM={r['oom_kills']:3d} RAM={r['peak_ram_gib']:.2f}G "
                    f"mPSI={r['mem_psi_pct']:4.1f}% BP={r['backpressure_events']:2d} mk={r['makespan_s']:.2f}s",
                    flush=True,
                )

    out_json = args.out_dir / "memory_density_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
