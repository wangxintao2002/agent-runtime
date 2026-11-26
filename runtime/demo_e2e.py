#!/usr/bin/env python3
"""16-Physical-Core End-to-End Prototype Demo & Verification Benchmark for AgentOSRuntime.

Runs a realistic, mixed multi-agent workload through the full AgentOSRuntime prototype:
  - Phase 1 (QA + Light burst + Heavy C++/Go/Node/zstd builds + camouflaged unknown heavy script)
  - Phase 2 (QA enters LLM_INFLIGHT wait -> proactive 16-core reclaim for heavy builds!)
  - Phase 3 (QA burst returns + light code calls + repeated unknown scripts already self-calibrated!)

Compares:
  1. `baseline_unmanaged`: same 16 cores, prediction/alignment/macro-reclaim/fallback all disabled
  2. `agentos_prototype`:  full two-tier online prediction + parallelism alignment + macro reclaim + 250ms fallback
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "motivation" / "exp6_cross_eco_16c") not in sys.path:
    sys.path.append(str(ROOT / "motivation" / "exp6_cross_eco_16c"))

import eco_workloads as ew  # noqa: E402
from runtime.cgroup_manager import parse_cpu_range
from runtime.models import ToolExecutionResult, ToolRequest
from runtime.scheduler import AgentOSRuntime


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q / 100.0 * (len(s) - 1)))]


def run_mode(mode: str, cpus: list[int], numa_node: int) -> dict[str, Any]:
    managed = (mode == "agentos_prototype")
    with tempfile.TemporaryDirectory(prefix=f"agentos_demo_{mode}_") as td:
        td_path = Path(td)
        # Stage real cross-ecosystem workspaces + an unknown camouflaged script
        cpp_wls = [ew.stage_cpp_ninja_build(td_path / f"cpp_{i}", n_units=12) for i in range(4)]
        go_wls = [ew.stage_go_test_module(td_path / f"go_{i}", n_pkgs=12, iters=260000) for i in range(4)]
        node_wls = [ew.stage_node_test_suite(td_path / f"node_{i}", n_files=16, rounds=28000) for i in range(4)]
        zstd_wls = [ew.stage_zstd_compress(td_path / f"zstd_{i}", size_mib=24) for i in range(4)]

        # Unknown black-box heavy script (cannot be identified by cold-start rules!)
        custom_ws = td_path / "custom"
        custom_ws.mkdir()
        custom_script = custom_ws / "opaque_eval.sh"
        custom_script.write_text(
            "#!/usr/bin/env bash\n"
            "python3 -c 'import math; sum(math.isqrt(i*i+5) for i in range(3800000))'\n",
            encoding="utf-8",
        )
        custom_script.chmod(0o755)

        # Warm Go stdlib cache & clean build dirs cleanly before timing
        for w in go_wls:
            ew.exec_eco_workload(w, Path("/sys/fs/cgroup") if False else None, 2) if False else None

        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=48,
            reactive_trigger_s=0.25,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            prefix=f"agentos_demo_{'rt' if managed else 'base'}",
        )
        # Pre-warm Go cache cleanly inside domain before timed benchmark starts
        for i, gw in enumerate(go_wls):
            rt.run_tool(ToolRequest(call_id=f"warm_go_{i}", agent_id="warm", task_group="code", tool_name="Bash", command="go test -count=1 ./...", cwd=gw.ws))
        for w in cpp_wls + zstd_wls:
            w.pre_run_clean()
        # Reset predictor/telemetry cleanly by re-creating a fresh runtime instance after Go cache warm-up!
        rt.close()

        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=48,
            reactive_trigger_s=0.25,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            prefix=f"agentos_demo_{'rt' if managed else 'base'}",
        )

        results: list[ToolExecutionResult] = []
        t0 = time.monotonic()
        try:
            def run_qa_agent(idx: int) -> list[ToolExecutionResult]:
                out: list[ToolExecutionResult] = []
                aid = f"qa_{idx}"
                # Phase 1 burst (0s..2s)
                for step in range(4):
                    time.sleep(0.15 * (idx % 3))
                    out.append(rt.run_tool(ToolRequest(
                        call_id=f"{aid}_p1_{step}", agent_id=aid, task_group="qa", tool_name="Bash",
                        command="python3 -c 'import math; sum(math.isqrt(i*i+1) for i in range(900000))'", cwd=custom_ws,
                    )))
                # Phase 2: enters remote LLM thinking -> proactive core reclaim!
                rt.enter_llm_wait(aid, "qa")
                time.sleep(2.5)
                rt.exit_llm_wait(aid)
                # Phase 3 burst returns
                for step in range(4):
                    out.append(rt.run_tool(ToolRequest(
                        call_id=f"{aid}_p3_{step}", agent_id=aid, task_group="qa", tool_name="Bash",
                        command="python3 -c 'import math; sum(math.isqrt(i*i+2) for i in range(900000))'", cwd=custom_ws,
                    )))
                return out

            def run_light_stream() -> list[ToolExecutionResult]:
                out: list[ToolExecutionResult] = []
                for k in range(32):
                    time.sleep(0.18)
                    out.append(rt.run_tool(ToolRequest(
                        call_id=f"light_{k}", agent_id=f"code_lt_{k%4}", task_group="code", tool_name="Bash",
                        command="ls -la && wc -l opaque_eval.sh", cwd=custom_ws,
                    )))
                return out

            def run_heavy_item(tag: str, cmd: str, cwd: Path, env: dict[str, str], delay_s: float) -> ToolExecutionResult:
                if delay_s > 0:
                    time.sleep(delay_s)
                return rt.run_tool(ToolRequest(
                    call_id=tag, agent_id=f"agent_{tag}", task_group="code", tool_name="Bash",
                    command=cmd, cwd=cwd, env=env,
                ))

            def run_unknown_script_seq() -> list[ToolExecutionResult]:
                out: list[ToolExecutionResult] = []
                for k in range(3):
                    time.sleep(0.8 if k > 0 else 0.3)
                    out.append(rt.run_tool(ToolRequest(
                        call_id=f"opaque_{k}", agent_id=f"opaque_ag_{k}", task_group="code", tool_name="Bash",
                        command="./opaque_eval.sh", cwd=custom_ws,
                    )))
                return out

            with ThreadPoolExecutor(max_workers=32) as ex:
                futs = []
                # 6 latency-sensitive QA agents (phase-shifting active -> LLM wait -> active)
                for i in range(6):
                    futs.append(ex.submit(run_qa_agent, i))
                # Continuous stream of 32 light code calls
                futs.append(ex.submit(run_light_stream))
                # 3 sequential invocations of camouflaged unknown script (tests 250ms demote + online self-calibration!)
                futs.append(ex.submit(run_unknown_script_seq))
                # Cross-ecosystem heavy bursts (4 C++ ninja + 4 Go test + 4 Node test + 4 zstd -T0)
                for i, w in enumerate(cpp_wls):
                    futs.append(ex.submit(run_heavy_item, f"cpp_{i}", "ninja", w.ws, w.env, 0.2 * i))
                for i, w in enumerate(go_wls):
                    futs.append(ex.submit(run_heavy_item, f"go_{i}", "go test -count=1 ./...", w.ws, w.env, 0.25 * i))
                for i, w in enumerate(node_wls):
                    files = " ".join(f"tests/suite_{j:02d}.test.mjs" for j in range(16))
                    futs.append(ex.submit(run_heavy_item, f"node_{i}", f"node --test {files}", w.ws, w.env, 0.25 * i))
                for i, w in enumerate(zstd_wls):
                    futs.append(ex.submit(run_heavy_item, f"zstd_{i}", f"zstd -T0 -B2M -12 -f -q {w.ws/'corpus.jsonl'} -o {w.ws/'corpus.jsonl.zst'}", w.ws, w.env, 0.2 * i))

                for f in futs:
                    res = f.result()
                    if isinstance(res, list):
                        results.extend(res)
                    else:
                        results.append(res)
            makespan_s = time.monotonic() - t0
        finally:
            closing = rt.close()

        qa_l = [r.total_s * 1000.0 for r in results if r.task_group == "qa"]
        lt_l = [r.total_s * 1000.0 for r in results if r.call_id.startswith("light_")]
        hv_l = [r.total_s for r in results if r.call_id.split("_")[0] in ("cpp", "go", "node", "zstd")]
        op_r = sorted([r for r in results if r.call_id.startswith("opaque_")], key=lambda x: x.call_id)

        return {
            "mode": mode,
            "makespan_s": round(makespan_s, 2),
            "all_ok": all(r.ok for r in results) and not closing["cgroup_leftover"] and closing["telemetry"]["affinity_escapes"] == 0,
            "total_calls": len(results),
            "qa_mean_ms": round(statistics.mean(qa_l), 1),
            "qa_p95_ms": round(pct(qa_l, 95), 1),
            "light_mean_ms": round(statistics.mean(lt_l), 1),
            "light_p95_ms": round(pct(lt_l, 95), 1),
            "heavy_mean_s": round(statistics.mean(hv_l), 2),
            "heavy_p95_s": round(pct(hv_l, 95), 2),
            "opaque_trace": [(r.call_id, r.prediction.is_heavy, r.prediction.source, r.demoted, r.lane) for r in op_r],
            "telemetry": closing["telemetry"],
            "macro": closing["macro"],
            "predictor": {k: v for k, v in closing["predictor"].items() if k != "top_calibrated_signatures"},
            "reactive_demotions": closing["reactive_demotions"],
            "cgroup_leftover": closing["cgroup_leftover"],
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpus", type=str, default="34-45,54,57,58,60")
    p.add_argument("--numa-node", type=int, default=1)
    args = p.parse_args()
    cpus = parse_cpu_range(args.cpus)

    out_base = run_mode("baseline_unmanaged", cpus, args.numa_node)
    out_rt = run_mode("agentos_prototype", cpus, args.numa_node)

    print("\n=== 16-Physical-Core AgentOS Prototype End-to-End Verification ===")
    for r in (out_base, out_rt):
        t = r["telemetry"]
        print(
            f"[{r['mode']:18s}] ok={r['all_ok']} mk={r['makespan_s']:5.2f}s | "
            f"QA_p95={r['qa_p95_ms']:5.1f}ms | Light_p95={r['light_p95_ms']:5.1f}ms | "
            f"Heavy_mean={r['heavy_mean_s']:4.2f}s | CPU={t['cpu_s']:5.1f}s PSI={t['cpu_psi_some_pct']:4.1f}% | "
            f"PeakRAM={t['peak_mem_mib']/1024:4.2f}GiB | PeakPIDs={t['peak_pids']:4d} | "
            f"PredP95={r['predictor']['decision_p95_us']:5.1f}us | Leftover={r['cgroup_leftover']}"
        )
    print(f"Opaque unknown script self-calibration trace: {out_rt['opaque_trace']}")
    print(f"Macro reconfigs={out_rt['macro']['reconfig_count']}, proactive LLM reclaims={out_rt['macro']['proactive_reclaim_count']}")


if __name__ == "__main__":
    main()
