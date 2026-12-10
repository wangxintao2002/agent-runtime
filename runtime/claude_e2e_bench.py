#!/usr/bin/env python3
"""16-Physical-Core Real Claude Code Multi-Agent End-to-End Evaluation Benchmark.

Spawns REAL `/home/wxt/.local/bin/claude` CLI processes concurrently inside a delegated
16-physical-core Linux cgroup v2 domain (single NUMA node, zero swap) connected via real HTTP
`PreToolUse`/`PostToolUse` hooks and local deterministic Anthropic SSE replay to `AgentOSRuntime`.

Two complementary suites (both 100% real Claude Code processes):
  1. `corpus`    : Real recorded HotpotQA (real 8-worker BM25+FAISS) + BigCodeBench + SWE-rebench tasks
  2. `cross_eco` : Real 20-agent cross-ecosystem concurrency (QA + C++ ninja + Go test + Node --test
                   + zstd -T0 + unknown black-box script ./opaque_eval.sh proving live 250ms demotion
                   and Call #2 online self-calibration + real LLM_INFLIGHT proactive core reclaim)

Compares `baseline_claude_unmanaged` vs `agentos_claude_managed` on identical tasks & cores!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP2_DIR = ROOT / "motivation" / "exp2_static_drift"
EXP6_DIR = ROOT / "motivation" / "exp6_cross_eco_16c"
TRACE_COMMON = ROOT / "motivation" / "trace" / "common"
for p in (ROOT, EXP2_DIR, EXP6_DIR, TRACE_COMMON):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import eco_workloads as ew  # noqa: E402
from launch import MODEL, child_environment  # noqa: E402

from runtime.cgroup_manager import parse_cpu_range  # noqa: E402
from runtime.claude_gateway import (  # noqa: E402
    AgentOSClaudeGateway,
    SessionSpec,
    build_recorded_token_counts,
    build_recorded_turns,
    build_scripted_turns,
)
from runtime.scheduler import AgentOSRuntime  # noqa: E402


ENTER_CGROUP = ROOT / "runtime" / "enter_cgroup.py"
DEFAULT_QUALIFIED = EXP2_DIR / "out" / "qualify-146" / "qualified-pool.json"
DEFAULT_QA_PYTHON = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/.venv/bin/python")
DEFAULT_QA_DATA = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/data/wiki100k-hotpot128-20261019-v1")
SEARCH_CLIENT = ROOT / "motivation" / "trace" / "workloads" / "hotpotqa" / "search_client.py"


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q / 100.0 * (len(s) - 1)))]


def _write_claude_settings(path: Path, session_url: str) -> None:
    cfg = {
        "hooks": {
            ev: [{"hooks": [{"type": "http", "url": f"{session_url}/hooks", "timeout": 120}]}]
            for ev in ("SessionStart", "SessionEnd", "PreToolUse", "PostToolUse", "PostToolUseFailure", "Stop")
        }
    }
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _launch_real_claude(
    *,
    claude_bin: str,
    target_cg: Path,
    workspace: Path,
    profile_dir: Path,
    settings_path: Path,
    session_url: str,
    prompt: str,
    extra_env: dict[str, str],
    tools: str = "Read,Write,Edit,Grep,Glob,Bash",
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Launch one real `/home/wxt/.local/bin/claude` CLI process inside `target_cg`."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    base = child_environment("local-replay-token")
    keep = {
        "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "PATH",
        "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "SSL_CERT_FILE", "SSL_CERT_DIR",
    }
    env = {k: v for k, v in base.items() if k in keep or k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))}

    # Preserve extra tool paths (task venv FIRST, then cross-eco tools + claude bin dir + system)
    tool_dirs = [
        str(Path(claude_bin).parent),
        str(Path(ew.NODE_BIN).parent),
        str(Path(ew.GO_BIN).parent),
        str(Path(ew.CARGO_BIN).parent),
        str(Path(ew.NINJA_BIN).parent),
        str(Path(ew.ZSTD_BIN).parent),
    ]
    base_path = extra_env.get("PATH", env.get("PATH", "/usr/bin:/bin"))
    merged_path = ":".join([base_path, *tool_dirs, env.get("PATH", "/usr/bin:/bin")])

    env.update(extra_env)
    env.update({
        "PATH": merged_path,
        "ANTHROPIC_BASE_URL": f"{session_url}/anthropic",
        "ANTHROPIC_AUTH_TOKEN": "local-replay-token",
        "CLAUDE_CONFIG_DIR": str(profile_dir),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    })
    # Ensure no pre-existing thread caps leak into baseline_claude_unmanaged
    for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "GOMAXPROCS",
        "CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "UV_THREADPOOL_SIZE",
    ):
        env.pop(k, None)

    cmd = [
        sys.executable, str(ENTER_CGROUP), str(target_cg), str(workspace),
        claude_bin,
        "--setting-sources", "",
        "--settings", str(settings_path),
        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--model", MODEL,
        "--no-chrome", "--disable-slash-commands",
        "--permission-mode", "dontAsk",
        "--tools", tools, "--allowedTools", tools,
        "--output-format", "stream-json", "--verbose",
        "-p", prompt,
    ]
    t0 = time.monotonic()
    try:
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        dt = time.monotonic() - t0
        return {
            "returncode": cp.returncode,
            "wall_s": round(dt, 4),
            "stderr_tail": cp.stderr[-260:] if cp.returncode != 0 else "",
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -9, "wall_s": round(time.monotonic() - t0, 4), "stderr_tail": f"timeout>{timeout_s}s"}


def _summarize_ret_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "errors": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    lats = [float(r["latency_s"]) * 1000.0 for r in records]
    errs = sum(1 for r in records if int(r.get("status", 200)) != 200 or r.get("error"))
    return {
        "count": len(records),
        "errors": errs,
        "mean_ms": round(statistics.mean(lats), 2),
        "p50_ms": round(pct(lats, 50), 2),
        "p95_ms": round(pct(lats, 95), 2),
    }


def _summarize_trial(
    *,
    suite: str,
    mode: str,
    rep: int,
    makespan_s: float,
    agent_outcomes: list[dict[str, Any]],
    gw: AgentOSClaudeGateway,
    rt: AgentOSRuntime,
    ret_stats: dict[str, Any] | None,
) -> dict[str, Any]:
    tel = rt.telemetry.summary()
    escapes = rt.domain.verify_no_escapes()
    recs = gw.call_records

    bash_recs = [r for r in recs if r.tool_name == "Bash"]
    qa_bash = [r for r in bash_recs if r.task_group == "qa"]
    light_bash = [r for r in bash_recs if r.task_group != "qa" and not r.predicted_heavy and not r.demoted and r.command.strip().startswith(("ls", "git status", "git log", "echo", "cat", "grep"))]
    heavy_bash = [r for r in bash_recs if r.task_group != "qa" and r not in light_bash]
    unknown_recs = [r for r in bash_recs if "opaque_eval.sh" in r.command]

    by_group_wall: dict[str, list[float]] = {}
    for ao in agent_outcomes:
        by_group_wall.setdefault(ao["task_group"], []).append(ao["wall_s"])

    hook_ms = [r.hook_overhead_ms for r in bash_recs]
    pred_us = [r.predict_us for r in bash_recs if r.predict_us > 0]
    failed_agents = [ao for ao in agent_outcomes if ao["returncode"] != 0]

    summary = {
        "suite": suite,
        "mode": mode,
        "rep": rep,
        "n_claude_agents": len(agent_outcomes),
        "failed_claude_agents": len(failed_agents),
        "failed_details": failed_agents[:4],
        "makespan_s": round(makespan_s, 3),
        "agent_wall_mean_s": round(statistics.mean(ao["wall_s"] for ao in agent_outcomes), 3),
        "agent_wall_p95_s": round(pct([ao["wall_s"] for ao in agent_outcomes], 95), 3),
        "agent_wall_by_group": {
            g: {"n": len(vs), "mean_s": round(statistics.mean(vs), 3), "p95_s": round(pct(vs, 95), 3)}
            for g, vs in sorted(by_group_wall.items())
        },
        "total_tool_calls": len(recs),
        "total_bash_calls": len(bash_recs),
        "light_bash_p95_ms": round(pct([r.wall_s * 1000 for r in light_bash], 95), 1),
        "heavy_bash_mean_s": round(statistics.mean([r.wall_s for r in heavy_bash]), 3) if heavy_bash else 0.0,
        "heavy_bash_p95_s": round(pct([r.wall_s for r in heavy_bash], 95), 3) if heavy_bash else 0.0,
        "hook_overhead_p50_ms": round(pct(hook_ms, 50), 3),
        "hook_overhead_p95_ms": round(pct(hook_ms, 95), 3),
        "predictor_p95_us": round(pct(pred_us, 95), 1),
        "total_cpu_s": tel["cpu_s"],
        "cpu_psi_some_pct": tel["cpu_psi_some_pct"],
        "mem_psi_some_pct": tel["mem_psi_some_pct"],
        "io_psi_some_pct": tel["io_psi_some_pct"],
        "peak_memory_gib": round(tel["peak_mem_mib"] / 1024.0, 3),
        "peak_pids": tel["peak_pids"],
        "oom_kills": tel["oom_kills"],
        "escapes": len(escapes) + int(tel["affinity_escapes"]),
        "reactive_demotions": rt.reactive.demotion_count,
        "macro_reconfigs": rt.macro.reconfig_count,
        "proactive_llm_reclaims": rt.macro.proactive_reclaim_count,
        "unknown_script_trace": [
            {
                "agent": r.agent_id,
                "lane": r.lane,
                "source": r.prediction_source,
                "demoted": r.demoted,
                "wall_s": r.wall_s,
            }
            for r in unknown_recs
        ],
    }
    if ret_stats is not None:
        summary.update({
            "qa_bash_p50_ms": round(pct([r.wall_s * 1000 for r in qa_bash], 50), 1),
            "qa_bash_p95_ms": round(pct([r.wall_s * 1000 for r in qa_bash], 95), 1),
            "retrieval_stats": ret_stats or {},
        })
    return summary


# ---------------------------------------------------------------------------
# Suite 1: Real Claude Code × 537-Corpus Recorded Multi-Family Tasks
# ---------------------------------------------------------------------------

def select_corpus_tasks(qualified_path: Path, n_per_family: int = 6) -> list[dict[str, Any]]:
    data = json.loads(qualified_path.read_text(encoding="utf-8"))
    selected: list[dict[str, Any]] = []
    # Deterministically pick representative tasks spanning light + heavy tool CPU across QA, BCB, SWE
    for fam in ("qa", "bcb", "swe"):
        lst = list(data["qualified"][fam])
        # Sort by recorded_cpu_s and take evenly spaced tasks including the top heavy ones
        lst.sort(key=lambda x: (float(x.get("recorded_cpu_s", 0.0)), str(x.get("instance_id", ""))))
        if len(lst) <= n_per_family:
            picked = lst
        else:
            # Take top half heavier tasks + representative mid tasks so real contention occurs
            idxs = [int(round(i * (len(lst) - 1) / (n_per_family - 1))) for i in range(n_per_family)]
            picked = [lst[i] for i in idxs]
        selected.extend(picked)
    return selected


def run_corpus_trial(
    *,
    mode: str,
    rep: int,
    cpus: list[int],
    numa_node: int,
    tasks_raw: list[dict[str, Any]],
    delay_scale: float,
    claude_bin: str,
) -> dict[str, Any]:
    managed = (mode == "agentos_claude_managed")
    import trace_runner as exp2_runner

    specs = [exp2_runner.extract_task_spec(entry, str(DEFAULT_QA_PYTHON)) for entry in tasks_raw]

    with tempfile.TemporaryDirectory(prefix=f"claude_corpus_{mode}_r{rep}_") as td:
        tdp = Path(td)
        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=64.0,
            pids_max=32768,
            reactive_trigger_s=0.25,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            prefix=f"agentos_cc_corp_{'m' if managed else 'b'}",
        )
        ret_pool: ManagedRetrievalPool | None = None
        gw: AgentOSClaudeGateway | None = None
        try:
            # Start REAL 8-worker BM25+FAISS retrieval service inside qa_lane (managed) or fast_lane (unmanaged)
            ret_cg = rt.domain.qa_lane if managed else rt.domain.fast_lane
            from retrieval_pool import ManagedRetrievalPool

            ret_pool = ManagedRetrievalPool(
                qa_cgroup=ret_cg,
                qa_python=DEFAULT_QA_PYTHON,
                qa_data=DEFAULT_QA_DATA,
                out_dir=tdp / "retrieval",
                num_workers=8,
            )
            ret_pool.start()
            gw = AgentOSClaudeGateway(rt, managed=managed)

            # Stage ALL isolated workspaces + recorded SSE turns BEFORE starting the trial clock
            staged: list[dict[str, Any]] = []
            for idx, sp in enumerate(specs):
                work_root = tdp / f"task_{idx:02d}_{sp.family}"
                ws, tmp_d, task_env = exp2_runner.stage_workspace(sp, work_root, ret_pool.url)
                sid = f"c_{idx:02d}_{sp.family}"
                turns = build_recorded_turns(sp.source_dir, ws, delay_scale=delay_scale)
                tc_resps = build_recorded_token_counts(sp.source_dir, delay_scale=delay_scale)
                sess_spec = SessionSpec(
                    session_id=sid,
                    agent_id=f"{sp.family}_{idx:02d}",
                    task_group=sp.family,
                    turns=turns,
                    delay_scale=delay_scale,
                    token_count_responses=tc_resps,
                )
                sess_url = gw.register_session(sess_spec)
                settings_p = work_root / "settings.json"
                _write_claude_settings(settings_p, sess_url)
                prompt = (sp.source_dir / "prompt.txt").read_text(encoding="utf-8")
                # Interleave families smoothly across arrival window so QA/BCB/SWE collide realistically
                n_total = max(1, len(specs))
                per_fam = max(1, n_total // 3)
                idx_in_fam = idx % per_fam
                arrival_s = (idx_in_fam / max(1, per_fam - 1)) * (6.0 if n_total >= 48 else 1.5)
                staged.append({
                    "sid": sid,
                    "spec": sp,
                    "ws": ws,
                    "profile": work_root / "profile",
                    "settings": settings_p,
                    "sess_url": sess_url,
                    "env": task_env,
                    "prompt": prompt,
                    "arrival_s": arrival_s,
                    "launch_cg": (rt.domain.qa_lane if (managed and sp.family == "qa") else rt.domain.fast_lane),
                })

            ret_pool.reset_trial_telemetry()
            rt.telemetry.reset_baseline()
            t0 = time.monotonic()

            def _run_one(item: dict[str, Any]) -> dict[str, Any]:
                if item["arrival_s"] > 0:
                    time.sleep(item["arrival_s"])
                try:
                    res = _launch_real_claude(
                        claude_bin=claude_bin,
                        target_cg=item["launch_cg"],
                        workspace=item["ws"],
                        profile_dir=item["profile"],
                        settings_path=item["settings"],
                        session_url=item["sess_url"],
                        prompt=item["prompt"],
                        extra_env=item["env"],
                        timeout_s=360.0,
                    )
                finally:
                    gw.cleanup_session(item["sid"])
                return {
                    "instance_id": item["spec"].instance_id,
                    "task_group": item["spec"].family,
                    **res,
                }

            with ThreadPoolExecutor(max_workers=len(staged)) as ex:
                futs = [ex.submit(_run_one, item) for item in staged]
                outcomes = [f.result() for f in futs]
            makespan_s = time.monotonic() - t0
            ret_stats = _summarize_ret_records(ret_pool.drain_trial_telemetry())
            return _summarize_trial(
                suite="corpus",
                mode=mode,
                rep=rep,
                makespan_s=makespan_s,
                agent_outcomes=outcomes,
                gw=gw,
                rt=rt,
                ret_stats=ret_stats,
            )
        finally:
            if gw is not None:
                gw.close()
            if ret_pool is not None:
                ret_pool.stop()
            rt.close()


# ---------------------------------------------------------------------------
# Suite 2: Real Claude Code × 16-Core Cross-Ecosystem 20-Agent Stress Test
# ---------------------------------------------------------------------------

def run_cross_eco_trial(
    *,
    mode: str,
    rep: int,
    cpus: list[int],
    numa_node: int,
    claude_bin: str,
    smoke: bool = False,
) -> dict[str, Any]:
    managed = (mode == "agentos_claude_managed")
    n_qa = 2 if smoke else 4
    n_cpp = 2 if smoke else 4
    n_go = 1 if smoke else 4
    n_node = 1 if smoke else 4
    n_zstd = 1 if smoke else 2
    n_unk = 1 if smoke else 2

    with tempfile.TemporaryDirectory(prefix=f"claude_eco_{mode}_r{rep}_") as td:
        tdp = Path(td)
        # Stage all real cross-ecosystem build/test workspaces BEFORE starting timed runtime
        cpp_wls = [ew.stage_cpp_ninja_build(tdp / f"cpp_{i}", n_units=(8 if smoke else 14)) for i in range(n_cpp)]
        go_wls = [ew.stage_go_test_module(tdp / f"go_{i}", n_pkgs=(8 if smoke else 14), iters=(140000 if smoke else 260000)) for i in range(n_go)]
        node_wls = [ew.stage_node_test_suite(tdp / f"node_{i}", n_files=(12 if smoke else 20), rounds=(14000 if smoke else 24000)) for i in range(n_node)]
        zstd_wls = [ew.stage_zstd_compress(tdp / f"zstd_{i}", size_mib=(16 if smoke else 32)) for i in range(n_zstd)]

        # Pre-warm Go stdlib cache cleanly before timed trial starts
        for gw_wl in go_wls:
            subprocess.run([ew.GO_BIN, "test", "-count=1", "./..."], cwd=gw_wl.ws, env=gw_wl.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        for w in cpp_wls + zstd_wls:
            w.pre_run_clean()

        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=64.0,
            pids_max=32768,
            reactive_trigger_s=0.25,
            enable_prediction=managed,
            enable_alignment=managed,
            enable_macro_reclaim=managed,
            enable_reactive_fallback=managed,
            enable_online_calibration=managed,
            prefix=f"agentos_cc_eco_{'m' if managed else 'b'}",
        )
        ret_pool: ManagedRetrievalPool | None = None
        gw: AgentOSClaudeGateway | None = None
        try:
            ret_cg = rt.domain.qa_lane if managed else rt.domain.fast_lane
            from retrieval_pool import ManagedRetrievalPool

            ret_pool = ManagedRetrievalPool(
                qa_cgroup=ret_cg,
                qa_python=DEFAULT_QA_PYTHON,
                qa_data=DEFAULT_QA_DATA,
                out_dir=tdp / "retrieval",
                num_workers=8,
            )
            ret_pool.start()
            gw = AgentOSClaudeGateway(rt, managed=managed)

            staged: list[dict[str, Any]] = []

            # 1. QA Agents (real BM25+FAISS search.py bursts + 3.0s real LLM_INFLIGHT gap!)
            real_qa_tasks = json.loads((DEFAULT_QA_DATA / "tasks.json").read_text(encoding="utf-8"))
            qa_queries = [
                "Burning Man festival Nevada desert",
                "Martin Odegaard Norwegian football",
                "One Big Hapa Family documentary",
                "Ballota flowering plants mint family",
                "David Starfire Black Rock City",
                "Myosotis forget me not genus",
            ]
            for i in range(n_qa):
                wroot = tdp / f"qa_{i}"
                ws = wroot / "workspace"
                ws.mkdir(parents=True)
                shutil.copyfile(SEARCH_CLIENT, ws / "search.py")
                real_tid = str(real_qa_tasks[i % len(real_qa_tasks)]["id"])
                (ws / "connection.json").write_text(
                    json.dumps({"url": ret_pool.url, "task_id": real_tid}), encoding="utf-8"
                )
                sid = f"eco_qa_{i}"
                turns = build_scripted_turns([
                    (0.10, [("Bash", {"command": f'python search.py "{qa_queries[i % len(qa_queries)]}"'})]),
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 1) % len(qa_queries)]}"'})]),
                    # Realistic remote LLM thinking pause -> triggers gateway proactive core reclaim!
                    (1.5 if smoke else 3.0, [("Bash", {"command": f'python search.py "{qa_queries[(i + 2) % len(qa_queries)]}"'})]),
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 3) % len(qa_queries)]}"'})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "qa", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "qa", "ws": ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": 0.6 + i * 0.2,
                    "env": {"PATH": f"{DEFAULT_QA_PYTHON.parent}:/usr/bin:/bin", "QA_RUN_ID": sid},
                    "launch_cg": (rt.domain.qa_lane if managed else rt.domain.fast_lane),
                })

            # 2. C++ ninja+g++ Build Agents (light check -> heavy ninja build -> light check)
            for i, w in enumerate(cpp_wls):
                wroot = tdp / f"agent_cpp_{i}"
                wroot.mkdir()
                sid = f"eco_cpp_{i}"
                turns = build_scripted_turns([
                    (0.05, [("Bash", {"command": "ls -la | head -n 5"})]),
                    (0.10, [("Bash", {"command": f"{ew.NINJA_BIN}"})]),
                    (0.05, [("Bash", {"command": "ls -la *.o | wc -l"})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "cpp", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "cpp", "ws": w.ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": i * 0.12,
                    "env": {},
                    "launch_cg": rt.domain.fast_lane,
                })

            # 3. Go test Agents
            for i, w in enumerate(go_wls):
                wroot = tdp / f"agent_go_{i}"
                wroot.mkdir()
                sid = f"eco_go_{i}"
                turns = build_scripted_turns([
                    (0.05, [("Bash", {"command": "ls -la | head -n 5"})]),
                    (0.10, [("Bash", {"command": f"{ew.GO_BIN} test -count=1 ./..."})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "go", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "go", "ws": w.ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": 0.1 + i * 0.12,
                    "env": {},
                    "launch_cg": rt.domain.fast_lane,
                })

            # 4. Node.js test Agents
            for i, w in enumerate(node_wls):
                wroot = tdp / f"agent_node_{i}"
                wroot.mkdir()
                sid = f"eco_node_{i}"
                turns = build_scripted_turns([
                    (0.05, [("Bash", {"command": "ls tests | wc -l"})]),
                    (0.10, [("Bash", {"command": f"{ew.NODE_BIN} --test tests/*.test.mjs"})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "node", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "node", "ws": w.ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": 0.15 + i * 0.12,
                    "env": {},
                    "launch_cg": rt.domain.fast_lane,
                })

            # 5. General CLI zstd -T0 Agents (catches cgroup-blind 67-thread burst!)
            for i, w in enumerate(zstd_wls):
                wroot = tdp / f"agent_zstd_{i}"
                wroot.mkdir()
                sid = f"eco_zstd_{i}"
                turns = build_scripted_turns([
                    (0.10, [("Bash", {"command": f"{ew.ZSTD_BIN} -T0 -B2M -12 -f -q corpus.jsonl -o corpus.jsonl.zst"})]),
                    (0.10, [("Bash", {"command": "ls -lh corpus.jsonl.zst"})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "zstd", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "zstd", "ws": w.ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": 0.2 + i * 0.15,
                    "env": {},
                    "launch_cg": rt.domain.fast_lane,
                })

            # 6. Unknown Black-Box Script Agents (calls ./opaque_eval.sh TWICE -> proves live 250ms demotion + Call #2 online calibration!)
            for i in range(n_unk):
                wroot = tdp / f"agent_unk_{i}"
                ws = wroot / "workspace"
                ws.mkdir(parents=True)
                sc = ws / "opaque_eval.sh"
                sc.write_text(
                    "#!/usr/bin/env bash\n"
                    "python3 -c 'import math; print(sum(math.isqrt(i*i+5) for i in range(18000000)))'\n",
                    encoding="utf-8",
                )
                sc.chmod(0o755)
                sid = f"eco_unk_{i}"
                turns = build_scripted_turns([
                    (0.10, [("Bash", {"command": "./opaque_eval.sh"})]),
                    (0.20, [("Bash", {"command": "./opaque_eval.sh"})]),
                ], id_prefix=sid)
                sess_url = gw.register_session(SessionSpec(sid, sid, "unknown", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, sess_url)
                staged.append({
                    "sid": sid, "task_group": "unknown", "ws": ws, "profile": wroot / "profile",
                    "settings": sp, "sess_url": sess_url, "arrival_s": 0.25 + i * 1.5,
                    "env": {},
                    "launch_cg": rt.domain.fast_lane,
                })

            ret_pool.reset_trial_telemetry()
            rt.telemetry.reset_baseline()
            t0 = time.monotonic()

            def _run_one(item: dict[str, Any]) -> dict[str, Any]:
                if item["arrival_s"] > 0:
                    time.sleep(item["arrival_s"])
                try:
                    res = _launch_real_claude(
                        claude_bin=claude_bin,
                        target_cg=item["launch_cg"],
                        workspace=item["ws"],
                        profile_dir=item["profile"],
                        settings_path=item["settings"],
                        session_url=item["sess_url"],
                        prompt="Run the requested workspace verification checks.",
                        extra_env=item["env"],
                        tools="Bash",
                        timeout_s=240.0,
                    )
                finally:
                    gw.cleanup_session(item["sid"])
                return {"instance_id": item["sid"], "task_group": item["task_group"], **res}

            with ThreadPoolExecutor(max_workers=len(staged)) as ex:
                futs = [ex.submit(_run_one, item) for item in staged]
                outcomes = [f.result() for f in futs]
            makespan_s = time.monotonic() - t0
            ret_stats = _summarize_ret_records(ret_pool.drain_trial_telemetry())
            return _summarize_trial(
                suite="cross_eco",
                mode=mode,
                rep=rep,
                makespan_s=makespan_s,
                agent_outcomes=outcomes,
                gw=gw,
                rt=rt,
                ret_stats=ret_stats,
            )
        finally:
            if gw is not None:
                gw.close()
            if ret_pool is not None:
                ret_pool.stop()
            rt.close()


def aggregate_modes(trials: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        by_mode.setdefault(t["mode"], []).append(t)
    agg: dict[str, Any] = {}
    keys = [
        "makespan_s", "agent_wall_mean_s", "agent_wall_p95_s",
        "qa_bash_p50_ms", "qa_bash_p95_ms", "light_bash_p95_ms",
        "heavy_bash_mean_s", "heavy_bash_p95_s",
        "hook_overhead_p50_ms", "hook_overhead_p95_ms", "predictor_p95_us",
        "total_cpu_s", "cpu_psi_some_pct", "mem_psi_some_pct", "io_psi_some_pct",
        "peak_memory_gib", "peak_pids",
    ]
    for m, lst in by_mode.items():
        rec: dict[str, Any] = {
            "repeats": len(lst),
            "n_claude_agents": lst[0]["n_claude_agents"],
            "failed_claude_agents_total": sum(x["failed_claude_agents"] for x in lst),
            "oom_kills_total": sum(x["oom_kills"] for x in lst),
            "escapes_total": sum(x["escapes"] for x in lst),
            "reactive_demotions_total": sum(x["reactive_demotions"] for x in lst),
            "macro_reconfigs_total": sum(x["macro_reconfigs"] for x in lst),
            "proactive_llm_reclaims_total": sum(x["proactive_llm_reclaims"] for x in lst),
        }
        for k in keys:
            rec[k] = round(statistics.mean(float(x[k]) for x in lst), 3)
        ret_p95s = [float((x.get("retrieval_stats") or {}).get("p95_ms", 0.0)) for x in lst if (x.get("retrieval_stats") or {}).get("count", 0) > 0]
        rec["retrieval_http_p95_ms"] = round(statistics.mean(ret_p95s), 2) if ret_p95s else 0.0
        agg[m] = rec
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["corpus", "cross_eco", "both"], default="both")
    p.add_argument("--cpus", type=str, required=True, help="16 clean physical CPUs on NUMA 1")
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--corpus-per-family", type=int, default=6)
    p.add_argument("--delay-scale", type=float, default=0.35)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runtime" / "out" / "claude_e2e_16c")
    args = p.parse_args()

    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found in PATH")
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    cpus = parse_cpu_range(args.cpus)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    suites = ["corpus", "cross_eco"] if args.suite == "both" else [args.suite]
    summary_all: dict[str, Any] = {
        "claude_bin": claude_bin,
        "claude_version": claude_ver,
        "cpus": cpus,
        "numa_node": args.numa_node,
        "repeats": 1 if args.smoke else args.repeats,
        "smoke": args.smoke,
        "suites": {},
    }

    for suite in suites:
        trials: list[dict[str, Any]] = []
        n_reps = 1 if args.smoke else args.repeats
        tasks_raw = select_corpus_tasks(DEFAULT_QUALIFIED, n_per_family=(2 if args.smoke else args.corpus_per_family)) if suite == "corpus" else []

        # Alternate order across repeats to eliminate temporal drift bias
        for rep in range(n_reps):
            modes = ["baseline_claude_unmanaged", "agentos_claude_managed"] if rep % 2 == 0 else ["agentos_claude_managed", "baseline_claude_unmanaged"]
            for mode in modes:
                print(f"\n>>> [{suite}] rep={rep} mode={mode} (cpus={len(cpus)}, claude={claude_ver}) ...", flush=True)
                if suite == "corpus":
                    res = run_corpus_trial(
                        mode=mode,
                        rep=rep,
                        cpus=cpus,
                        numa_node=args.numa_node,
                        tasks_raw=tasks_raw,
                        delay_scale=(0.15 if args.smoke else args.delay_scale),
                        claude_bin=claude_bin,
                    )
                else:
                    res = run_cross_eco_trial(
                        mode=mode,
                        rep=rep,
                        cpus=cpus,
                        numa_node=args.numa_node,
                        claude_bin=claude_bin,
                        smoke=args.smoke,
                    )
                trials.append(res)
                print(
                    f"    done: agents={res['n_claude_agents']} fail={res['failed_claude_agents']} "
                    f"makespan={res['makespan_s']}s QA_P95={res['qa_bash_p95_ms']}ms "
                    f"Ret_P95={res['retrieval_stats'].get('p95_ms', 0)}ms "
                    f"RAM={res['peak_memory_gib']}GiB PIDs={res['peak_pids']} "
                    f"CPU={res['total_cpu_s']}s PSI={res['cpu_psi_some_pct']}% "
                    f"hookP95={res['hook_overhead_p95_ms']}ms demote={res['reactive_demotions']} "
                    f"reclaim={res['proactive_llm_reclaims']}",
                    flush=True,
                )

        summary_all["suites"][suite] = {
            "aggregate": aggregate_modes(trials),
            "trials": trials,
        }

    out_json = args.out_dir / ("smoke_summary.json" if args.smoke else "formal_summary.json")
    out_json.write_text(json.dumps(summary_all, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
