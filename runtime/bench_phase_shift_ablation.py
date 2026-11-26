#!/usr/bin/env python3
"""Step 3 Benchmark: 16-Core Real Claude Code (`v2.1.310`) Dynamic Phase-Shift + 6 Baselines + 3 Ablations.

Directly proves differentiation against OS/Rubik-style semantic-blind colocation, static partitioning,
and global concurrency capping on a realistic 3-phase dynamic multi-agent workload (36 real concurrent
`/home/wxt/.local/bin/claude` processes + real 8-worker BM25+FAISS retrieval service, `10.0 GiB` RAM, `swap=0`):

  - Phase 1 (t=0..10s)  : QA Retrieval Storm (8 real QA Claude Code agents + 4 light/code agents)
  - Phase 2 (t=10..22s) : QA enters remote LLM_INFLIGHT wait -> Heavy Cross-Eco Build Storm erupts
                          (4 C++ ninja + 4 Go test + 4 Node --test + 2 zstd -T0 + 2 Unknown ./opaque_eval.sh)
  - Phase 3 (t=22..36s) : QA wakes up from LLM wait + fresh mixed burst (4 C++ + 2 Go + 2 Node + 2 repeated unknown)

Policies evaluated (9 total, 100% identical 36 real Claude Code sessions):
  Baselines:
    1. `os_shared`           : Stock Linux CFS sharing across all 16 cores
    2. `static_qa_heavy`     : Static 8c QA / 8c Heavy (wins Phase 1, starves Phase 2 build storm)
    3. `static_code_heavy`   : Static 2c QA / 14c Heavy (wins Phase 2, crushes Phase 1/3 QA)
    4. `global_fifo_k8`      : Global FIFO concurrency cap K=8 (no light/heavy split, no parallelism alignment)
    5. `rubik_style_reactive`: Semantic-blind OS cgroup + 250ms post-hoc reactive demotion (no pre-exec prediction,
                               no parallelism alignment, no gateway LLM_INFLIGHT reclaim)
    6. `agentos_full`        : Full AgentOS Two-Tier Runtime
  Ablations (each disables exactly ONE component from `agentos_full`):
    7. `ablation_no_align`   : Disable cross-ecosystem parallelism alignment
    8. `ablation_no_macro`   : Disable macro dynamic clean-core reservation & LLM_INFLIGHT reclaim
    9. `ablation_no_calib`   : Disable online post-execution self-calibration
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
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP2_DIR = ROOT / "motivation" / "exp2_static_drift"
EXP6_DIR = ROOT / "motivation" / "exp6_cross_eco_16c"
for p in (ROOT, EXP2_DIR, EXP6_DIR):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import eco_workloads as ew  # noqa: E402
from retrieval_pool import ManagedRetrievalPool  # noqa: E402
from runtime.cgroup_manager import format_cpu_list, parse_cpu_range  # noqa: E402
from runtime.claude_e2e_bench import (  # noqa: E402
    DEFAULT_QA_DATA,
    DEFAULT_QA_PYTHON,
    SEARCH_CLIENT,
    _launch_real_claude,
    _summarize_ret_records,
    _write_claude_settings,
    pct,
)
from runtime.claude_gateway import AgentOSClaudeGateway, SessionSpec, build_scripted_turns  # noqa: E402
from runtime.scheduler import AgentOSRuntime  # noqa: E402


POLICIES: list[dict[str, Any]] = [
    {"id": "os_shared", "label": "OS 默认共享 (16核裸跑)", "group": "baseline"},
    {"id": "static_qa_heavy", "label": "静态偏检索 (8 QA : 8 Heavy)", "group": "baseline"},
    {"id": "static_code_heavy", "label": "静态偏代码 (2 QA : 14 Heavy)", "group": "baseline"},
    {"id": "global_fifo_k8", "label": "全局 FIFO 限并发 (K=8)", "group": "baseline"},
    {"id": "rubik_style_reactive", "label": "无语义事后降级 (类 Rubik 250ms)", "group": "baseline"},
    {"id": "agentos_full", "label": "AgentOS 完整两级运行时", "group": "ours"},
    {"id": "ablation_no_align", "label": "消融：去并行度对齐", "group": "ablation"},
    {"id": "ablation_no_macro", "label": "消融：去宏观动态调核与LLM回收", "group": "ablation"},
    {"id": "ablation_no_calib", "label": "消融：去在线自校准", "group": "ablation"},
]


class PolicyGateway(AgentOSClaudeGateway):
    """Extends AgentOSClaudeGateway cleanly to support static / global-FIFO / Rubik-reactive baselines."""

    def __init__(self, runtime: AgentOSRuntime, policy_id: str) -> None:
        managed = policy_id not in ("os_shared", "static_qa_heavy", "static_code_heavy", "global_fifo_k8")
        super().__init__(runtime, managed=managed)
        self.policy_id = policy_id
        self._global_fifo_sem = threading.Semaphore(8) if policy_id == "global_fifo_k8" else None

    def _handle_hook(self, sess: SessionSpec, payload: dict[str, Any]) -> dict[str, Any]:
        ev = str(payload.get("hook_event_name", ""))
        tool_name = str(payload.get("tool_name", ""))
        call_id = str(payload.get("tool_use_id", ""))
        call_key = f"{sess.session_id}:{call_id}"
        tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}

        # Global FIFO K=8 baseline: gates ALL Bash tools identically with zero light/heavy split or alignment
        if self.policy_id == "global_fifo_k8" and ev == "PreToolUse" and tool_name == "Bash":
            t0 = time.monotonic()
            assert self._global_fifo_sem is not None
            self._global_fifo_sem.acquire()
            t_adm = time.monotonic()
            cmd = str(tool_input.get("command", ""))
            with self._lock:
                self._active_calls[call_key] = {
                    "session_id": sess.session_id, "agent_id": sess.agent_id,
                    "task_group": sess.task_group, "call_id": call_id, "tool_name": tool_name,
                    "command": cmd, "req": None, "pred": None, "lane": "global_fifo",
                    "pred_heavy": False, "scaling_class": "unmanaged", "pred_source": "global_fifo",
                    "aligned_p": None, "predict_us": 0.0, "hook_overhead_ms": 0.05,
                    "queue_wait_ms": (t_adm - t0) * 1000.0, "t_arrive": t0, "t_admit": t_adm,
                    "held_tokens": 0, "macro_kind": None, "pidfile": None, "holds_fifo": True,
                }
            return {}

        # Static partition baselines: keep QA in qa_lane and all non-QA in heavy_shared (fixed static cpuset!)
        if self.policy_id in ("static_qa_heavy", "static_code_heavy") and ev == "PreToolUse" and tool_name == "Bash":
            t0 = time.monotonic()
            cmd = str(tool_input.get("command", ""))
            target_cg = self.rt.domain.qa_lane if sess.task_group == "qa" else self.rt.domain.heavy_shared
            inner = f"echo $$ > {shlex.quote(str(target_cg / 'cgroup.procs'))} 2>/dev/null || true\n{cmd}"
            wrapped = f"setsid -w bash -c {shlex.quote(inner)}"
            with self._lock:
                self._active_calls[call_key] = {
                    "session_id": sess.session_id, "agent_id": sess.agent_id,
                    "task_group": sess.task_group, "call_id": call_id, "tool_name": tool_name,
                    "command": cmd, "req": None, "pred": None, "lane": self.policy_id,
                    "pred_heavy": False, "scaling_class": "static", "pred_source": self.policy_id,
                    "aligned_p": None, "predict_us": 0.0, "hook_overhead_ms": (time.monotonic() - t0) * 1000.0,
                    "queue_wait_ms": 0.0, "t_arrive": t0, "t_admit": time.monotonic(),
                    "held_tokens": 0, "macro_kind": None, "pidfile": None, "holds_fifo": False,
                }
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": {**tool_input, "command": wrapped},
                }
            }

        # Rubik-style semantic-blind reactive baseline:
        # NO pre-exec prediction, NO parallelism alignment, NO gateway LLM_INFLIGHT reclaim.
        # Every non-QA Bash starts optimistically in `fast_lane` and is demoted post-hoc after 250ms into `heavy_shared`!
        if self.policy_id == "rubik_style_reactive" and ev == "PreToolUse" and tool_name == "Bash":
            t0 = time.monotonic()
            cmd = str(tool_input.get("command", ""))
            is_qa = (sess.task_group == "qa")
            target_cg = self.rt.domain.qa_lane if is_qa else self.rt.domain.fast_lane
            pidfile: Path | None = None
            lines = [f"echo $$ > {shlex.quote(str(target_cg / 'cgroup.procs'))} 2>/dev/null || true"]
            if not is_qa:
                safe_cid = "".join(c if c.isalnum() or c in "_-" else "_" for c in call_key)[:56]
                pidfile = self._pid_dir / f"{safe_cid}.pid"
                lines.append(f"echo $$ > {shlex.quote(str(pidfile))}")
                self.rt.reactive.register_external_pidfile(call_key, pidfile, allow_demote=True)
                self.rt.macro.enter_light()
            else:
                self.rt.macro.enter_qa()
            lines.append(cmd)
            wrapped = f"setsid -w bash -c {shlex.quote(chr(10).join(lines))}"
            with self._lock:
                self._active_calls[call_key] = {
                    "session_id": sess.session_id, "agent_id": sess.agent_id,
                    "task_group": sess.task_group, "call_id": call_id, "tool_name": tool_name,
                    "command": cmd, "req": None, "pred": None, "lane": "qa" if is_qa else "fast_reactive",
                    "pred_heavy": False, "scaling_class": "blind", "pred_source": "rubik_reactive",
                    "aligned_p": None, "predict_us": 0.0, "hook_overhead_ms": (time.monotonic() - t0) * 1000.0,
                    "queue_wait_ms": 0.0, "t_arrive": t0, "t_admit": time.monotonic(),
                    "held_tokens": 0, "macro_kind": "qa" if is_qa else "light", "pidfile": pidfile,
                    "holds_fifo": False,
                }
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": {**tool_input, "command": wrapped},
                }
            }

        return super()._handle_hook(sess, payload)

    def _finalize_call(self, call_key: str, failed: bool) -> None:
        with self._lock:
            st = self._active_calls.get(call_key)
            holds_fifo = bool(st.get("holds_fifo", False)) if st else False
        try:
            super()._finalize_call(call_key, failed=failed)
        finally:
            if holds_fifo and self._global_fifo_sem is not None:
                self._global_fifo_sem.release()


def run_phase_shift_policy(
    *,
    policy: dict[str, Any],
    cpus: list[int],
    numa_node: int,
    mem_gib: float,
    claude_bin: str,
) -> dict[str, Any]:
    pid = policy["id"]
    is_full_family = pid in ("agentos_full", "ablation_no_align", "ablation_no_macro", "ablation_no_calib")
    enable_pred = is_full_family
    enable_align = is_full_family and (pid != "ablation_no_align")
    enable_macro = (is_full_family and pid != "ablation_no_macro") or (pid == "rubik_style_reactive")
    enable_calib = is_full_family and (pid != "ablation_no_calib")
    enable_mem_bp = is_full_family
    enable_reactive = is_full_family or (pid == "rubik_style_reactive")

    with tempfile.TemporaryDirectory(prefix=f"phaseshift_{pid}_") as td:
        tdp = Path(td)
        # Stage all real cross-ecosystem build/test workspaces BEFORE starting timed clock
        cpp_p2 = [ew.stage_cpp_ninja_build(tdp / f"cpp_p2_{i}", n_units=14) for i in range(4)]
        go_p2 = [ew.stage_go_test_module(tdp / f"go_p2_{i}", n_pkgs=14, iters=240000) for i in range(4)]
        node_p2 = [ew.stage_node_test_suite(tdp / f"node_p2_{i}", n_files=20, rounds=22000) for i in range(4)]
        zstd_p2 = [ew.stage_zstd_compress(tdp / f"zstd_p2_{i}", size_mib=32) for i in range(2)]

        cpp_p3 = [ew.stage_cpp_ninja_build(tdp / f"cpp_p3_{i}", n_units=12) for i in range(4)]
        go_p3 = [ew.stage_go_test_module(tdp / f"go_p3_{i}", n_pkgs=12, iters=200000) for i in range(2)]
        node_p3 = [ew.stage_node_test_suite(tdp / f"node_p3_{i}", n_files=16, rounds=18000) for i in range(2)]

        # Warm Go stdlib cache once cleanly before timing
        subprocess.run([ew.GO_BIN, "test", "-count=1", "./..."], cwd=go_p2[0].ws, env=go_p2[0].env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        for w in cpp_p2 + zstd_p2 + cpp_p3:
            w.pre_run_clean()

        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=mem_gib,
            pids_max=32768,
            reactive_trigger_s=0.25,
            enable_prediction=enable_pred,
            enable_alignment=enable_align,
            enable_macro_reclaim=enable_macro,
            enable_reactive_fallback=enable_reactive,
            enable_online_calibration=enable_calib,
            enable_memory_backpressure=enable_mem_bp,
            prefix=f"agentos_ps_{pid[:6]}",
        )
        # Apply fixed static cpuset partitions for static baselines
        if pid == "static_qa_heavy":
            (rt.domain.qa_lane / "cpuset.cpus").write_text(format_cpu_list(cpus[:8]) + "\n", encoding="utf-8")
            rt.domain.set_heavy_cpus(cpus[8:])
        elif pid == "static_code_heavy":
            (rt.domain.qa_lane / "cpuset.cpus").write_text(format_cpu_list(cpus[:2]) + "\n", encoding="utf-8")
            rt.domain.set_heavy_cpus(cpus[2:])
        elif pid == "rubik_style_reactive":
            # Rubik has NO gateway LLM_INFLIGHT hook: patch enter_llm_wait to no-op on this runtime!
            rt.enter_llm_wait = lambda *a, **kw: None  # type: ignore[method-assign]
            rt.exit_llm_wait = lambda *a, **kw: None  # type: ignore[method-assign]

        ret_pool: ManagedRetrievalPool | None = None
        gw: PolicyGateway | None = None
        try:
            ret_cg = rt.domain.qa_lane if pid != "os_shared" and pid != "global_fifo_k8" else rt.domain.fast_lane
            ret_pool = ManagedRetrievalPool(
                qa_cgroup=ret_cg,
                qa_python=DEFAULT_QA_PYTHON,
                qa_data=DEFAULT_QA_DATA,
                out_dir=tdp / "retrieval",
                num_workers=8,
            )
            ret_pool.start()
            gw = PolicyGateway(rt, policy_id=pid)

            real_qa_tasks = json.loads((DEFAULT_QA_DATA / "tasks.json").read_text(encoding="utf-8"))
            qa_queries = [
                "Burning Man festival Nevada desert",
                "Martin Odegaard Norwegian football",
                "One Big Hapa Family documentary",
                "Ballota flowering plants mint family",
                "David Starfire Black Rock City",
                "Myosotis forget me not genus",
                "Tippeligaen youngest player record",
                "black rock city annual art gathering",
            ]
            staged: list[dict[str, Any]] = []

            # --- PHASE 1 + PHASE 3: 8 QA Agents (active in Phase 1 -> 10s LLM_INFLIGHT in Phase 2 -> wakes up in Phase 3!) ---
            for i in range(8):
                wroot = tdp / f"qa_{i}"
                ws = wroot / "workspace"
                ws.mkdir(parents=True)
                shutil.copyfile(SEARCH_CLIENT, ws / "search.py")
                real_tid = str(real_qa_tasks[i % len(real_qa_tasks)]["id"])
                (ws / "connection.json").write_text(json.dumps({"url": ret_pool.url, "task_id": real_tid}), encoding="utf-8")
                sid = f"ps_qa_{i}"
                turns = build_scripted_turns([
                    # Phase 1 burst (t ~ 2..7s)
                    (0.10, [("Bash", {"command": f'python search.py "{qa_queries[i % len(qa_queries)]}"'})]),
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 1) % len(qa_queries)]}"'})]),
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 2) % len(qa_queries)]}"'})]),
                    # Phase 2: 9.0s remote LLM thinking -> gateway LLM_INFLIGHT proactive core reclaim!
                    (9.00, [("Bash", {"command": f'python search.py "{qa_queries[(i + 3) % len(qa_queries)]}"'})]),
                    # Phase 3 burst colliding with heavy builds!
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 4) % len(qa_queries)]}"'})]),
                    (0.15, [("Bash", {"command": f'python search.py "{qa_queries[(i + 5) % len(qa_queries)]}"'})]),
                ], id_prefix=sid)
                surl = gw.register_session(SessionSpec(sid, sid, "qa", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, surl)
                staged.append({
                    "sid": sid, "phase": "p1_p3_qa", "task_group": "qa", "ws": ws,
                    "profile": wroot / "profile", "settings": sp, "sess_url": surl,
                    "arrival_s": i * 0.12,
                    "env": {"PATH": f"{DEFAULT_QA_PYTHON.parent}:/usr/bin:/bin", "QA_RUN_ID": sid},
                    "launch_cg": (rt.domain.qa_lane if pid not in ("os_shared", "global_fifo_k8") else rt.domain.fast_lane),
                })

            # --- PHASE 1: 4 Light Inspect Agents (must stay fast even when Phase 2 starts) ---
            for i in range(4):
                wroot = tdp / f"light_{i}"
                ws = wroot / "workspace"
                ws.mkdir(parents=True)
                (ws / "README.md").write_text("agentos phase shift check\n" * 50, encoding="utf-8")
                sid = f"ps_light_{i}"
                turns = build_scripted_turns([
                    (0.10, [("Bash", {"command": "ls -la && wc -l README.md"})]),
                    (8.50, [("Bash", {"command": "grep -c agentos README.md"})]),
                    (4.00, [("Bash", {"command": "ls -la && head -n 5 README.md"})]),
                ], id_prefix=sid)
                surl = gw.register_session(SessionSpec(sid, sid, "light", turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, surl)
                staged.append({
                    "sid": sid, "phase": "p1_p3_light", "task_group": "light", "ws": ws,
                    "profile": wroot / "profile", "settings": sp, "sess_url": surl,
                    "arrival_s": 0.4 + i * 0.2, "env": {}, "launch_cg": rt.domain.fast_lane,
                })

            # --- PHASE 2 (t ~ 7.5s launch -> hits at t ~ 10s during QA LLM_INFLIGHT!): 14 Heavy + 2 Unknown ---
            def _add_heavy(sid: str, phase: str, grp: str, ws: Path, cmds: list[tuple[float, str]], arr: float) -> None:
                wroot = tdp / f"meta_{sid}"
                wroot.mkdir()
                turns = build_scripted_turns([(d, [("Bash", {"command": c})]) for d, c in cmds], id_prefix=sid)
                surl = gw.register_session(SessionSpec(sid, sid, grp, turns))
                sp = wroot / "settings.json"
                _write_claude_settings(sp, surl)
                staged.append({
                    "sid": sid, "phase": phase, "task_group": grp, "ws": ws,
                    "profile": wroot / "profile", "settings": sp, "sess_url": surl,
                    "arrival_s": arr, "env": {}, "launch_cg": rt.domain.fast_lane,
                })

            for i, w in enumerate(cpp_p2):
                _add_heavy(f"p2_cpp_{i}", "p2_heavy", "cpp", w.ws, [(0.05, str(ew.NINJA_BIN))], 7.0 + i * 0.12)
            for i, w in enumerate(go_p2):
                _add_heavy(f"p2_go_{i}", "p2_heavy", "go", w.ws, [(0.05, f"{ew.GO_BIN} test -count=1 ./...")], 7.1 + i * 0.12)
            for i, w in enumerate(node_p2):
                _add_heavy(f"p2_node_{i}", "p2_heavy", "node", w.ws, [(0.05, f"{ew.NODE_BIN} --test tests/*.test.mjs")], 7.2 + i * 0.12)
            for i, w in enumerate(zstd_p2):
                argv0, _ = w.build_cmd(None)
                _add_heavy(f"p2_zstd_{i}", "p2_heavy", "zstd", w.ws, [(0.05, shlex.join(argv0))], 7.3 + i * 0.15)

            # 2 Unknown black-box scripts in Phase 2 (1st call demoted -> 2nd call self-calibrated in Phase 3!)
            for i in range(2):
                ws = tdp / f"unk_p2_{i}" / "workspace"
                ws.mkdir(parents=True)
                sc = ws / "opaque_eval.sh"
                sc.write_text("#!/usr/bin/env bash\npython3 -c 'import math; print(sum(math.isqrt(i*i+5) for i in range(18000000)))'\n", encoding="utf-8")
                sc.chmod(0o755)
                _add_heavy(f"p2_unk_{i}", "p2_p3_unk", "unknown", ws, [(0.10, "./opaque_eval.sh"), (5.00, "./opaque_eval.sh")], 7.5 + i * 0.8)

            # --- PHASE 3 (t ~ 13.5s launch -> collides directly with waking QA agents!): 8 Heavy Agents ---
            for i, w in enumerate(cpp_p3):
                _add_heavy(f"p3_cpp_{i}", "p3_heavy", "cpp", w.ws, [(0.05, str(ew.NINJA_BIN))], 13.5 + i * 0.15)
            for i, w in enumerate(go_p3):
                _add_heavy(f"p3_go_{i}", "p3_heavy", "go", w.ws, [(0.05, f"{ew.GO_BIN} test -count=1 ./...")], 13.6 + i * 0.15)
            for i, w in enumerate(node_p3):
                _add_heavy(f"p3_node_{i}", "p3_heavy", "node", w.ws, [(0.05, f"{ew.NODE_BIN} --test tests/*.test.mjs")], 13.7 + i * 0.15)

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
                        prompt="Run the requested checks.",
                        extra_env=item["env"],
                        tools="Bash",
                        timeout_s=240.0,
                    )
                finally:
                    gw.cleanup_session(item["sid"])
                return {"sid": item["sid"], "phase": item["phase"], "task_group": item["task_group"], **res}

            with ThreadPoolExecutor(max_workers=len(staged)) as ex:
                outcomes = list(ex.map(_run_one, staged))
            makespan_s = time.monotonic() - t0
            ret_stats = _summarize_ret_records(ret_pool.drain_trial_telemetry())
            tel = rt.telemetry.summary()
            recs = gw.call_records

            qa_recs = [r for r in recs if r.task_group == "qa"]
            light_recs = [r for r in recs if r.task_group == "light"]
            heavy_recs = [r for r in recs if r.task_group not in ("qa", "light")]
            unk_recs = [r for r in recs if "opaque_eval.sh" in r.command]

            cli_fail = sum(1 for o in outcomes if o["returncode"] != 0)
            tool_fail = sum(1 for r in recs if r.failed)
            qa_walls = [o["wall_s"] for o in outcomes if o["task_group"] == "qa"]
            heavy_walls = [o["wall_s"] for o in outcomes if o["task_group"] not in ("qa", "light")]

            return {
                "policy": pid,
                "label": policy["label"],
                "group": policy["group"],
                "n_claude_agents": len(outcomes),
                "cli_failed": cli_fail,
                "tool_failed": tool_fail,
                "oom_kills": tel["oom_kills"],
                "escapes": tel["affinity_escapes"],
                "makespan_s": round(makespan_s, 3),
                "qa_agent_mean_s": round(statistics.mean(qa_walls), 3),
                "heavy_agent_mean_s": round(statistics.mean(heavy_walls), 3),
                "qa_bash_p95_ms": round(pct([r.wall_s * 1000 for r in qa_recs], 95), 1),
                "light_bash_p95_ms": round(pct([r.wall_s * 1000 for r in light_recs], 95), 1),
                "heavy_bash_mean_s": round(statistics.mean(r.wall_s for r in heavy_recs), 3) if heavy_recs else 0.0,
                "ret_http_p95_ms": ret_stats["p95_ms"],
                "ret_errors": ret_stats["errors"],
                "peak_ram_gib": round(tel["peak_mem_mib"] / 1024.0, 3),
                "peak_pids": tel["peak_pids"],
                "cpu_s": tel["cpu_s"],
                "cpu_psi_pct": tel["cpu_psi_some_pct"],
                "mem_psi_pct": tel["mem_psi_some_pct"],
                "hook_p95_ms": round(pct([r.hook_overhead_ms for r in recs], 95), 3),
                "reactive_demotions": rt.reactive.demotion_count,
                "macro_reconfigs": rt.macro.reconfig_count,
                "llm_reclaims": rt.macro.proactive_reclaim_count,
                "backpressure_events": rt.parallel_gate.backpressure_events,
                "unknown_trace": [
                    {"agent": r.agent_id, "lane": r.lane, "source": r.prediction_source, "demoted": r.demoted, "wall_s": r.wall_s}
                    for r in unk_recs
                ],
            }
        finally:
            if gw is not None:
                gw.close()
            if ret_pool is not None:
                ret_pool.stop()
            rt.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpus", type=str, required=True)
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--mem-gib", type=float, default=12.0)
    p.add_argument("--policies", nargs="+", default=[x["id"] for x in POLICIES])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runtime" / "out" / "phase_shift_36claude_16c")
    args = p.parse_args()

    cpus = parse_cpu_range(args.cpus)
    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found")
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pol_map = {x["id"]: x for x in POLICIES}
    selected = [pol_map[pid] for pid in args.policies]
    results: list[dict[str, Any]] = []

    print(f"=== Step 3: 36 Real Claude Code ({claude_ver}) Phase-Shift Benchmark (16c, {args.mem_gib} GiB RAM) ===", flush=True)
    for pol in selected:
        print(f"\n>>> Running [{pol['id']}] {pol['label']} ...", flush=True)
        r = run_phase_shift_policy(
            policy=pol, cpus=cpus, numa_node=args.numa_node, mem_gib=args.mem_gib, claude_bin=claude_bin
        )
        results.append(r)
        print(
            f"    done: fail(cli={r['cli_failed']},tool={r['tool_failed']}) OOM={r['oom_kills']} "
            f"mk={r['makespan_s']}s QA_P95={r['qa_bash_p95_ms']}ms Light_P95={r['light_bash_p95_ms']}ms "
            f"Ret_P95={r['ret_http_p95_ms']}ms HeavyMean={r['heavy_bash_mean_s']}s "
            f"RAM={r['peak_ram_gib']}G PIDs={r['peak_pids']} cPSI={r['cpu_psi_pct']}% mPSI={r['mem_psi_pct']}% "
            f"BP={r['backpressure_events']} demote={r['reactive_demotions']} reclaim={r['llm_reclaims']}",
            flush=True,
        )

    out_json = args.out_dir / "phase_shift_summary.json"
    out_json.write_text(
        json.dumps({"claude_version": claude_ver, "cpus": cpus, "mem_gib": args.mem_gib, "results": results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
