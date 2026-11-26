#!/usr/bin/env python3
"""Runner for Experiment 4 (Oracle vs Baselines vs Reactive-Only) + Experiment 5b (Noise Tolerance).

Executes real multi-step HotpotQA (real 4-worker BM25+FAISS pool), BigCodeBench, and SWE-rebench
Agent trajectories on a fixed 6-physical-core delegated cgroup v2 domain (NUMA 1, zero swap).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import cgroup_tier

HERE = Path(__file__).resolve().parent
EXP2_DIR = HERE.parent / "exp2_static_drift"
EXP5A_DIR = HERE.parent / "exp5a_predictability"
ENTER_CGROUP = EXP2_DIR / "enter_cgroup.py"
DEFAULT_QUALIFIED = EXP2_DIR / "out" / "qualify-146" / "qualified-pool.json"
DEFAULT_DATASET_5A = EXP5A_DIR / "out" / "dataset.jsonl"
DEFAULT_QA_PYTHON = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/.venv/bin/python")
DEFAULT_QA_DATA = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/data/wiki100k-hotpot128-20261019-v1")

THREAD_CAP_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))
if str(EXP5A_DIR) not in sys.path:
    sys.path.insert(0, str(EXP5A_DIR))
import extract_dataset as exp5a_extract  # noqa: E402
from retrieval_pool import ManagedRetrievalPool  # noqa: E402
import trace_runner as exp2_runner  # noqa: E402


POLICIES: dict[str, dict[str, Any]] = {
    # --- Exp 4 Canonical Policies ---
    "os_shared": {"group": "exp4", "label": "OS 共享 (6核无控)", "kind": "os_shared"},
    "static_fifo_cap4": {"group": "exp4", "label": "全局 FIFO 限并发 (K=4)", "kind": "static_fifo", "cap": 4},
    "macro_only": {"group": "exp4", "label": "仅宏观动态预算 (无微观控制)", "kind": "macro_only"},
    "reactive_only": {"group": "exp4", "label": "纯事后反馈 (Reactive 250ms)", "kind": "reactive_only", "trigger_s": 0.25},
    "two_tier_oracle": {"group": "both", "label": "两级 Oracle (0%误差)", "kind": "two_tier", "predictor": "oracle", "err": 0.0, "fallback": True, "trigger_s": 0.25},
    "two_tier_real_t1": {"group": "exp4", "label": "两级实用版 (5a T1规则)", "kind": "two_tier", "predictor": "t1_rule", "err": 0.0, "fallback": True, "trigger_s": 0.25},
    # --- Exp 5b Error-Tolerance Sweep ---
    "two_tier_err10_fb": {"group": "exp5b", "label": "两级 (10%错判+兜底)", "kind": "two_tier", "predictor": "oracle", "err": 0.10, "fallback": True, "trigger_s": 0.25},
    "two_tier_err20_fb": {"group": "exp5b", "label": "两级 (20%错判+兜底)", "kind": "two_tier", "predictor": "oracle", "err": 0.20, "fallback": True, "trigger_s": 0.25},
    "two_tier_err30_fb": {"group": "exp5b", "label": "两级 (30%错判+兜底)", "kind": "two_tier", "predictor": "oracle", "err": 0.30, "fallback": True, "trigger_s": 0.25},
    "two_tier_err20_nofb": {"group": "exp5b", "label": "两级 (20%错判无兜底)", "kind": "two_tier", "predictor": "oracle", "err": 0.20, "fallback": False, "trigger_s": 0.25},
}


class FifoGate:
    """Strict FIFO concurrency semaphore."""

    def __init__(self, cap: int) -> None:
        self._cap = cap
        self._in_use = 0
        self._waiters: deque[threading.Event] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        ev: threading.Event | None = None
        with self._lock:
            if self._in_use < self._cap and not self._waiters:
                self._in_use += 1
                return
            ev = threading.Event()
            self._waiters.append(ev)
        ev.wait()

    def release(self) -> None:
        with self._lock:
            if self._waiters:
                self._waiters.popleft().set()
            else:
                self._in_use -= 1


def lane_cpu_mapping(policy_name: str, cpus6: list[int]) -> dict[str, list[int]]:
    ordered = sorted(cpus6)
    kind = POLICIES[policy_name]["kind"]
    if kind in ("os_shared", "static_fifo"):
        return {"qa": ordered, "fast": ordered, "heavy": ordered}
    # Work-conserving macro fence: QA & light fast-lane can use all 6 cores when heavy is quiet,
    # while heavy/code fence is strictly bounded to the upper 3 physical cores (preserving 3 clean cores).
    half = len(ordered) // 2
    return {"qa": ordered, "fast": ordered, "heavy": ordered[half:]}


def inject_prediction_noise(true_heavy: bool, err_rate: float, call_key: str, seed: int) -> bool:
    """Deterministic per-call bidirectional flip with exact probability err_rate."""
    if err_rate <= 0.0:
        return true_heavy
    h = hashlib.sha256(f"{seed}:{call_key}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    return (not true_heavy) if (u < err_rate) else true_heavy


def apply_thread_cap(env: dict[str, str], cap: int | None) -> dict[str, str]:
    out = dict(env)
    for k in THREAD_CAP_ENV_KEYS:
        out.pop(k, None)
    if cap is not None:
        for k in THREAD_CAP_ENV_KEYS:
            out[k] = str(cap)
    return out


def load_oracle_labels(dataset_path: Path) -> dict[tuple[str, str], bool]:
    """Load recorded per-call ground-truth heavy labels from Exp 5a dataset."""
    labels: dict[tuple[str, str], bool] = {}
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["family"] == "hotpotqa":
                labels[(r["instance_id"], r["tool_use_id"])] = False
            else:
                cpu = r["cpu_s"] if r["cpu_s"] is not None else 0.0
                ccls = r["pre_exec"]["cmd_class"]
                is_heavy = (cpu >= 1.5) or (ccls in ("test_runner", "python_exec") and r["duration_s"] >= 0.25)
                labels[(r["instance_id"], r["tool_use_id"])] = bool(is_heavy)
    return labels


def build_schedule(
    qualified_by_fam: dict[str, list[dict[str, Any]]],
    fam_counts: dict[str, int],
    arrival_span_s: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for fam in ("qa", "bcb", "swe"):
        need = fam_counts[fam]
        avail = sorted(qualified_by_fam[fam], key=lambda x: x["instance_id"])
        pool = list(avail)
        rng.shuffle(pool)
        if len(pool) < need:
            raise ValueError(f"Need {need} {fam} tasks, only {len(pool)} qualified")
        for entry in pool[:need]:
            items.append({"family": fam, "instance_id": entry["instance_id"], "source": entry["source"]})
    rng.shuffle(items)
    times = sorted(rng.uniform(0.0, arrival_span_s) for _ in range(len(items)))
    if times:
        t0 = times[0]
        times = [t - t0 for t in times]
    return [
        {"slot": i, "arrival_s": round(arr_t, 4), **it}
        for i, (it, arr_t) in enumerate(zip(items, times))
    ]


class InflightTracker:
    """Thread-safe active concurrency tracker for shared-service (QA) queue depth audit across ALL policies."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cur = 0
        self.peak = 0
        self._samples: list[int] = []

    def enter(self) -> None:
        with self._lock:
            self._cur += 1
            if self._cur > self.peak:
                self.peak = self._cur
            self._samples.append(self._cur)

    def exit(self) -> None:
        with self._lock:
            self._cur = max(0, self._cur - 1)

    def mean(self) -> float:
        with self._lock:
            return (sum(self._samples) / len(self._samples)) if self._samples else 0.0


class DynamicMacroReclaimer:
    """Work-conserving macro controller: protects QA/light cores proportionally when active, reclaims all cores when idle."""

    def __init__(self, domain: cgroup_tier.TwoTierCgroupDomain, cpus: list[int], poll_s: float = 0.05) -> None:
        self.domain = domain
        self.cpus = sorted(cpus)
        self.poll_s = poll_s
        self._lock = threading.Lock()
        self._qa_active = 0
        self._light_active = 0
        self._current_heavy = list(self.cpus[len(self.cpus) // 2 :])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.reconfig_count = 0

    def enter_qa(self) -> None:
        with self._lock:
            self._qa_active += 1

    def exit_qa(self) -> None:
        with self._lock:
            self._qa_active = max(0, self._qa_active - 1)

    def enter_light(self) -> None:
        with self._lock:
            self._light_active += 1

    def exit_light(self) -> None:
        with self._lock:
            self._light_active = max(0, self._light_active - 1)

    def _desired_heavy_cpus(self) -> list[int]:
        with self._lock:
            qa = self._qa_active
            lt = self._light_active
        n = len(self.cpus)
        if n <= 6:
            if qa >= 2:
                return self.cpus[n // 2 :]
            if qa >= 1 or lt >= 1:
                return self.cpus[max(1, n // 3) :]
            return list(self.cpus)
        # Proportional work-conserving reservation for larger multi-core hosts (e.g. 16 cores):
        # reserve up to N/2 clean cores smoothly based on live QA + light demand; reclaim 100% when idle.
        max_res = n // 2
        lt_res = 2 if lt >= 4 else (1 if lt >= 1 else 0)
        reserve = min(max_res, qa * 2 + lt_res)
        return self.cpus[reserve:] if reserve > 0 else list(self.cpus)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        heavy_cpuset = self.domain.lanes["heavy"] / "cpuset.cpus"
        while not self._stop.is_set():
            desired = self._desired_heavy_cpus()
            if desired != self._current_heavy:
                try:
                    heavy_cpuset.write_text(cgroup_tier.format_cpu_list(desired) + "\n", encoding="utf-8")
                    self._current_heavy = desired
                    self.reconfig_count += 1
                except OSError:
                    pass
            self._stop.wait(self.poll_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


class ReactiveMonitor:
    """Real background monitor polling active tool subprocesses every 100 ms and migrating long/burst pgids."""

    def __init__(self, heavy_cgroup: Path, trigger_s: float = 0.25, poll_s: float = 0.10) -> None:
        self.heavy_cgroup = heavy_cgroup
        self.trigger_s = trigger_s
        self.poll_s = poll_s
        self._lock = threading.Lock()
        self._active: dict[int, dict[str, Any]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.demotion_count = 0

    def start(self) -> None:
        self._thread.start()

    def register(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._active[proc.pid] = {"proc": proc, "start_s": time.monotonic(), "demoted": False}

    def unregister(self, pid: int) -> bool:
        with self._lock:
            info = self._active.pop(pid, None)
            return bool(info and info["demoted"])

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            to_migrate: list[int] = []
            with self._lock:
                for pid, info in list(self._active.items()):
                    if info["proc"].poll() is not None:
                        continue
                    if (now - info["start_s"]) >= self.trigger_s:
                        if not info["demoted"]:
                            info["demoted"] = True
                            self.demotion_count += 1
                        to_migrate.append(pid)
            for pgid in to_migrate:
                cgroup_tier.migrate_pgid_to_cgroup(pgid, self.heavy_cgroup)
            self._stop.wait(self.poll_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def execute_monitored_tool(
    step: exp2_runner.Step,
    family: str,
    ws: Path,
    env: dict[str, str],
    old_ws: str,
    policy_cfg: dict[str, Any],
    domain: cgroup_tier.TwoTierCgroupDomain,
    oracle_heavy: bool,
    global_gate: FifoGate | None,
    macro_reclaimer: DynamicMacroReclaimer | None,
    reactive_mon: ReactiveMonitor | None,
    qa_tracker: InflightTracker | None,
    noise_seed: int,
    call_key: str,
) -> dict[str, Any]:
    """Execute one real Agent tool step under the active policy, measuring wait, exec, and demotion."""
    args = exp2_runner.remap_paths(step.tool_input or {}, old_ws, str(ws))
    tname = step.tool_name
    kind = policy_cfg["kind"]

    # Determine predicted_heavy strictly for code families (QA retrieval stays on QA lane)
    if family == "qa":
        pred_heavy = False
    elif kind == "two_tier":
        if policy_cfg["predictor"] == "t1_rule":
            cmd_s = str(args.get("command") or "")
            pred_heavy = exp5a_extract.classify_command(tname, cmd_s) in ("test_runner", "python_exec")
        else:
            pred_heavy = inject_prediction_noise(oracle_heavy, policy_cfg["err"], call_key, noise_seed)
    else:
        pred_heavy = False

    t_arrive = time.monotonic()
    gate_used: FifoGate | None = None
    if kind == "static_fifo" and tname in ("Bash", "Grep"):
        gate_used = global_gate

    if gate_used is not None:
        gate_used.acquire()
    t_admit = time.monotonic()

    # Choose target cgroup lane & thread cap (NO artificial K_heavy=3 queue bottleneck!)
    track_qa = False
    track_light = False
    if family == "qa":
        target_cg = domain.lanes["qa"]
        tcap = None
        monitor_this = False
        track_qa = (tname == "Bash")
    elif kind in ("os_shared", "static_fifo"):
        target_cg = domain.lanes["fast"]
        tcap = None
        monitor_this = False
    elif kind == "macro_only":
        target_cg = domain.lanes["heavy"]
        tcap = None
        monitor_this = False
    elif kind == "reactive_only":
        target_cg = domain.lanes["fast"]
        tcap = None
        monitor_this = (tname == "Bash")
    elif kind == "two_tier":
        if pred_heavy:
            target_cg = domain.lanes["heavy"]
            tcap = 1
            monitor_this = False
        else:
            target_cg = domain.lanes["fast"]
            tcap = None
            monitor_this = bool(policy_cfg["fallback"] and tname == "Bash")
            track_light = (tname in ("Bash", "Grep"))
    else:
        raise ValueError(kind)

    if qa_tracker is not None and track_qa:
        qa_tracker.enter()
    if macro_reclaimer is not None:
        if track_qa:
            macro_reclaimer.enter_qa()
        if track_light:
            macro_reclaimer.enter_light()

    run_env = apply_thread_cap(env, tcap)
    rc = 0
    timed_out = False
    demoted = False
    err: str | None = None

    try:
        if tname == "Bash":
            command = str(args.get("command") or "")
            proc = subprocess.Popen(
                [sys.executable, str(ENTER_CGROUP), str(target_cg), str(ws), "/bin/bash", "--noprofile", "--norc", "-c", command],
                env=run_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            if monitor_this and reactive_mon is not None:
                reactive_mon.register(proc)
            try:
                _, stderr_b = proc.communicate(timeout=120.0)
                rc = proc.returncode
                if rc != 0 and not step.expected_failed:
                    err = stderr_b.decode("utf-8", errors="replace")[-220:]
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = -9
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5.0)
                err = "timeout>120s"
            finally:
                if monitor_this and reactive_mon is not None:
                    demoted = reactive_mon.unregister(proc.pid)

        elif tname == "Grep":
            pattern = str(args.get("pattern") or "")
            raw_path = args.get("path")
            target = str(exp2_runner._safe_local_path(raw_path, ws)) if raw_path else str(ws)
            rg_bin = shutil.which("rg") or "grep"
            cmd = [rg_bin, "--no-heading", "--color", "never", "-n", "--", pattern, target] if rg_bin.endswith("rg") else ["grep", "-rn", "--", pattern, target]
            proc = subprocess.run(
                [sys.executable, str(ENTER_CGROUP), str(target_cg), str(ws), *cmd],
                env=run_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30.0,
            )
            rc = 0 if proc.returncode in (0, 1) else proc.returncode

        elif tname == "Read":
            fp = exp2_runner._safe_local_path(str(args.get("file_path") or ""), ws)
            _ = fp.read_bytes()

        elif tname == "Write":
            fp = exp2_runner._safe_local_path(str(args.get("file_path") or ""), ws)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(str(args.get("content") or ""), encoding="utf-8")

        elif tname == "Edit":
            fp = exp2_runner._safe_local_path(str(args.get("file_path") or ""), ws)
            old_s = str(args.get("old_string") or "")
            new_s = str(args.get("new_string") or "")
            replace_all = bool(args.get("replace_all", False))
            text = fp.read_text(encoding="utf-8")
            if old_s and old_s in text:
                updated = text.replace(old_s, new_s) if replace_all else text.replace(old_s, new_s, 1)
                fp.write_text(updated, encoding="utf-8")

        elif tname == "Glob":
            import glob as pyglob
            pattern = str(args.get("pattern") or "*")
            raw_path = args.get("path")
            base = exp2_runner._safe_local_path(raw_path, ws) if raw_path else ws
            _ = list(pyglob.glob(str(base / pattern), recursive=True))

    except Exception as exc:
        rc = -1
        err = repr(exc)
    finally:
        if qa_tracker is not None and track_qa:
            qa_tracker.exit()
        if macro_reclaimer is not None:
            if track_qa:
                macro_reclaimer.exit_qa()
            if track_light:
                macro_reclaimer.exit_light()
        if gate_used is not None:
            gate_used.release()

    t_end = time.monotonic()
    return {
        "tool_name": tname,
        "tool_use_id": step.tool_use_id,
        "oracle_heavy": oracle_heavy,
        "predicted_heavy": pred_heavy,
        "demoted": demoted,
        "wait_s": max(0.0, t_admit - t_arrive),
        "exec_s": max(0.0, t_end - t_admit),
        "total_s": max(0.0, t_end - t_arrive),
        "returncode": rc,
        "timed_out": timed_out,
        "ok": (not timed_out) and (rc == 0 or step.expected_failed) and (err is None),
        "error": err,
    }


def run_one_trial(
    domain: cgroup_tier.TwoTierCgroupDomain,
    retrieval_pool: ManagedRetrievalPool,
    specs: list[exp2_runner.TaskSpec],
    schedule: list[dict[str, Any]],
    oracle_labels: dict[tuple[str, str], bool],
    policy_name: str,
    cpus: list[int],
    fifo_cap: int,
    delay_scale: float,
    repeat: int,
) -> dict[str, Any]:
    cfg = POLICIES[policy_name]
    lmap = lane_cpu_mapping(policy_name, cpus)
    domain.configure_lanes(lmap)

    global_gate = FifoGate(fifo_cap) if cfg["kind"] == "static_fifo" else None
    need_macro = cfg["kind"] in ("macro_only", "reactive_only", "two_tier")
    macro_reclaimer = DynamicMacroReclaimer(domain, cpus) if need_macro else None
    need_mon = (cfg["kind"] == "reactive_only") or (cfg["kind"] == "two_tier" and cfg["fallback"])
    reactive_mon = ReactiveMonitor(domain.lanes["heavy"], trigger_s=cfg.get("trigger_s", 0.25)) if need_mon else None
    qa_tracker = InflightTracker()

    noise_seed = 20261124 + repeat * 1009

    with tempfile.TemporaryDirectory(prefix=f"exp4_{policy_name}_r{repeat}_") as td:
        td_path = Path(td)
        # Pre-stage all fresh workspaces BEFORE trial clock starts (zero staging bias!)
        staged: list[tuple[Path, Path, dict[str, str]]] = [
            exp2_runner.stage_workspace(spec, td_path / f"task_{i:03d}", retrieval_pool.url if spec.family == "qa" else None)
            for i, spec in enumerate(specs)
        ]

        auditor = cgroup_tier.TrialAuditor(domain, lmap)
        retrieval_pool.reset_trial_telemetry()
        if macro_reclaimer is not None:
            macro_reclaimer.start()
        if reactive_mon is not None:
            reactive_mon.start()
        auditor.start()
        t_trial0 = time.monotonic()

        task_results: list[dict[str, Any]] = [{} for _ in specs]

        def run_task(idx: int) -> None:
            spec = specs[idx]
            ws, _tmp, env = staged[idx]
            arr_s = schedule[idx]["arrival_s"]
            rem = (t_trial0 + arr_s) - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            t_start = time.monotonic() - t_trial0
            tool_recs: list[dict[str, Any]] = []
            model_wait_s = 0.0
            for s_idx, st in enumerate(spec.steps):
                if st.kind == "model_wait":
                    d = st.duration_s * delay_scale
                    if d > 0:
                        time.sleep(d)
                    model_wait_s += d
                else:
                    o_heavy = oracle_labels.get((spec.instance_id, st.tool_use_id), False)
                    ckey = f"{spec.instance_id}:{st.tool_use_id}:{s_idx}"
                    r = execute_monitored_tool(
                        step=st,
                        family=spec.family,
                        ws=ws,
                        env=env,
                        old_ws=spec.original_workspace,
                        policy_cfg=cfg,
                        domain=domain,
                        oracle_heavy=o_heavy,
                        global_gate=global_gate,
                        macro_reclaimer=macro_reclaimer,
                        reactive_mon=reactive_mon,
                        qa_tracker=qa_tracker,
                        noise_seed=noise_seed,
                        call_key=ckey,
                    )
                    tool_recs.append(r)
            t_end = time.monotonic() - t_trial0
            tool_total = sum(r["total_s"] for r in tool_recs)
            tool_wait = sum(r["wait_s"] for r in tool_recs)
            task_results[idx] = {
                "slot": idx,
                "family": spec.family,
                "instance_id": spec.instance_id,
                "arrival_s": arr_s,
                "start_s": t_start,
                "end_s": t_end,
                "e2e_s": max(0.0, t_end - arr_s),
                "model_wait_s": model_wait_s,
                "tool_total_s": tool_total,
                "tool_wait_s": tool_wait,
                "ok": all(r["ok"] for r in tool_recs),
                "tools": tool_recs,
            }

        with ThreadPoolExecutor(max_workers=len(specs)) as ex:
            futs = [ex.submit(run_task, i) for i in range(len(specs))]
            for f in futs:
                f.result()

        makespan_s = time.monotonic() - t_trial0
        if reactive_mon is not None:
            reactive_mon.stop()
        if macro_reclaimer is not None:
            macro_reclaimer.stop()
        tsum = auditor.stop()
        ret_recs = retrieval_pool.drain_trial_telemetry()
        ret_lats = sorted(float(r["latency_s"]) for r in ret_recs if r.get("status") == 200)
        ret_summary = {
            "count": len(ret_recs),
            "errors": sum(1 for r in ret_recs if r.get("status") != 200),
            "mean_s": (sum(ret_lats) / len(ret_lats)) if ret_lats else 0.0,
            "p50_s": ret_lats[min(len(ret_lats) - 1, int(0.50 * (len(ret_lats) - 1)))] if ret_lats else 0.0,
            "p95_s": ret_lats[min(len(ret_lats) - 1, int(0.95 * (len(ret_lats) - 1)))] if ret_lats else 0.0,
            "max_s": ret_lats[-1] if ret_lats else 0.0,
            "peak_qa_inflight": qa_tracker.peak,
            "mean_qa_inflight": qa_tracker.mean(),
        }

    all_ok = all(t["ok"] for t in task_results) and (len(tsum["affinity_escapes"]) == 0) and (tsum["root"]["oom_kills"] == 0)
    return {
        "policy": policy_name,
        "repeat": repeat,
        "makespan_s": makespan_s,
        "all_ok": all_ok,
        "reactive_demotions": reactive_mon.demotion_count if reactive_mon is not None else 0,
        "macro_reconfigs": macro_reclaimer.reconfig_count if macro_reclaimer is not None else 0,
        "telemetry": tsum,
        "retrieval": ret_summary,
        "tasks": task_results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qualified", type=Path, default=DEFAULT_QUALIFIED)
    p.add_argument("--dataset-5a", type=Path, default=DEFAULT_DATASET_5A)
    p.add_argument("--cpus", type=str, default="40-45", help="Physical CPUs on a single NUMA node (e.g. 6 or 16 cores)")
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--counts", type=str, default="8,24,16", help="qa,bcb,swe task counts (e.g. 8,24,16 or 24,54,32)")
    p.add_argument("--arrival-span", type=float, default=4.0)
    p.add_argument("--delay-scale", type=float, default=0.15)
    p.add_argument("--retrieval-workers", type=int, default=4)
    p.add_argument("--memory-max-gib", type=int, default=32)
    p.add_argument("--fifo-cap", type=int, default=0, help="Global FIFO concurrency cap (0 => auto max(4, 2*N//3))")
    p.add_argument("--policies", type=str, default="", help="Optional comma-separated policy subset (default: all)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cpus = cgroup_tier.parse_cpu_range(args.cpus)
    if len(cpus) < 4 or len(cpus) % 2 != 0:
        raise ValueError(f"Expected an even number >= 4 of physical CPUs, got {cpus}")
    fifo_cap = args.fifo_cap if args.fifo_cap > 0 else max(4, (len(cpus) * 2) // 3)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        fam_counts = {"qa": 4, "bcb": 10, "swe": 6}
        arr_span = 2.5
    else:
        c_parts = [int(x) for x in args.counts.split(",")]
        if len(c_parts) != 3:
            raise ValueError(f"--counts must be qa,bcb,swe, got {args.counts}")
        fam_counts = {"qa": c_parts[0], "bcb": c_parts[1], "swe": c_parts[2]}
        arr_span = args.arrival_span

    qdata = json.loads(args.qualified.read_text(encoding="utf-8"))
    schedule = build_schedule(qdata["qualified"], fam_counts=fam_counts, arrival_span_s=arr_span, seed=args.seed)
    oracle_labels = load_oracle_labels(args.dataset_5a)
    specs = [exp2_runner.extract_task_spec(item, str(DEFAULT_QA_PYTHON)) for item in schedule]

    policy_names = [x.strip() for x in args.policies.split(",") if x.strip()] if args.policies else list(POLICIES.keys())
    for pn in policy_names:
        if pn not in POLICIES:
            raise ValueError(f"Unknown policy: {pn}")
    t_all0 = time.monotonic()

    domain = cgroup_tier.TwoTierCgroupDomain.create(
        cpus, numa_node=args.numa_node, memory_max_gib=args.memory_max_gib, pids_max=32768, prefix="agentos_exp4"
    )
    root_path = str(domain.root)
    ret_dir = args.out / "retrieval-service"
    if ret_dir.exists():
        shutil.rmtree(ret_dir)
    ret_pool = ManagedRetrievalPool(
        qa_cgroup=domain.lanes["qa"],
        qa_python=DEFAULT_QA_PYTHON,
        qa_data=DEFAULT_QA_DATA,
        out_dir=ret_dir,
        num_workers=args.retrieval_workers,
    )

    trials: list[dict[str, Any]] = []
    try:
        print(f"Starting warm {args.retrieval_workers}-worker BM25+FAISS retrieval pool inside QA cgroup ({len(cpus)} cores)...", flush=True)
        ret_pool.start(ready_timeout_s=240.0)
        ret_pool.check_alive()
        print(f"Retrieval pool ready at {ret_pool.url}", flush=True)

        for rep in range(args.repeats):
            order = list(policy_names)
            if rep % 2 == 1:
                order.reverse()
            elif rep > 0:
                shift = (rep * 3) % len(order)
                order = order[shift:] + order[:shift]

            for pname in order:
                tr = run_one_trial(
                    domain=domain,
                    retrieval_pool=ret_pool,
                    specs=specs,
                    schedule=schedule,
                    oracle_labels=oracle_labels,
                    policy_name=pname,
                    cpus=cpus,
                    fifo_cap=fifo_cap,
                    delay_scale=args.delay_scale,
                    repeat=rep,
                )
                ret_pool.check_alive()
                trials.append(tr)
                tool_means = sum(t["tool_total_s"] for t in tr["tasks"]) / len(tr["tasks"])
                tool_p95 = sorted(t["tool_total_s"] for t in tr["tasks"])[int(0.95 * (len(tr["tasks"]) - 1))]
                code_lights = [
                    r["total_s"] * 1000.0
                    for t in tr["tasks"] if t["family"] != "qa"
                    for r in t["tools"] if not r["oracle_heavy"] and r["tool_name"] in ("Bash", "Grep")
                ]
                lp95 = sorted(code_lights)[min(len(code_lights) - 1, int(0.95 * (len(code_lights) - 1)))] if code_lights else 0.0
                rt = tr["telemetry"]["root"]
                print(
                    f"[rep={rep}] {pname:20s} mean={tool_means:5.2f}s p95={tool_p95:5.2f}s light95={lp95:6.1f}ms "
                    f"ret95={tr['retrieval']['p95_s']:.2f}s cpu={rt['cpu_s']:5.1f}s psi={rt['cpu_psi_some_frac']*100:4.1f}% "
                    f"mem={rt.get('peak_mem_mib',0):5.0f}M pids={rt.get('peak_pids',0):3d} ok={tr['all_ok']}",
                    flush=True,
                )
                # Persist incrementally so partial progress is never lost
                (args.out / "trials.json").write_text(json.dumps(trials, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        ret_pool.stop()
        domain.close()

    leftover = Path(root_path).exists()
    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpus": cpus,
        "n_cpus": len(cpus),
        "numa_node": args.numa_node,
        "retrieval_workers": args.retrieval_workers,
        "memory_max_gib": args.memory_max_gib,
        "fifo_cap": fifo_cap,
        "family_counts": fam_counts,
        "total_tasks": len(specs),
        "arrival_span_s": arr_span,
        "delay_scale": args.delay_scale,
        "repeats": args.repeats,
        "seed": args.seed,
        "smoke": args.smoke,
        "total_elapsed_s": time.monotonic() - t_all0,
        "cgroup_root": root_path,
        "cgroup_leftover": leftover,
        "schedule": schedule,
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if leftover:
        raise RuntimeError(f"Leftover cgroup detected: {root_path}")
    print(f"Experiment 4 + 5b finished cleanly in {meta['total_elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
