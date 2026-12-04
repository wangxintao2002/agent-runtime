"""Unified AgentOS Two-Tier Prediction-Guided Runtime Orchestrator.

Connects:
  1. `PreExecPredictor`        — sub-ms dual-target prediction + post-exec self-calibration
  2. `MacroBudgetController`   — demand-proportional clean-core reservation + proactive LLM-wait reclaim
  3. `AdaptiveParallelGate`    — demand-adaptive parallelism `p` + memory-watermark OOM backpressure
  4. `RuntimeCgroupDomain`     — delegated Linux cgroup v2 lanes (`qa`, `fast`, `heavy_shared`, `heavy_s*`)
  5. `parallelism`             — cross-ecosystem env & CLI parallelism-to-budget alignment
  6. `ReactiveFallbackMonitor` — 250ms process-group demotion guardian + per-call usage sampling
  7. `TelemetryCollector`      — 50ms 5-dimensional kernel resource & interference telemetry
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from runtime.cgroup_manager import RuntimeCgroupDomain, TelemetryCollector, read_kv_int
from runtime.macro_controller import MacroBudgetController
from runtime.models import ToolExecutionResult, ToolRequest, is_lc_group
from runtime.parallelism import align_argv, align_environment, align_shell_command
from runtime.predictor import PreExecPredictor
from runtime.reactive_fallback import ReactiveFallbackMonitor


ENTER_CGROUP = Path(__file__).resolve().with_name("enter_cgroup.py")


def default_heavy_slots(n_cpus: int) -> int:
    """First-principles concurrency slot width (~2 physical cores/slot at full load, min 2).

    Balances M/G/K heterogeneous queuing latency (prevents short builds from stalling long builds
    behind a narrow FIFO gate) with 1:1 thread-to-core alignment (`K * p == N` at saturation),
    while shrinking smoothly down to K=1 under tight memory backpressure:
      - 4c -> 2 slots (p=4 alone, p=2 at saturation)
      - 8c -> 4 slots (p=8 alone, p=4 for 2, p=2 at saturation)
      - 16c -> 8 slots (p=16 alone, p=8 for 2, p=4 for 4, p=2 at saturation)
      - 32c -> 16 slots (p=32 alone, ..., p=2 at saturation)
    """
    return max(2, n_cpus // 2)


def memory_backpressure_scale(mem_ratio: float) -> float:
    """Smooth kernel-watermark scaling factor in (0, 1] preventing OOM before OOM-kill strikes."""
    if mem_ratio < 0.65:
        return 1.0
    if mem_ratio < 0.78:
        return 0.75
    if mem_ratio < 0.88:
        return 0.45
    return 0.25


class AdaptiveParallelGate:
    """Demand-adaptive, memory-watermark-aware admission gate for true-parallel heavy tools.

    Avoids both extremes from first principles:
      - Low concurrency (1 lone agent on 16c): allocates full `p = heavy_budget` (zero negative optimization).
      - High concurrency (8+ agents colliding): bounds concurrent heavy workers to `k_cap` and divides
        `effective_tokens // peers` so total active threads stay ~1:1 with physical cores.
      - Tight memory (`memory.current / memory.max >= 0.65`): smoothly throttles both `k_cap` and `p`
        and applies admission backpressure so concurrent builds never trigger OOM-kill.
    """

    def __init__(
        self,
        max_slots: int,
        total_cpus: int,
        enable_memory_backpressure: bool = True,
        peer_window_s: float = 4.0,
        aging_rate: float = 1.0,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.total_cpus = max(1, int(total_cpus))
        self.enable_memory_backpressure = enable_memory_backpressure
        self.peer_window_s = peer_window_s
        self.aging_rate = max(0.0, float(aging_rate))

        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0
        self._allocated_tokens = 0
        self._waiters: dict[int, tuple[float, float]] = {}  # ticket -> (enqueue_ts, est_exec_s)
        self._next_ticket = 0
        self._recent_agents: dict[str, float] = {}  # agent_id -> last heavy timestamp
        self._llm_waiting: set[str] = set()
        self.backpressure_events = 0
        self.admitted_count = 0
        self.last_allocated_p = self.total_cpus

    def mark_llm_wait(self, agent_id: str, in_llm: bool) -> None:
        with self._cond:
            if in_llm:
                self._llm_waiting.add(agent_id)
            else:
                self._llm_waiting.discard(agent_id)

    def _live_local_peers_locked(self, now: float, agent_id: str) -> int:
        # Prune stale agents outside sliding window
        cutoff = now - self.peer_window_s
        stale = [aid for aid, ts in self._recent_agents.items() if ts < cutoff]
        for aid in stale:
            self._recent_agents.pop(aid, None)
        self._recent_agents[agent_id] = now
        # Count distinct non-LLM-waiting recent heavy agents
        return max(1, sum(1 for aid in self._recent_agents if aid not in self._llm_waiting))

    def _effective_limits(self, heavy_budget_cores: int, mem_ratio: float) -> tuple[int, int, float]:
        budget = max(1, int(heavy_budget_cores))
        m_scale = memory_backpressure_scale(mem_ratio) if self.enable_memory_backpressure else 1.0
        eff_tokens = max(1, int(round(budget * m_scale)))
        # Fundamental invariant: under normal memory, cap `k_cap <= eff_tokens // 2` so every admitted
        # true-parallel tool receives >= 2 cores and NEVER degenerates into serial `p=1` (Exp 6a).
        two_core_cap = max(1, eff_tokens // 2)
        if m_scale >= 0.99:
            # Abundant RAM (< 65%): core-saturating bounded concurrency (~75% of heavy budget, >= max_slots)
            # paired with Aging-SJF keeps all heavy cores utilized without thrashing light clean-core bursts.
            k_cap = max(self.max_slots, int(round(budget * 0.75)))
        elif m_scale >= 0.70:
            k_cap = max(1, min(self.max_slots, two_core_cap, int(round(self.max_slots * 0.75))))
        elif m_scale >= 0.40:
            k_cap = max(1, min(self.max_slots, two_core_cap, max(1, self.max_slots // 2)))
        else:
            # Emergency OOM brake (>= 88% memory): serialize to 1 heavy job with <= 2 parallel workers
            k_cap = 1
            eff_tokens = min(eff_tokens, 2)
        return eff_tokens, k_cap, m_scale

    def _is_best_waiter_locked(self, ticket: int, now: float) -> bool:
        """Aging-SJF head selection: lower `est_exec_s - aging_rate * wait_s` (tie-broken by ticket) wins.

        Properties:
          - Equal `est_exec_s` -> reduces identically to strict FIFO (zero lock-barging).
          - Shorter jobs jump ahead of long builds (eliminates M/G/K head-of-line blocking).
          - Linear aging guarantees bounded wait and strictly zero starvation for long builds.
        """
        best_key: tuple[float, int] | None = None
        best_ticket = -1
        for tk, (enq_s, est_s) in self._waiters.items():
            score = est_s - self.aging_rate * max(0.0, now - enq_s)
            key = (score, tk)
            if best_key is None or key < best_key:
                best_key = key
                best_ticket = tk
        return best_ticket == ticket

    def acquire(
        self,
        agent_id: str,
        budget_fn: Callable[[], int],
        mem_ratio_fn: Callable[[], float],
        est_exec_s: float = 2.0,
    ) -> int:
        """Wait in Aging-SJF order until memory & slot budget allow admission; return aligned `p`."""
        clamped_est = max(0.25, min(60.0, float(est_exec_s)))
        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._waiters[ticket] = (time.monotonic(), clamped_est)
            self._waiting += 1
            noted_bp = False
            try:
                while True:
                    heavy_budget = max(1, int(budget_fn()))
                    mem_ratio = float(mem_ratio_fn())
                    eff_tokens, k_cap, m_scale = self._effective_limits(heavy_budget, mem_ratio)

                    if m_scale < 1.0 and not noted_bp:
                        self.backpressure_events += 1
                        noted_bp = True

                    now = time.monotonic()
                    is_best = self._is_best_waiter_locked(ticket, now)
                    mem_blocked = (m_scale < 0.75 and self._active >= 1 and self._allocated_tokens >= eff_tokens)
                    if is_best and self._active < k_cap and not mem_blocked:
                        # `self._waiting` already includes self; count live active+waiting and recent local peers
                        peers = max(
                            1,
                            self._active + self._waiting,
                            self._live_local_peers_locked(now, agent_id),
                        )
                        # Under tight memory backpressure, strictly stay within remaining token headroom.
                        # Under normal memory, keep `p >= 2` (never serial `-j1`) while scaling 1->16, 2->8, 4->4, 8+->2.
                        if m_scale < 1.0:
                            peers = min(peers, k_cap)
                            rem = max(1, eff_tokens - self._allocated_tokens)
                            fair_p = max(1, min(rem, eff_tokens // peers))
                        else:
                            p_div = min(peers, max(1, eff_tokens // 2))
                            fair_p = max(1, eff_tokens // p_div)

                        self._active += 1
                        self._allocated_tokens += fair_p
                        self.admitted_count += 1
                        self.last_allocated_p = fair_p
                        return fair_p

                    # Timed wait ensures waiting jobs re-check aging scores & memory watermarks every 50 ms
                    self._cond.wait(timeout=0.05)
            finally:
                self._waiting -= 1
                self._waiters.pop(ticket, None)
                # Wake next highest-priority waiter immediately after admission
                self._cond.notify_all()

    def release(self, allocated_p: int) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._allocated_tokens = max(0, self._allocated_tokens - max(0, int(allocated_p)))
            self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "max_slots": self.max_slots,
                "active_parallel": self._active,
                "waiting_parallel": self._waiting,
                "allocated_tokens": self._allocated_tokens,
                "admitted_count": self.admitted_count,
                "backpressure_events": self.backpressure_events,
                "last_allocated_p": self.last_allocated_p,
            }


class AgentOSRuntime:
    """Thread-safe, zero-leak two-tier runtime scheduler for concurrent host-native AI Agents."""

    def __init__(
        self,
        cpus: list[int],
        *,
        numa_node: int = 1,
        n_heavy_slots: int | None = None,
        memory_max_gib: float = 48.0,
        pids_max: int = 32768,
        reactive_trigger_s: float = 0.25,
        enable_prediction: bool = True,
        enable_alignment: bool = True,
        enable_macro_reclaim: bool = True,
        enable_reactive_fallback: bool = True,
        enable_online_calibration: bool = True,
        enable_memory_backpressure: bool = True,
        prefix: str = "agentos_rt",
    ) -> None:
        self.cpus = sorted(cpus)
        resolved_slots = n_heavy_slots if n_heavy_slots is not None else default_heavy_slots(len(self.cpus))
        self.enable_prediction = enable_prediction
        self.enable_alignment = enable_alignment
        self.enable_macro_reclaim = enable_macro_reclaim
        self.enable_reactive_fallback = enable_reactive_fallback
        self.enable_online_calibration = enable_online_calibration
        self.enable_memory_backpressure = enable_memory_backpressure

        self.domain = RuntimeCgroupDomain.create(
            total_cpus=self.cpus,
            n_heavy_slots=resolved_slots,
            numa_node=numa_node,
            memory_max_gib=memory_max_gib,
            pids_max=pids_max,
            prefix=prefix,
        )
        self.predictor = PreExecPredictor()
        self.macro = MacroBudgetController(
            domain=self.domain if enable_macro_reclaim else None,
            total_cpus=self.cpus,
        )
        self.reactive = ReactiveFallbackMonitor(
            demote_cgroup=self.domain.heavy_shared,
            trigger_s=reactive_trigger_s,
        )
        self.telemetry = TelemetryCollector(self.domain)

        self.n_heavy_slots = max(1, resolved_slots)
        self.parallel_gate = AdaptiveParallelGate(
            max_slots=self.n_heavy_slots,
            total_cpus=len(self.cpus),
            enable_memory_backpressure=enable_memory_backpressure,
        )

        self._closed = False
        self._lock = threading.Lock()
        self._completed_calls = 0

        self.macro.start()
        self.reactive.start()
        self.telemetry.start()

    def __enter__(self) -> "AgentOSRuntime":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # --- Gateway lifecycle hooks ---

    def enter_llm_wait(self, agent_id: str, task_group: str = "auto") -> None:
        self.parallel_gate.mark_llm_wait(agent_id, True)
        if self.enable_macro_reclaim:
            self.macro.enter_llm_wait(agent_id, task_group)

    def exit_llm_wait(self, agent_id: str) -> None:
        self.parallel_gate.mark_llm_wait(agent_id, False)
        if self.enable_macro_reclaim:
            self.macro.exit_llm_wait(agent_id)

    # --- Unified lane admission & release (shared by `run_tool` and `claude_gateway`) ---

    def acquire_lane(
        self, req: ToolRequest, pred_heavy: bool, scaling_class: str, est_exec_s: float = 2.0
    ) -> tuple[str, Path, int | None, int, bool]:
        """Select lane, apply adaptive concurrency/memory admission, return:
        `(lane_name, target_cgroup, aligned_p, held_tokens, allow_reactive_demote)`.
        `held_tokens > 0` means caller MUST invoke `release_lane(held_tokens)` on completion.
        """
        if not self.enable_prediction:
            return "fast", self.domain.fast_lane, None, 0, False

        if is_lc_group(req.task_group):
            return "interactive", self.domain.lc_lane, None, 0, False

        if not pred_heavy:
            return "fast", self.domain.fast_lane, None, 0, self.enable_reactive_fallback

        if scaling_class == "true_parallel":
            p_tokens = self.parallel_gate.acquire(
                agent_id=req.agent_id,
                budget_fn=self.macro.current_heavy_budget,
                mem_ratio_fn=lambda: self.telemetry.live_mem_ratio(fresh=True),
                est_exec_s=est_exec_s,
            )
            aligned_p = p_tokens if self.enable_alignment else None
            return "heavy_parallel", self.domain.heavy_shared, aligned_p, p_tokens, False

        # Low-parallel heavy call: cap thread pool to 1 (saves 60-80% CPU spin) without artificial slot blocking
        aligned_p = 1 if self.enable_alignment else None
        return "heavy_shared", self.domain.heavy_shared, aligned_p, 0, False

    def release_lane(self, held_tokens: int) -> None:
        if held_tokens > 0:
            self.parallel_gate.release(held_tokens)

    # --- Core supervised tool execution ---

    def run_tool(self, req: ToolRequest) -> ToolExecutionResult:
        if self._closed:
            raise RuntimeError("AgentOSRuntime is already closed")

        pred = self.predictor.predict(req)
        t_arrive = time.monotonic()

        lane_name, target_cg, aligned_p, held_tokens, allow_demote = self.acquire_lane(
            req, pred.is_heavy, pred.scaling_class, est_exec_s=pred.estimated_exec_s
        )
        t_admit = time.monotonic()

        # Notify macro controller of live group activity
        if is_lc_group(req.task_group):
            self.macro.enter_lc()
        elif not pred.is_heavy:
            self.macro.enter_light()
        else:
            self.macro.enter_heavy()

        base_env = dict(os.environ)
        base_env.update(req.env)
        run_env = align_environment(base_env, aligned_p) if self.enable_alignment else base_env

        if req.argv is not None:
            exec_argv = align_argv(req.argv, aligned_p) if self.enable_alignment else list(req.argv)
        elif req.tool_name == "Grep":
            rg_bin = shutil.which("rg") or "grep"
            exec_argv = [rg_bin, "--no-heading", "--color", "never", "-n", req.command, str(req.cwd)]
        else:
            cmd_str = align_shell_command(req.command, aligned_p) if self.enable_alignment else req.command
            exec_argv = ["/bin/bash", "--noprofile", "--norc", "-c", cmd_str]

        try:
            cpu_before_usec = read_kv_int(target_cg / "cpu.stat")["usage_usec"]
        except OSError:
            cpu_before_usec = 0

        rc = 0
        timed_out = False
        err: str | None = None
        mon_info = {"demoted": False, "peak_pids": 1, "peak_mem_mib": 0.0}

        try:
            proc = subprocess.Popen(
                [sys.executable, str(ENTER_CGROUP), str(target_cg), str(req.cwd), *exec_argv],
                env=run_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            self.reactive.register(proc, allow_demote=allow_demote)
            try:
                _, stderr_b = proc.communicate(timeout=req.timeout_s)
                rc = proc.returncode
                if rc != 0 and not req.expected_failed:
                    err = stderr_b.decode("utf-8", errors="replace")[-260:]
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = -9
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5.0)
                err = f"timeout>{req.timeout_s}s"
            finally:
                mon_info = self.reactive.unregister(proc.pid)
        except Exception as exc:
            rc = -1
            err = repr(exc)
        finally:
            t_end = time.monotonic()
            exec_s = max(0.0, t_end - t_admit)
            if is_lc_group(req.task_group):
                self.macro.exit_lc(latency_s=exec_s)
            elif not pred.is_heavy:
                self.macro.exit_light(latency_s=exec_s)
            else:
                self.macro.exit_heavy()
            self.release_lane(held_tokens)

        try:
            cpu_after_usec = read_kv_int(target_cg / "cpu.stat")["usage_usec"]
            lane_cpu_s = max(0.0, (cpu_after_usec - cpu_before_usec) / 1e6)
        except OSError:
            lane_cpu_s = 0.0
        est_cpu_s = lane_cpu_s if held_tokens > 0 else min(lane_cpu_s, exec_s * max(1, mon_info["peak_pids"]))

        if self.enable_online_calibration:
            self.predictor.observe_completion(
                req=req,
                pred=pred,
                wall_s=exec_s,
                cpu_s=est_cpu_s,
                peak_pids=mon_info["peak_pids"],
                peak_mem_mib=mon_info["peak_mem_mib"],
                demoted=mon_info["demoted"],
            )

        with self._lock:
            self._completed_calls += 1

        ok = (not timed_out) and (rc == 0 or req.expected_failed) and (err is None)
        return ToolExecutionResult(
            call_id=req.call_id,
            agent_id=req.agent_id,
            task_group=req.task_group,
            prediction=pred,
            lane=lane_name,
            aligned_parallelism=aligned_p,
            wait_s=max(0.0, t_admit - t_arrive),
            exec_s=exec_s,
            total_s=max(0.0, t_end - t_arrive),
            cpu_s=est_cpu_s,
            peak_mem_mib=mon_info["peak_mem_mib"],
            peak_pids=mon_info["peak_pids"],
            demoted=mon_info["demoted"],
            returncode=rc,
            timed_out=timed_out,
            ok=ok,
            error=err,
        )

    def status(self) -> dict[str, Any]:
        return {
            "cpus": self.cpus,
            "cgroup_root": str(self.domain.root),
            "completed_calls": self._completed_calls,
            "reactive_demotions": self.reactive.demotion_count,
            "parallel_gate": self.parallel_gate.snapshot(),
            "macro": self.macro.snapshot(),
            "predictor": self.predictor.stats_snapshot(),
            "telemetry": self.telemetry.summary(),
        }

    def close(self) -> dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        self.reactive.stop()
        self.macro.stop()
        tel = self.telemetry.stop()
        root_path = self.domain.root
        self.domain.close()
        return {
            "telemetry": tel,
            "parallel_gate": self.parallel_gate.snapshot(),
            "macro": self.macro.snapshot(),
            "predictor": self.predictor.stats_snapshot(),
            "reactive_demotions": self.reactive.demotion_count,
            "cgroup_leftover": root_path.exists(),
        }
