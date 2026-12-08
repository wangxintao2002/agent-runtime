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
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
import threading
import time
from typing import Any, Callable

from runtime.cgroup_manager import RuntimeCgroupDomain, TelemetryCollector, read_psi
from runtime.macro_controller import MacroBudgetController
from runtime.models import ToolExecutionResult, ToolRequest, command_metrics_script, is_lc_group, parse_cmd_metrics_file
from runtime.parallelism import align_argv, align_environment, align_fast_lane_environment, align_shell_command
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
      - Tight memory: bounds concurrency and workers using working-set headroom and memory PSI.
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
        self._closed = False
        self._active = 0
        self._waiting = 0
        self._allocated_tokens = 0
        self._reserved_mem_mib: float = 0.0
        self._psi_scale: float = 1.0
        self._last_psi_update_s: float = 0.0
        self._agent_qwait: dict[str, tuple[float, float]] = {}  # cumulative queue wait and last admission
        self._waiters: dict[int, tuple[float, float] | tuple[float, float, float]] = {}
        self._next_ticket = 0
        self._recent_agents: dict[str, float] = {}  # agent_id -> last heavy timestamp
        self._llm_waiting: set[str] = set()
        self.backpressure_events = 0
        self.predictive_mem_blocks: int = 0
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

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _update_psi_scale_locked(
        self,
        now: float,
        m_scale: float,
        cpu_pressure_fn: Callable[[], tuple[float, float]] | None,
        *,
        allow_bps_expand: bool = True,
    ) -> None:
        if m_scale < 1.0:
            self._psi_scale = min(1.0, self._psi_scale)
            return
        if not allow_bps_expand and self._psi_scale > 1.25:
            self._psi_scale = 1.25
        if cpu_pressure_fn is None or now - self._last_psi_update_s < 0.25:
            return
        elapsed = max(0.0, now - self._last_psi_update_s) if self._last_psi_update_s > 0.0 else 0.0
        self._last_psi_update_s = now
        # Decay expanded concurrency smoothly back toward 1.0x after idle gaps so a fresh CPU-bound wave starts clean.
        if self._psi_scale > 1.0 and self._active == 0 and elapsed >= 1.0:
            self._psi_scale = max(1.0, self._psi_scale - 0.25 * elapsed)
        active_cores, cpu_psi = cpu_pressure_fn()
        if cpu_psi < 0.55 and self._waiting > 0:
            # Work-conserving Bounded Processor Sharing under genuinely abundant memory:
            # Only widen above 1.25x when memory headroom safely supports expanded concurrency
            # (allow_bps_expand=True) and kernel PSI confirms CPU is NOT thrashing (cpu_psi < 0.55).
            if allow_bps_expand and self._active >= self.max_slots:
                step = 0.30 if (cpu_psi < 0.35 and active_cores < 0.85 * self.total_cpus) else 0.15
                self._psi_scale = min(2.80, self._psi_scale + step)
            elif cpu_psi < 0.35 and active_cores < 0.85 * self.total_cpus and self._psi_scale < 1.25:
                self._psi_scale = min(1.25, self._psi_scale + 0.08)
            elif self._psi_scale < 1.0:
                self._psi_scale = min(1.0, self._psi_scale + 0.04)
        elif active_cores >= 0.88 * self.total_cpus and (
            cpu_psi > 0.78 or (self._psi_scale > 1.25 and cpu_psi > 0.65)
        ):
            factor = 0.85 if self._psi_scale > 1.25 else 0.92
            self._psi_scale = max(0.75, self._psi_scale * factor)
        elif cpu_psi <= 0.60 and self._psi_scale < 1.0 and self._waiting > 0:
            self._psi_scale = min(1.0, self._psi_scale + 0.04)

    def _effective_limits(self, heavy_budget_cores: int, mem_ratio: float) -> tuple[int, int, float]:
        budget = max(1, int(heavy_budget_cores))
        m_scale = memory_backpressure_scale(mem_ratio) if self.enable_memory_backpressure else 1.0
        eff_tokens = max(1, int(round(budget * m_scale)))
        # Under memory pressure both the worker budget and slot count shrink.
        two_core_cap = max(1, eff_tokens // 2)
        if m_scale >= 0.99:
            base_k = max(self.max_slots, int(round(budget * 0.70)))
            max_k = budget * 3 if self._psi_scale > 1.25 else budget
            k_cap = max(self.max_slots, min(max_k, int(round(base_k * self._psi_scale))))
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
        """Prefer short jobs, crediting current and bounded prior session wait. Tickets break ties."""
        best_key: tuple[float, int] | None = None
        best_ticket = -1
        for tk, waiter in self._waiters.items():
            enq_s, est_s = waiter[:2]
            prior_qwait_s = waiter[2] if len(waiter) == 3 else 0.0
            wait_s = max(0.0, now - enq_s)
            w_eff = wait_s + 0.35 * min(12.0, max(0.0, prior_qwait_s))
            credit = self.aging_rate * (0.20 * w_eff + 0.08 * w_eff * w_eff)
            score = est_s - credit
            key = (score, tk)
            if best_key is None or key < best_key:
                best_key = key
                best_ticket = tk
        return best_ticket == ticket

    @staticmethod
    def _memory_worker_cap(
        avail_mib: float, est_mem_mib: float, est_cores: float, mem_max_mib: float,
        committed_mib: float, mem_stress: bool,
    ) -> int:
        per_worker_mib = max(64.0, est_mem_mib / max(1.0, est_cores))
        strict_headroom = max(per_worker_mib, min(avail_mib, 0.88 * mem_max_mib - committed_mib))
        strict_cap = int(strict_headroom // per_worker_mib)
        if mem_stress:
            return strict_cap
        cap = 2
        if avail_mib >= 4.0 * max(160.0, est_mem_mib):
            cap = max(2, int(avail_mib // max(128.0, est_mem_mib)))
        if mem_max_mib < 4096 or avail_mib < 2.0 * est_mem_mib:
            cap = min(cap, strict_cap)
        return cap

    def acquire(
        self,
        agent_id: str,
        budget_fn: Callable[[], int],
        mem_ratio_fn: Callable[[], float],
        est_exec_s: float = 2.0,
        est_cores: float = 2.0,
        tier: str = "heavy_parallel",
        *,
        est_mem_mib: float = 0.0,
        mem_max_mib: float = 0.0,
        cpu_pressure_fn: Callable[[], tuple[float, float]] | None = None,
        mem_psi_fn: Callable[[], float] | None = None,
    ) -> int:
        """Wait in Aging-SJF order until memory & slot budget allow admission; return aligned `p`."""
        clamped_est = max(0.0, float(est_exec_s))
        has_mem_estimate = self.enable_memory_backpressure and mem_max_mib > 0.0 and est_mem_mib > 0.0
        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            enq_s = time.monotonic()
            if len(self._agent_qwait) > 256:
                self._agent_qwait = {aid: entry for aid, entry in self._agent_qwait.items()
                                     if entry[1] >= enq_s - 600.0}
            prior_qwait_s, _ = self._agent_qwait.get(agent_id, (0.0, enq_s))
            self._waiters[ticket] = (enq_s, clamped_est, prior_qwait_s)
            self._waiting += 1
            noted_bp = False
            noted_pred_bp = False
            try:
                while True:
                    if self._closed:
                        return 1
                    heavy_budget = max(1, int(budget_fn()))
                    mem_ratio = float(mem_ratio_fn())
                    now = time.monotonic()
                    mem_psi = max(0.0, float(mem_psi_fn())) if mem_psi_fn is not None else 0.0
                    eff_mem_ratio = mem_ratio
                    predictive_mem_block = False
                    mem_safe_k: int | None = None
                    allow_bps_expand = mem_psi < 0.01
                    if has_mem_estimate:
                        # On large swap=0 domains (>=4 GiB), account for full reservation plus a per-build
                        # spike floor so optimistic cold priors (e.g. 128 MiB) cannot admit bursts past memory.max.
                        large_domain = mem_max_mib >= 4096.0
                        needed_mib = max(280.0, est_mem_mib) if (large_domain and tier != "heavy_serial") else est_mem_mib
                        reserved_eff = (
                            max(self._reserved_mem_mib, self._active * 280.0)
                            if (large_domain and tier != "heavy_serial")
                            else (self._reserved_mem_mib if large_domain else 0.5 * self._reserved_mem_mib)
                        )
                        committed_mib = mem_ratio * mem_max_mib + reserved_eff
                        safety_floor_mib = min(768.0, 0.06 * mem_max_mib)
                        avail_mib = mem_max_mib - safety_floor_mib - committed_mib
                        projected_ratio = mem_ratio
                        if mem_ratio >= 0.45 or needed_mib / mem_max_mib >= 0.15:
                            projected_ratio = min(1.0, (committed_mib + needed_mib) / mem_max_mib)
                        eff_mem_ratio = max(mem_ratio, projected_ratio)
                        mem_stress = mem_psi >= 0.05 or avail_mib < needed_mib or mem_ratio >= 0.94
                        # Scale-invariant physical memory bound for expanding above base concurrency:
                        # only expand while projected headroom below the healthy 0.65 watermark fits
                        # additional jobs with a 2x spike safety factor (zero hardcoded GiB constants).
                        healthy_headroom_mib = 0.65 * mem_max_mib - committed_mib
                        extra_safe_slots = (
                            int(healthy_headroom_mib // max(320.0, 2.0 * needed_mib))
                            if healthy_headroom_mib > 0.0 else 0
                        )
                        mem_safe_k = self._active + extra_safe_slots
                        allow_bps_expand = allow_bps_expand and not mem_stress and extra_safe_slots > 0
                        predictive_mem_block = self._active >= 1 and (
                            avail_mib < needed_mib or (projected_ratio >= 0.90 and (mem_stress or avail_mib < 256.0))
                            or mem_psi >= 0.10 or mem_ratio >= 0.95
                        )
                    elif mem_psi >= 0.10:
                        eff_mem_ratio = max(eff_mem_ratio, 0.88)
                    elif mem_max_mib > 0.0:
                        healthy_headroom_mib = (0.65 - mem_ratio) * mem_max_mib
                        extra_safe_slots = int(healthy_headroom_mib // 560.0) if healthy_headroom_mib > 0.0 else 0
                        mem_safe_k = self._active + extra_safe_slots
                        allow_bps_expand = allow_bps_expand and extra_safe_slots > 0
                    prelim_m_scale = memory_backpressure_scale(eff_mem_ratio) if self.enable_memory_backpressure else 1.0
                    self._update_psi_scale_locked(
                        now, prelim_m_scale, cpu_pressure_fn, allow_bps_expand=allow_bps_expand,
                    )
                    eff_tokens, k_cap, m_scale = self._effective_limits(heavy_budget, eff_mem_ratio)
                    if mem_safe_k is not None and m_scale >= 0.99 and self._psi_scale > 1.25:
                        base_k = max(self.max_slots, int(round(heavy_budget * 0.70)))
                        k_cap = min(k_cap, max(base_k, mem_safe_k))
                    if has_mem_estimate and m_scale < 1.0 and not mem_stress:
                        extra_slots = int(avail_mib // max(160.0, needed_mib))
                        base_k = max(self.max_slots, int(round(heavy_budget * 0.70)))
                        headroom_k = max(1, min(base_k, self._active + extra_slots))
                        k_cap = max(k_cap, headroom_k)
                        eff_tokens = max(eff_tokens, min(heavy_budget, k_cap * 2))
                    if (m_scale < 1.0 or predictive_mem_block) and not noted_bp:
                        self.backpressure_events += 1
                        noted_bp = True
                    if predictive_mem_block and not noted_pred_bp:
                        self.predictive_mem_blocks += 1
                        noted_pred_bp = True

                    is_best = self._is_best_waiter_locked(ticket, now)
                    mem_blocked = predictive_mem_block or (
                        m_scale < 1.0 and self._active >= 1 and self._allocated_tokens >= eff_tokens
                    )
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
                            rem = max(1, eff_tokens - self._allocated_tokens)
                            if has_mem_estimate and not mem_stress and avail_mib >= 2.0 * max(160.0, est_mem_mib):
                                p_div = min(peers, max(1, eff_tokens // 2))
                                fair_p = max(1, min(rem, eff_tokens // p_div, max(1, round(est_cores))))
                            else:
                                fair_p = max(1, min(rem, eff_tokens // peers, max(1, round(est_cores))))
                            if has_mem_estimate:
                                fair_p = min(fair_p, self._memory_worker_cap(
                                    avail_mib, est_mem_mib, est_cores, mem_max_mib, committed_mib, mem_stress,
                                ))
                        else:
                            p_div = min(peers, max(1, eff_tokens // 2))
                            fair_p = max(1, eff_tokens // p_div)
                            if peers > 4:
                                fair_p = min(fair_p, max(2, round(est_cores)))

                        self._active += 1
                        self._allocated_tokens += fair_p
                        self._reserved_mem_mib += max(0.0, float(est_mem_mib))
                        qwait_s = max(0.0, now - enq_s)
                        self._agent_qwait[agent_id] = (min(30.0, prior_qwait_s + qwait_s), now)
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

    def release(self, allocated_p: int, reserved_mem_mib: float = 0.0) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._allocated_tokens = max(0, self._allocated_tokens - max(0, int(allocated_p)))
            if self._active == 0:
                self._reserved_mem_mib = 0.0
            else:
                self._reserved_mem_mib = max(0.0, self._reserved_mem_mib - max(0.0, float(reserved_mem_mib)))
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
                "psi_scale": round(self._psi_scale, 3),
                "reserved_mem_mib": round(self._reserved_mem_mib, 1),
                "predictive_mem_blocks": self.predictive_mem_blocks,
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
            # With swap=0, memory.high throttles anonymous allocations without reclaiming them and can live-lock.
            enable_memory_high=False,
        )
        self.predictor = PreExecPredictor()
        self.macro = MacroBudgetController(
            domain=self.domain if enable_macro_reclaim else None,
            total_cpus=self.cpus,
            use_cpu_weight=self.domain.has_cpu_weight and enable_macro_reclaim,
        )
        self.reactive = ReactiveFallbackMonitor(
            demote_cgroup=self.domain.heavy_shared,
            trigger_s=reactive_trigger_s,
            on_demote=self.macro.demote_light,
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
        self, req: ToolRequest, pred_heavy: bool, scaling_class: str, est_exec_s: float = 2.0,
        est_cores: float = 2.0, tier: str | None = None, est_mem_mib: float = 0.0,
    ) -> tuple[str, Path, int | None, int, bool]:
        """Select lane, apply adaptive concurrency/memory admission, return:
        `(lane_name, target_cgroup, aligned_p, held_tokens, allow_reactive_demote)`.
        Release positive token allocations with the same memory estimate on completion.
        """
        if not self.enable_prediction:
            return "fast", self.domain.fast_lane, None, 0, False

        if is_lc_group(req.task_group):
            return "interactive", self.domain.lc_lane, None, 0, False

        if not pred_heavy:
            return "fast", self.domain.fast_lane, None, 0, self.enable_reactive_fallback

        serial = scaling_class == "low_parallel" or tier == "heavy_serial"
        gate_serial = serial and self.enable_memory_backpressure and est_mem_mib >= 128.0 and (
            self.telemetry.live_mem_ratio(fresh=False) >= 0.88 or self.telemetry.live_mem_psi() >= 0.05
        )
        if gate_serial or scaling_class == "true_parallel" or tier in ("aligned_burst", "heavy_parallel"):
            p_tokens = self.parallel_gate.acquire(
                agent_id=req.agent_id,
                budget_fn=self.macro.current_heavy_budget,
                mem_ratio_fn=lambda: self.telemetry.live_mem_ratio(fresh=True),
                est_exec_s=est_exec_s,
                est_cores=1.0 if gate_serial else est_cores,
                tier="heavy_serial" if gate_serial else tier or "heavy_parallel",
                est_mem_mib=est_mem_mib, mem_max_mib=self.telemetry.mem_max_mib,
                cpu_pressure_fn=self.telemetry.live_cpu_pressure,
                mem_psi_fn=self.telemetry.live_mem_psi,
            )
            if gate_serial:
                return "heavy_shared", self.domain.heavy_shared, 1 if self.enable_alignment else None, p_tokens, False
            aligned_p = p_tokens if self.enable_alignment else None
            return "heavy_parallel", self.domain.heavy_shared, aligned_p, p_tokens, False

        # Low-parallel heavy calls bypass admission while memory is healthy.
        aligned_p = 1 if self.enable_alignment else None
        return "heavy_shared", self.domain.heavy_shared, aligned_p, 0, False

    def release_lane(self, held_tokens: int, reserved_mem_mib: float = 0.0) -> None:
        if held_tokens > 0:
            self.parallel_gate.release(held_tokens, reserved_mem_mib)

    def cpu_stall_usec(self) -> int | None:
        """Cumulative wall microseconds with runnable work waiting for CPU in this domain."""
        try:
            return read_psi(self.domain.root / "cpu.pressure")["some"]["total_usec"]
        except (OSError, KeyError):
            return None

    def host_contended_since(self, before: int | None) -> bool:
        if before is None:
            return False
        after = self.cpu_stall_usec()
        return after is not None and after > before

    def prepare_external_command(self, call_key: str, directory: Path, target: Path | None, command: str,
                                 aligned_p: int | None, allow_demote: bool) -> tuple[str, Path, Path]:
        stem = uuid.uuid4().hex
        pidfile, cpufile, scriptfile = directory / f"{stem}.pid", directory / f"{stem}.cpu", directory / f"{stem}.sh"
        lines = []
        if target is not None:
            lines.append(f"echo $$ > {shlex.quote(str(target / 'cgroup.procs'))} 2>/dev/null || true")
        lines.append(f"echo $$ > {shlex.quote(str(pidfile))}")
        if aligned_p is not None:
            command = align_shell_command(command, aligned_p)
            lines.extend(f"export {k}={shlex.quote(v)}" for k, v in align_environment({}, aligned_p).items())
        elif self.enable_alignment and target == self.domain.fast_lane:
            lines.extend(f"export {k}={shlex.quote(v)}" for k, v in align_fast_lane_environment({}).items())
        lines.append(command_metrics_script(command, cpufile))
        # Write the wrapped script to a private file instead of inline `bash -c '<multiline>'` so
        # multi-line heredocs & single-quoted commands never trigger host CLI parser stalls.
        directory.mkdir(parents=True, exist_ok=True)
        scriptfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.reactive.register_external_pidfile(call_key, pidfile, allow_demote=allow_demote)
        return "setsid -w bash " + shlex.quote(str(scriptfile)), pidfile, cpufile

    def finish_external_command(self, call_key: str, pidfile: Path, cpufile: Path | None):
        mon = self.reactive.unregister_external(call_key)
        try:
            wall, cpu = parse_cmd_metrics_file(cpufile) if cpufile is not None else (None, None)
            return mon, wall, cpu
        finally:
            paths = [pidfile, pidfile.with_suffix(".sh")]
            if cpufile is not None:
                paths.extend((cpufile, Path(str(cpufile) + ".start")))
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    # --- Core supervised tool execution ---

    def run_tool(self, req: ToolRequest) -> ToolExecutionResult:
        if self._closed:
            raise RuntimeError("AgentOSRuntime is already closed")

        pred = self.predictor.predict(req)
        t_arrive = time.monotonic()

        lane_name, target_cg, aligned_p, held_tokens, allow_demote = self.acquire_lane(
            req, pred.is_heavy, pred.scaling_class, est_exec_s=pred.estimated_exec_s,
            est_cores=pred.pred_eff_cores, tier=pred.tier, est_mem_mib=pred.pred_mem_mib,
        )
        t_admit = time.monotonic()

        core_demand = min(float(held_tokens), max(1.0, float(pred.pred_eff_cores))) if held_tokens > 0 else 1.0
        # Notify macro controller of live group activity
        if lane_name == "interactive":
            self.macro.enter_lc()
        elif lane_name == "fast":
            self.macro.enter_light()
        else:
            self.macro.enter_heavy(core_demand)

        base_env = dict(os.environ)
        base_env.update(req.env)
        if self.enable_alignment:
            if aligned_p is not None:
                run_env = align_environment(base_env, aligned_p)
            elif lane_name == "fast":
                run_env = align_fast_lane_environment(base_env)
            else:
                run_env = base_env
        else:
            run_env = base_env

        if req.argv is not None:
            argv = align_argv(req.argv, aligned_p) if self.enable_alignment else req.argv
            cmd_str = "exec -- " + shlex.join(argv) if argv else "exit 2"
        elif req.tool_name == "Grep":
            rg_bin = shutil.which("rg") or "grep"
            cmd_str = shlex.join([rg_bin, "--no-heading", "--color", "never", "-n", req.command, str(req.cwd)])
        else:
            cmd_str = align_shell_command(req.command, aligned_p) if self.enable_alignment else req.command

        before = self.cpu_stall_usec()
        cmd_wall_s = real_cpu_s = None
        rc = 0
        timed_out = False
        err: str | None = None
        mon_info = {"demoted": False, "sampled": False, "peak_pids": 1, "peak_mem_mib": 0.0}

        try:
            with tempfile.TemporaryDirectory(prefix="agentos_cmd_") as temp:
                cpufile = Path(temp) / "metrics"
                exec_argv = ["/bin/bash", "--noprofile", "--norc", "-c", command_metrics_script(cmd_str, cpufile)]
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
                cmd_wall_s, real_cpu_s = parse_cmd_metrics_file(cpufile)
        except Exception as exc:
            rc = -1
            err = repr(exc)
        finally:
            t_end = time.monotonic()
            exec_s = max(0.0, t_end - t_admit)
            if lane_name == "interactive":
                self.macro.exit_lc(latency_s=exec_s)
            elif lane_name == "fast" and not mon_info["demoted"]:
                self.macro.exit_light(latency_s=exec_s)
            else:
                self.macro.exit_heavy(core_demand)
            self.release_lane(held_tokens, reserved_mem_mib=pred.pred_mem_mib if held_tokens > 0 else 0.0)

        if self.enable_online_calibration and (cmd_wall_s is not None or real_cpu_s is not None or mon_info["sampled"]):
            self.predictor.observe_completion(
                req=req,
                pred=pred,
                wall_s=cmd_wall_s,
                cpu_s=real_cpu_s,
                allocated_p=aligned_p, host_contended=self.host_contended_since(before),
                peak_pids=mon_info["peak_pids"] if mon_info["sampled"] else None,
                peak_mem_mib=mon_info["peak_mem_mib"] if mon_info["sampled"] else None,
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
            cpu_s=real_cpu_s,
            cmd_wall_s=cmd_wall_s, usage_sampled=mon_info["sampled"],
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
        self.parallel_gate.close()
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
