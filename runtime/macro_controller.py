"""Work-conserving Macro Budget Controller with Proactive LLM-Inflight Reclamation & Fairness Floor.

Directly addresses Experiments 1 & 2 (bursty 84% LLM-wait idle gaps + severe static-quota drift):
  - Dynamically reserves clean cores for active latency-sensitive (`qa`) and light fast-lane bursts.
  - Enforces a strict fairness floor (`min_heavy_cores`) so heavy code tasks never starve even under
    sustained QA saturation.
  - Uses gateway-level `LLM_INFLIGHT` state transitions to immediately reclaim idle cores with zero
    observation lag when sensitive agents enter remote LLM thinking!
"""
from __future__ import annotations

import threading
import time
from typing import Any

from runtime.cgroup_manager import RuntimeCgroupDomain, parse_cpu_range


class MacroBudgetController:
    """Online proportional core allocator governing `heavy` pool cpuset & slot widths."""

    def __init__(
        self,
        domain: RuntimeCgroupDomain | None,
        total_cpus: list[int],
        soft_reserve_frac: float = 0.35,
        max_reserve_frac: float = 0.50,
        qa_burst_ema_thresh_s: float = 1.20,
        poll_s: float = 0.05,
        hysteresis_s: float = 0.06,
        use_cpu_weight: bool = False,
    ) -> None:
        self.domain = domain
        self.total_cpus = sorted(total_cpus)
        self.n_cpus = len(self.total_cpus)
        self.max_reserve = max(1, int(round(self.n_cpus * max_reserve_frac)))
        self.soft_reserve = max(1, min(self.max_reserve, int(round(self.n_cpus * soft_reserve_frac))))
        self.fast_reserve_cap = max(1, min(self.soft_reserve, int(round(self.n_cpus * 0.25))))
        self.qa_burst_ema_thresh_s = qa_burst_ema_thresh_s
        # Fairness floor: heavy pool always retains at least N - max_reserve cores (never starved!)
        self.min_heavy_cores = max(1, self.n_cpus - self.max_reserve)
        self.poll_s = poll_s
        self.hysteresis_s = hysteresis_s

        self._lock = threading.Lock()
        self._qa_active = 0
        self._light_active = 0
        self._heavy_core_demand = 0.0
        self.use_cpu_weight = use_cpu_weight
        self._current_weights = (100, 100)
        self.weight_update_count = 0
        self._heavy_active = 0
        self._llm_inflight: dict[str, str] = {}  # agent_id -> task_group
        self._qa_peak_inflight = 0
        self._qa_latency_ema_s = 0.0
        self._last_sensitive_busy_s = 0.0
        self._current_heavy_cpus = list(self.total_cpus)
        self._slot_widths: dict[str, int] = {}
        self.reconfig_count = 0
        self.proactive_reclaim_count = 0

        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    # --- Live state hooks (called by MicroExecutor & LLM Gateway) ---

    def enter_lc(self) -> None:
        with self._lock:
            self._qa_active += 1
            if self._qa_active > self._qa_peak_inflight:
                self._qa_peak_inflight = self._qa_active
            self._last_sensitive_busy_s = time.monotonic()
        self._wakeup.set()

    def exit_lc(self, latency_s: float | None = None) -> None:
        with self._lock:
            self._qa_active = max(0, self._qa_active - 1)
            if latency_s is not None and latency_s >= 0:
                self._qa_latency_ema_s = (
                    latency_s if self._qa_latency_ema_s == 0.0 else (0.7 * self._qa_latency_ema_s + 0.3 * latency_s)
                )
        self._wakeup.set()

    # Backward-compatibility aliases
    enter_qa = enter_lc
    exit_qa = exit_lc

    def enter_light(self) -> None:
        with self._lock:
            self._light_active += 1
            self._last_sensitive_busy_s = time.monotonic()
        self._wakeup.set()

    def exit_light(self, latency_s: float | None = None) -> None:
        # Unlabeled fast-lane calls must NOT trigger the explicit-LC 50% emergency burst threshold
        # (otherwise routine multi-second shell pipelines like jq/awk starve the heavy pool of half the host).
        del latency_s
        with self._lock:
            self._light_active = max(0, self._light_active - 1)
        self._wakeup.set()

    def demote_light(self) -> None:
        """Transfer a live fast-lane call to the shared heavy lane after migration."""
        with self._lock:
            self._light_active = max(0, self._light_active - 1)
            self._heavy_active += 1
            self._heavy_core_demand += 1.0
        self._wakeup.set()

    def enter_heavy(self, core_demand: float = 2.0) -> None:
        with self._lock:
            self._heavy_active += 1
            self._heavy_core_demand += max(0.0, core_demand)
        self._wakeup.set()

    def exit_heavy(self, core_demand: float = 2.0) -> None:
        with self._lock:
            self._heavy_active = max(0, self._heavy_active - 1)
            self._heavy_core_demand = max(0.0, self._heavy_core_demand - core_demand) if self._heavy_active else 0.0
        self._wakeup.set()

    def enter_llm_wait(self, agent_id: str, task_group: str = "auto") -> None:
        """Gateway hook: ANY agent entered remote LLM wait -> zero local CPU demand -> proactive reclaim."""
        reclaimed = False
        with self._lock:
            self._llm_inflight[agent_id] = task_group
            # Whenever no interactive (explicit LC or auto fast-lane) local calls remain active,
            # clear hysteresis immediately for zero-lag full core reclamation!
            if self._qa_active == 0 and self._light_active == 0:
                self._last_sensitive_busy_s = 0.0
                self.proactive_reclaim_count += 1
                reclaimed = True
        if reclaimed:
            self._wakeup.set()

    def exit_llm_wait(self, agent_id: str) -> None:
        with self._lock:
            self._llm_inflight.pop(agent_id, None)

    # --- Core budget calculation ---

    def compute_desired_lane_weights(self) -> tuple[int, int]:
        with self._lock:
            fast = float(self._light_active)
            heavy = max(0.0, self._heavy_core_demand) or float(self._heavy_active * 2)
        if fast <= 0:
            return (100, 1000) if heavy > 0 else (100, 100)
        if heavy <= 0:
            return (1000, 100)
        fair_ceil = max(self.n_cpus / 2, self.n_cpus * fast / (fast + heavy))
        fast_cores = min(fast + 0.5, fair_ceil)
        heavy_cores = max(1.0, self.n_cpus - fast_cores)
        return (max(50, min(5000, round(100 * fast_cores))),
                max(50, min(5000, round(100 * heavy_cores))))

    def compute_desired_heavy_cpus(self, now_s: float | None = None) -> list[int]:
        """Compute work-conserving heavy CPU list using demand-proportional reservation & fairness floor.

        First-principles sizing (no workload-specific constants):
          - Each active latency-sensitive (`qa`) request receives ~1 clean core (up to `soft_reserve` = 35% of N),
            avoiding over-reserving idle cores away from concurrent heavy builds.
          - Only under sustained severe QA saturation (`qa_latency_ema_s > qa_burst_ema_thresh_s`) may reservation
            burst up to `max_reserve` (50% of N), while always enforcing `min_heavy_cores` fairness floor.
          - When QA enters remote `LLM_INFLIGHT` wait, hysteresis is cleared for instant 100% reclaim.
        """
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            qa = self._qa_active
            lt = self._light_active
            hv = self._heavy_active
            qa_ema = self._qa_latency_ema_s
            last_busy = self._last_sensitive_busy_s

        if self.use_cpu_weight and qa == 0:
            return list(self.total_cpus)
        if qa == 0 and lt == 0:
            # Brief hysteresis avoids rapid oscillation between back-to-back steps; bypassed by proactive LLM reclaim!
            if last_busy > 0.0 and (now - last_busy) < self.hysteresis_s:
                reserve = min(self.soft_reserve, max(1, self.n_cpus // 8))
            else:
                reserve = 0
        elif self.n_cpus <= 6:
            cap = self.max_reserve if (qa > 0 and qa_ema > self.qa_burst_ema_thresh_s) else self.soft_reserve
            reserve = min(cap, max(1, qa + (1 if lt >= 2 else 0)))
        else:
            # Demand-proportional clean-core reservation:
            #   - Explicit LC (`qa`): 1 clean core per active call (may burst to 50% only on LC saturation)
            #   - Unlabeled `fast` calls (`lt`): already run across ALL N cores; exclusive clean-core
            #     reservation scales gently with `lt` and respects active `heavy` demand (<= 25% of N)
            #     so high-frequency light commands never starve heavy builds of half the machine.
            if lt >= 1:
                if hv > 0:
                    prop = int(round(self.n_cpus * lt / (lt + 2 * hv)))
                    lt_res = max(1, min(self.fast_reserve_cap, (lt + 1) // 2, prop))
                else:
                    lt_res = min(self.soft_reserve, (lt + 1) // 2)
            else:
                lt_res = 0
            cap = self.max_reserve if (qa > 0 and qa_ema > self.qa_burst_ema_thresh_s) else self.soft_reserve
            reserve = min(cap, qa + lt_res)

        # Enforce strict fairness floor so heavy pool always keeps >= min_heavy_cores
        reserve = min(reserve, self.n_cpus - self.min_heavy_cores)
        return self.total_cpus[reserve:] if reserve > 0 else list(self.total_cpus)

    def current_heavy_budget(self) -> int:
        with self._lock:
            return len(self._current_heavy_cpus)

    def current_slot_width(self, slot_name: str) -> int:
        with self._lock:
            if slot_name in self._slot_widths:
                return self._slot_widths[slot_name]
            k = len(self.domain.heavy_slots) if self.domain is not None else 1
            return max(1, len(self._current_heavy_cpus) // max(1, k))

    def start(self) -> None:
        if self.domain is not None:
            if self.use_cpu_weight:
                # Domain creation already partitioned the full cpuset.
                slices = {name: parse_cpu_range((group / "cpuset.cpus").read_text())
                          for name, group in self.domain.heavy_slots.items()}
            else:
                slices = self.domain.set_heavy_cpus(self._current_heavy_cpus)
            with self._lock:
                self._slot_widths = {sn: len(cs) for sn, cs in slices.items()}
        self._thread.start()

    def _apply_if_changed(self) -> None:
        if self.use_cpu_weight:
            weights = self.compute_desired_lane_weights()
            if weights != self._current_weights:
                try:
                    if self.domain is not None:
                        self.domain.set_lane_weights(*weights)
                    with self._lock:
                        self._current_weights = weights
                        self.weight_update_count += 1
                except (PermissionError, FileNotFoundError):
                    # Delegation can be revoked while the runtime is active.
                    with self._lock:
                        self.use_cpu_weight = False
                except OSError:
                    pass  # Retry the unapplied weights on the next controller tick.
        desired = self.compute_desired_heavy_cpus()
        with self._lock:
            changed = (desired != self._current_heavy_cpus)
        if not changed:
            return
        if self.domain is not None:
            try:
                slices = self.domain.set_heavy_cpus(desired)
                with self._lock:
                    self._current_heavy_cpus = desired
                    self._slot_widths = {sn: len(cs) for sn, cs in slices.items()}
                    self.reconfig_count += 1
            except OSError:
                pass
        else:
            with self._lock:
                self._current_heavy_cpus = desired
                self.reconfig_count += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self._apply_if_changed()
            self._wakeup.wait(timeout=self.poll_s)
            self._wakeup.clear()

    def stop(self) -> None:
        self._stop.set()
        self._wakeup.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_cpus": self.n_cpus,
                "heavy_cpus_count": len(self._current_heavy_cpus),
                "reserved_clean_cpus": self.n_cpus - len(self._current_heavy_cpus),
                "min_heavy_floor": self.min_heavy_cores,
                "qa_active": self._qa_active,
                "qa_peak_inflight": self._qa_peak_inflight,
                "qa_latency_ema_s": round(self._qa_latency_ema_s, 4),
                "light_active": self._light_active,
                "use_cpu_weight": self.use_cpu_weight,
                "weight_update_count": self.weight_update_count,
                "current_fast_weight": self._current_weights[0],
                "current_heavy_weight": self._current_weights[1],
                "heavy_core_demand": self._heavy_core_demand,
                "heavy_active": self._heavy_active,
                "llm_inflight_agents": len(self._llm_inflight),
                "reconfig_count": self.reconfig_count,
                "proactive_reclaim_count": self.proactive_reclaim_count,
            }
