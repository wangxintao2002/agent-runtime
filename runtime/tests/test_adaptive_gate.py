"""Unit tests for AdaptiveParallelGate: 1->K adaptive parallelism & memory-watermark backpressure."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.cgroup_manager import RuntimeCgroupDomain, TelemetryCollector
from runtime.macro_controller import MacroBudgetController
from runtime.reactive_fallback import ReactiveFallbackMonitor
from runtime.scheduler import AdaptiveParallelGate, AgentOSRuntime, default_heavy_slots, memory_backpressure_scale


class TestWindowedTelemetry(unittest.TestCase):
    def test_cpu_window_ema_and_missing_pressure_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("runtime.cgroup_manager.time.monotonic") as clock:
            root = Path(tmp)
            telemetry = TelemetryCollector(Mock(spec=["root", "memory_max_gib", "verify_no_escapes"],
                                                root=root, memory_max_gib=1., verify_no_escapes=list))
            baseline = dict(cpu_stat={"usage_usec": 0}, cpu_pressure={"some": {"total_usec": 0}},
                            memory_pressure={"some": {"total_usec": 120000}}, memory_current=0, pids_current=0)
            (root / "memory.current").write_text("0")
            (root / "pids.current").write_text("0")
            cpu, psi = root / "cpu.stat", root / "cpu.pressure"
            cpu.write_text("usage_usec 500000")
            psi.write_text("some avg10=0 total=100000")
            mem_psi = root / "memory.pressure"
            mem_psi.write_text("some avg10=0 total=140000")
            clock.return_value = 0.
            with patch("runtime.cgroup_manager.snapshot_group", return_value=baseline), \
                 patch("runtime.cgroup_manager.read_host_diskstats", return_value={}):
                telemetry.reset_baseline()
                self.assertEqual(telemetry.mem_max_mib, 1024.)
                clock.return_value = 0.25
                ticks = 0
                samples = []
                mem_samples = []

                def advance_tick(timeout):
                    nonlocal ticks
                    if ticks % 5 == 0:
                        samples.append(telemetry.live_cpu_pressure())
                        mem_samples.append(telemetry.live_mem_psi())
                    ticks += 1
                    clock.return_value = 0.25 + ticks * telemetry.interval_s
                    if ticks == 5:
                        cpu.write_text("usage_usec 1500000")
                        psi.write_text("some avg10=0 total=400000")
                        mem_psi.unlink()
                    elif ticks == 10:
                        psi.unlink()
                        mem_psi.write_text("some avg10=0 total=150000")
                    elif ticks == 15:
                        psi.write_text("some avg10=0 total=500000")
                    elif ticks == 16:
                        telemetry._stop.set()

                with patch.object(telemetry._stop, "wait", side_effect=advance_tick):
                    telemetry._run()
                self.assertEqual(samples[:3], [(2., 0.4), (3., 0.7), (1.5, 0.7)])
                self.assertAlmostEqual(samples[3][1], 0.45)
                for sample, expected in zip(mem_samples, [0.08, 0.08, 0.05, 0.025], strict=True):
                    self.assertAlmostEqual(sample, expected)
                telemetry.reset_baseline()
                self.assertEqual(telemetry.live_cpu_pressure(), (0., 0.))
                self.assertEqual(telemetry.live_mem_psi(), 0.)

    def test_working_set_peak_and_heavy_memory_high_hysteresis(self) -> None:
        mib = 2**20
        with tempfile.TemporaryDirectory() as tmp:
            delegated = Path(tmp)
            (delegated / "cgroup.controllers").write_text("cpuset memory pids")
            (delegated / "cgroup.subtree_control").write_text("cpuset memory pids")
            with patch("runtime.cgroup_manager.resolve_delegated_cgroup_root", return_value=delegated), \
                 patch.object(RuntimeCgroupDomain, "set_heavy_cpus"):
                domain = RuntimeCgroupDomain.create([0, 1], memory_max_gib=1, enable_memory_high=True)
            root = domain.root
            self.assertEqual(int((root / "memory.high").read_text()), round(0.96 * 2**30))
            for name, value in {"cpu.stat": "usage_usec 0", "cpu.pressure": "some avg10=0 total=0",
                                "memory.events": "oom_kill 0", "cpuset.cpus.effective": "0-1",
                                "pids.current": "3"}.items():
                (root / name).write_text(value)
            current, stat = root / "memory.current", root / "memory.stat"
            heavy_current = domain.heavy_parent / "memory.current"
            heavy_high = domain.heavy_parent / "memory.high"
            current.write_text(str(920 * mib))
            stat.write_text(f"inactive_file {120 * mib}")
            heavy_current.write_text(str(350 * mib))
            telemetry = TelemetryCollector(domain)
            with patch("runtime.cgroup_manager.read_host_diskstats", return_value={}):
                telemetry.reset_baseline()
            self.assertEqual(telemetry.live_mem_ratio(), 800 / 1024)
            current.write_text(str(940 * mib))
            self.assertEqual(telemetry.live_mem_ratio(fresh=True), 820 / 1024)
            stat.unlink()
            self.assertEqual(telemetry.live_mem_ratio(fresh=True), 940 / 1024)
            stat.write_text(f"inactive_file {140 * mib}")
            target = int(0.92 * 2**30) - 450 * mib
            tick = 0

            def advance(timeout):
                nonlocal tick
                if tick == 0:
                    self.assertEqual(int(heavy_high.read_text()), target)
                    current.write_text(str(930 * mib))
                    stat.write_text(f"inactive_file {130 * mib}")
                    heavy_current.write_text(str(380 * mib))
                elif tick == 1:
                    self.assertEqual(telemetry.current_working_mem_mib, 790)
                elif tick == 5:
                    self.assertEqual(telemetry.current_working_mem_mib, 800)
                    heavy_current.write_text(str(450 * mib))
                elif tick == 10:
                    self.assertEqual(int(heavy_high.read_text()), target + 100 * mib)
                    current.write_text(str(820 * mib))  # 690 MiB is in the hysteresis band.
                elif tick == 15:
                    current.write_text(str(750 * mib))
                elif tick == 20:
                    self.assertEqual(heavy_high.read_text(), "max\n")
                    telemetry._stop.set()
                tick += 1

            with patch.object(telemetry._stop, "wait", side_effect=advance), \
                 patch.object(domain, "set_heavy_memory_high", wraps=domain.set_heavy_memory_high) as write:
                telemetry._run()
            self.assertEqual(write.call_args_list, [call(target), call(target + 100 * mib), call(None)])
            self.assertEqual(telemetry.current_mem_mib, 750)
            self.assertEqual(telemetry.peak_mem_mib, 940)


class TestAdaptiveParallelGate(unittest.TestCase):
    def test_default_slot_scaling(self) -> None:
        self.assertEqual(default_heavy_slots(4), 2)
        self.assertEqual(default_heavy_slots(8), 4)
        self.assertEqual(default_heavy_slots(16), 8)
        self.assertEqual(default_heavy_slots(32), 16)

    def test_2_concurrent_agents_split_evenly_8x8(self) -> None:
        gate = AdaptiveParallelGate(max_slots=8, total_cpus=16)
        p1 = gate.acquire("a1", lambda: 16, lambda: 0.20)
        self.assertEqual(p1, 16)
        # While a1 holds 16 tokens, a2 arrives -> peers=2 -> gets 16 // 2 = 8 (never wrongly clamped to 4!)
        p2 = gate.acquire("a2", lambda: 16, lambda: 0.20)
        self.assertEqual(p2, 8)
        gate.release(p1)
        gate.release(p2)

    def test_true_parallel_never_degenerates_to_p1_under_qa_reservation(self) -> None:
        gate = AdaptiveParallelGate(max_slots=8, total_cpus=16)
        # Even when macro reserves 5 clean cores for QA (leaving 11 cores for heavy) and 10 agents are active,
        # `k_cap` shrinks to 11 // 2 = 5 so every admitted true-parallel job gets >= 2 cores (never p=1!).
        for i in range(10):
            p = gate.acquire(f"b{i}", lambda: 11, lambda: 0.20)
            self.assertGreaterEqual(p, 2)
            gate.release(p)

    def test_single_agent_gets_full_16_cores_zero_negative_opt(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16)
        p = gate.acquire("solo_agent", lambda: 16, lambda: 0.20)
        self.assertEqual(p, 16)
        gate.release(p)

    def test_llm_waiting_peers_do_not_steal_parallelism(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16)
        # 3 agents ran recently, then 2 enter remote LLM wait -> lone local agent still gets full 16 cores!
        for aid in ("a1", "a2", "a3"):
            p = gate.acquire(aid, lambda: 16, lambda: 0.20)
            gate.release(p)
        gate.mark_llm_wait("a1", True)
        gate.mark_llm_wait("a2", True)
        p_a3 = gate.acquire("a3", lambda: 16, lambda: 0.20)
        self.assertEqual(p_a3, 16)
        gate.release(p_a3)

    def test_4_concurrent_agents_split_evenly_4x4(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16)
        # Pre-register 4 active local agents (mimicking concurrent arrivals)
        for aid in ("c0", "c1", "c2", "c3"):
            p = gate.acquire(aid, lambda: 16, lambda: 0.20)
            gate.release(p)
        # All 4 acquire concurrently -> each gets 16 // 4 = 4
        held = [gate.acquire(f"c{i}", lambda: 16, lambda: 0.20) for i in range(4)]
        self.assertEqual(held, [4, 4, 4, 4])
        for p in held:
            gate.release(p)

    def test_abundant_ram_avoids_mgk_hol_blocking_while_preserving_p_floor(self) -> None:
        gate = AdaptiveParallelGate(max_slots=8, total_cpus=16)
        # Under normal RAM (25%), even if 6 long builds are active and QA reserves 6 cores (budget=10),
        # a 7th short parallel tool is admitted immediately (no HOL stall) with aligned p >= 2!
        held = [gate.acquire(f"long_{i}", lambda: 10, lambda: 0.25) for i in range(6)]
        p_short = gate.acquire("short_zstd", lambda: 10, lambda: 0.25)
        self.assertGreaterEqual(p_short, 2)
        for p in held + [p_short]:
            gate.release(p)

    def test_memory_backpressure_throttles_concurrency_and_parallelism(self) -> None:
        self.assertEqual(memory_backpressure_scale(0.50), 1.0)
        self.assertEqual(memory_backpressure_scale(0.72), 0.75)
        self.assertEqual(memory_backpressure_scale(0.84), 0.45)
        self.assertEqual(memory_backpressure_scale(0.92), 0.25)

        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16, enable_memory_backpressure=True)
        mem = {"ratio": 0.90}  # Emergency 90% RAM -> k_cap=1, eff_tokens=4!
        p1 = gate.acquire("m1", lambda: 16, lambda: mem["ratio"])
        self.assertLessEqual(p1, 4)
        self.assertGreaterEqual(gate.backpressure_events, 1)

        # Second heavy job MUST block while memory stays at 90% and job 1 is active
        admitted = threading.Event()
        def _waiter() -> None:
            p2 = gate.acquire("m2", lambda: 16, lambda: mem["ratio"])
            admitted.set()
            gate.release(p2)

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        time.sleep(0.12)
        self.assertFalse(admitted.is_set(), "Backpressure failed to block 2nd heavy job at 90% RAM")

        # Release job 1 -> job 2 immediately proceeds!
        gate.release(p1)
        self.assertTrue(admitted.wait(timeout=1.0))
        t.join(timeout=1.0)

    def test_fifo_ticket_order_eliminates_lock_barging(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16, enable_memory_backpressure=True)
        # Hold the sole slot at emergency memory watermark (k_cap=1) so all waiters queue deterministically.
        p0 = gate.acquire("holder", lambda: 16, lambda: 0.90)
        order: list[int] = []
        order_lock = threading.Lock()
        threads: list[threading.Thread] = []

        def _waiter(idx: int) -> None:
            p = gate.acquire(f"w{idx}", lambda: 16, lambda: 0.90)
            with order_lock:
                order.append(idx)
            # Brief work inside the gate before handing off to next FIFO ticket
            time.sleep(0.01)
            gate.release(p)

        for idx in range(6):
            t = threading.Thread(target=_waiter, args=(idx,), daemon=True)
            t.start()
            threads.append(t)
            # Wait until this thread has joined `_waiters` before launching the next
            deadline = time.monotonic() + 1.0
            while len(gate._waiters) < idx + 1 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(len(gate._waiters), idx + 1)

        gate.release(p0)
        for t in threads:
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(order, [0, 1, 2, 3, 4, 5])

    def test_aging_sjf_admits_short_tool_before_long_build(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16, enable_memory_backpressure=True, aging_rate=1.0)
        p0 = gate.acquire("holder", lambda: 16, lambda: 0.90)
        order: list[str] = []
        order_lock = threading.Lock()

        def _waiter(name: str, est: float) -> None:
            p = gate.acquire(name, lambda: 16, lambda: 0.90, est_exec_s=est)
            with order_lock:
                order.append(name)
            time.sleep(0.01)
            gate.release(p)

        # Queue a 12s long build FIRST, then a 1.5s short test SECOND -> short test must run first!
        t_long = threading.Thread(target=_waiter, args=("long_12s", 12.0), daemon=True)
        t_long.start()
        deadline = time.monotonic() + 1.0
        while len(gate._waiters) < 1 and time.monotonic() < deadline:
            time.sleep(0.002)

        t_short = threading.Thread(target=_waiter, args=("short_1.5s", 1.5), daemon=True)
        t_short.start()
        deadline = time.monotonic() + 1.0
        while len(gate._waiters) < 2 and time.monotonic() < deadline:
            time.sleep(0.002)

        gate.release(p0)
        t_long.join(timeout=2.0)
        t_short.join(timeout=2.0)
        self.assertEqual(order, ["short_1.5s", "long_12s"])

    def test_aging_sjf_prevents_starvation_of_long_build(self) -> None:
        gate = AdaptiveParallelGate(max_slots=4, total_cpus=16, enable_memory_backpressure=True, aging_rate=1.0)
        now = time.monotonic()
        # A 10s build waiting 9.5s scores 0.88, ahead of a fresh 1.5s tool.
        with gate._cond:
            gate._waiters[1] = (now - 9.5, 10.0)
            gate._waiters[2] = (now, 1.5)
            self.assertTrue(gate._is_best_waiter_locked(1, now))
            self.assertFalse(gate._is_best_waiter_locked(2, now))
            gate._waiters.clear()

    def test_convex_aging_crosses_short_job_score(self) -> None:
        gate = AdaptiveParallelGate(4, 16)
        for age, winner in [(2.0, 2), (5.5, 1)]:
            with self.subTest(age=age), gate._cond:
                gate._waiters = {1: (10.0 - age, 3.0), 2: (10.0, 0.7)}
                self.assertTrue(gate._is_best_waiter_locked(winner, 10.0))

    def test_session_accumulates_wait_across_admissions(self) -> None:
        gate = AdaptiveParallelGate(4, 16)
        with patch("runtime.scheduler.time.monotonic", side_effect=[10., 12., 13., 16.]):
            for _ in range(2):
                gate.release(gate.acquire("returning", lambda: 16, lambda: 0.2))
        self.assertEqual(gate._agent_qwait["returning"], (5., 16.))

        # The newcomer has an earlier ticket and a one-second head start.
        with gate._cond:
            gate._waiters[gate._next_ticket] = (19., 2., 0.)
            gate._next_ticket += 1
        with patch("runtime.scheduler.time.monotonic", return_value=20.), \
             patch.object(gate._cond, "wait", side_effect=AssertionError("returning agent lost priority")):
            gate.release(gate.acquire("returning", lambda: 16, lambda: 0.2))

    def test_psi_scales_slots_once_per_window_and_clamps_under_memory_pressure(self) -> None:
        gate = AdaptiveParallelGate(4, 16)
        pressure = Mock(return_value=(4., 0.1))
        with patch("runtime.scheduler.time.monotonic") as clock:
            def admit(now, mem_ratio):
                clock.return_value = now
                p = gate.acquire("a", lambda: 16, lambda: mem_ratio, cpu_pressure_fn=pressure)
                gate.release(p)
                return gate._effective_limits(16, mem_ratio)[1]

            base_cap = gate._effective_limits(16, 0.2)[1]
            expanded = admit(1., 0.2)
            self.assertGreater(expanded, base_cap)
            self.assertEqual(admit(1.1, 0.2), expanded)
            pressure.assert_called_once()
            pressure.return_value = (16., 0.8)
            self.assertLess(admit(1.25, 0.2), expanded)
            # High PSI with idle cores (active_cores < 0.88 * total_cpus) must not falsely contract!
            before_idle_psi = gate.snapshot()["psi_scale"]
            pressure.return_value = (8., 0.85)
            admit(1.5, 0.2)
            self.assertEqual(gate.snapshot()["psi_scale"], before_idle_psi)
            pressure.return_value = (4., 0.1)
            admit(1.75, 0.2)
            self.assertGreater(gate.snapshot()["psi_scale"], 1.)
            admit(1.76, 0.7)
            self.assertEqual(gate.snapshot()["psi_scale"], 1.)

    def test_work_conserving_expansion_under_sleeping_slot_holders_and_saturation_backoff(self) -> None:
        gate = AdaptiveParallelGate(8, 16)
        pressure = Mock(return_value=(6.0, 0.12))  # 10 cores idle while slots are full of sleeping/IO holders
        held: list[int] = []
        with patch("runtime.scheduler.time.monotonic") as clock:
            t = 1.0
            clock.return_value = t
            # Fill base slots
            for i in range(11):
                held.append(gate.acquire(f"h{i}", lambda: 16, lambda: 0.2, cpu_pressure_fn=pressure))
            # Advance ticks while slots are >= max_slots and CPU is under-utilized
            for _ in range(6):
                t += 0.3
                clock.return_value = t
                p = gate.acquire("extra", lambda: 16, lambda: 0.2, cpu_pressure_fn=pressure)
                held.append(p)
            # Concurrency expanded above budget=16 (up to 2*budget) while keeping p>=2
            self.assertGreater(gate._effective_limits(16, 0.2)[1], 16)
            self.assertGreater(gate.snapshot()["psi_scale"], 1.25)
            # Saturation immediately contracts psi_scale back down
            before_sat = gate.snapshot()["psi_scale"]
            pressure.return_value = (15.5, 0.72)
            t += 0.3
            clock.return_value = t
            with gate._cond:
                gate._waiting = 1
                gate._update_psi_scale_locked(t, 1.0, pressure)
                gate._waiting = 0
            self.assertLess(gate.snapshot()["psi_scale"], before_sat)
            # Memory pressure immediately clamps psi_scale to <= 1.0
            t += 0.3
            clock.return_value = t
            with gate._cond:
                gate._update_psi_scale_locked(t, 0.75, pressure)
            self.assertLessEqual(gate.snapshot()["psi_scale"], 1.0)
            for p in held:
                gate.release(p)
            # Idle decay returns psi_scale toward 1.0 when _active == 0 after idle gap
            with gate._cond:
                gate._psi_scale = 1.9
                gate._last_psi_update_s = t
                gate._waiting = 0
                gate._update_psi_scale_locked(t + 5.0, 1.0, pressure)
            self.assertEqual(gate.snapshot()["psi_scale"], 1.0)

    def test_bps_expansion_scale_invariant_memory_bound_and_close_unblocks_waiters(self) -> None:
        pressure = Mock(return_value=(4.0, 0.10))
        # 1. Small 16 GiB host with light resident usage (2 GiB = 12.5%) MUST still allow BPS expansion!
        gate_small = AdaptiveParallelGate(4, 8)
        held_s: list[int] = []
        with patch("runtime.scheduler.time.monotonic") as clock:
            t = 1.0
            for i in range(8):
                t += 0.3
                clock.return_value = t
                held_s.append(gate_small.acquire(
                    f"s{i}", lambda: 8, lambda: 0.125,
                    est_mem_mib=280.0, mem_max_mib=16 * 1024.0, cpu_pressure_fn=pressure,
                ))
            self.assertGreater(gate_small.snapshot()["psi_scale"], 1.25)
            for p in held_s:
                gate_small.release(p, reserved_mem_mib=280.0)

        # 2. Tight 20 GiB domain near 0.65 committed boundary clamps expansion, while 96 GiB expands freely.
        gate = AdaptiveParallelGate(8, 16)
        held: list[int] = []
        with patch("runtime.scheduler.time.monotonic") as clock:
            t = 1.0
            for i in range(11):
                t += 0.3
                clock.return_value = t
                # At 49% (10035 MiB) + 10*280 MiB (2800 MiB) -> committed = 12835 MiB vs 0.65*20 = 13312 MiB:
                # m_scale stays 1.0 (projected=0.64 < 0.65) yet headroom (477 MiB) < 2*280 MiB, so extra_safe_slots == 0!
                ratio = 0.25 if i < 8 else 0.49
                held.append(gate.acquire(
                    f"t{i}", lambda: 16, lambda r=ratio: r,
                    est_mem_mib=280.0, mem_max_mib=20 * 1024.0, cpu_pressure_fn=pressure,
                ))
            self.assertLessEqual(gate.snapshot()["psi_scale"], 1.25)
            for i in range(3):
                t += 0.3
                clock.return_value = t
                held.append(gate.acquire(
                    f"b{i}", lambda: 16, lambda: 0.25,
                    est_mem_mib=280.0, mem_max_mib=96 * 1024.0, cpu_pressure_fn=pressure,
                ))
            self.assertGreater(gate.snapshot()["psi_scale"], 1.25)
            for p in held:
                gate.release(p, reserved_mem_mib=280.0)

        # 3. close() immediately unblocks a waiting thread cleanly.
        gate2 = AdaptiveParallelGate(1, 2)
        p0 = gate2.acquire("h0", lambda: 2, lambda: 0.90)
        done = threading.Event()
        def waiter():
            gate2.acquire("w0", lambda: 2, lambda: 0.90)
            done.set()
        th = threading.Thread(target=waiter, daemon=True)
        th.start()
        self.assertFalse(done.wait(0.08))
        gate2.close()
        self.assertTrue(done.wait(1.0))
        gate2.release(p0)

    def test_prepare_external_command_uses_script_file_and_cleans_up(self) -> None:
        import subprocess
        import tempfile
        from pathlib import Path
        from runtime.scheduler import AgentOSRuntime

        rt = object.__new__(AgentOSRuntime)
        rt.enable_alignment = False
        rt.domain = Mock(fast_lane=Path("/nonexistent"))
        rt.reactive = Mock()
        rt.reactive.unregister_external.return_value = {"demoted": False, "sampled": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            multiline_cmd = "cat <<'EOF'\nhello 'world'\nEOF"
            wrapped, pidfile, cpufile = rt.prepare_external_command("k1", d, None, multiline_cmd, None, False)
            self.assertTrue(wrapped.startswith("setsid -w bash "))
            self.assertNotIn("<<'EOF'", wrapped)
            sf = pidfile.with_suffix(".sh")
            self.assertTrue(sf.is_file())
            cp = subprocess.run(["bash", "-c", wrapped], capture_output=True, text=True, check=True)
            self.assertEqual(cp.stdout.strip(), "hello 'world'")
            _, wall, cpu = rt.finish_external_command("k1", pidfile, cpufile)
            self.assertIsNotNone(wall)
            self.assertFalse(sf.exists())
            self.assertFalse(pidfile.exists())

    def test_projected_memory_caps_workers_blocks_peer_and_allows_solo_progress(self) -> None:
        gate = AdaptiveParallelGate(8, 16)

        def acquire(agent, estimate):
            return gate.acquire(agent, lambda: 16, lambda: 0.70, est_cores=8.,
                                est_mem_mib=estimate, mem_max_mib=1000.)

        first = acquire("first", 140.)
        self.assertEqual(first, 2)  # 180 MiB headroom fits two 64 MiB workers.
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 140.)

        def release_first(timeout):
            self.assertEqual(gate.snapshot()["predictive_mem_blocks"], 1)
            self.assertEqual(gate.snapshot()["active_parallel"], 1)
            gate.release(first, reserved_mem_mib=140.)

        # Projected usage is 97% with the first job, and still 90% when alone.
        with patch.object(gate._cond, "wait", side_effect=release_first) as wait:
            second = acquire("second", 200.)
        wait.assert_called_once()
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 200.)
        gate.release(second)
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 0.)

    def test_memory_release_preserves_other_active_reservations(self) -> None:
        gate = AdaptiveParallelGate(8, 16)
        first, second = [gate.acquire(name, lambda: 16, lambda: 0.2, est_mem_mib=size, mem_max_mib=1000.)
                         for name, size in [("first", 100.), ("second", 150.)]]
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 250.)
        gate.release(first, 100.)
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 150.)
        gate.release(second, 150.)
        self.assertEqual(gate.snapshot()["reserved_mem_mib"], 0.)

    def test_resident_base_admits_builds_until_headroom_or_psi_blocks(self) -> None:
        for cause in ("headroom", "psi"):
            with self.subTest(cause=cause):
                gate = AdaptiveParallelGate(4, 16)
                ratio, psi = 0.85, 0.0

                def acquire(agent, estimate):
                    return gate.acquire(agent, lambda: 16, lambda: ratio, est_mem_mib=estimate,
                                        mem_max_mib=14 * 1024, mem_psi_fn=lambda: psi)

                with patch.object(gate._cond, "wait", side_effect=AssertionError("unexpected serialization")):
                    held = [acquire(str(i), 200.) for i in range(4)]
                self.assertEqual(gate.snapshot()["reserved_mem_mib"], 800.)
                # Four 280 MiB-floored reservations leave ~260 MiB available on 14 GiB @ 85%.
                estimate = 400. if cause == "headroom" else 200.
                psi = 0.10 if cause == "psi" else 0.

                def recover(timeout):
                    nonlocal ratio, psi
                    self.assertEqual(ratio, 0.85, "admission remained blocked after recovery")
                    self.assertEqual(gate.snapshot()["predictive_mem_blocks"], 1)
                    self.assertEqual(gate.snapshot()["active_parallel"], 4)
                    ratio, psi = 0.78, 0.

                with patch.object(gate._cond, "wait", side_effect=recover) as wait:
                    peer = acquire("peer", estimate)
                wait.assert_called_once()
                gate.release(peer, estimate)
                for p in held:
                    gate.release(p, 200.)
                self.assertEqual(gate.snapshot()["reserved_mem_mib"], 0.)

    def test_memory_psi_serializes_without_an_estimate(self) -> None:
        gate = AdaptiveParallelGate(8, 16)
        first = gate.acquire("holder", lambda: 16, lambda: 0.2)
        with patch.object(gate._cond, "wait", side_effect=lambda timeout: gate.release(first)) as wait:
            peer = gate.acquire("peer", lambda: 16, lambda: 0.2, mem_psi_fn=lambda: 0.10)
        wait.assert_called_once()
        self.assertLessEqual(peer, 2)
        gate.release(peer)

    def test_96_gib_estimates_preserve_abundant_memory_admission(self) -> None:
        def admit_peers(**signals):
            gate = AdaptiveParallelGate(8, 16)
            with patch.object(gate._cond, "wait", side_effect=AssertionError("unexpected wait")):
                workers = [gate.acquire(str(i), lambda: 16, lambda: 0.2, **signals) for i in range(11)]
            self.assertEqual(gate.snapshot()["backpressure_events"], 0)
            return workers

        self.assertEqual(admit_peers(est_mem_mib=200., mem_max_mib=96 * 1024, mem_psi_fn=lambda: 0.),
                         admit_peers())

    def test_serial_lane_reserves_only_under_memory_pressure(self) -> None:
        rt = AgentOSRuntime.__new__(AgentOSRuntime)
        rt.enable_prediction = rt.enable_memory_backpressure = rt.enable_alignment = True
        rt.parallel_gate = AdaptiveParallelGate(8, 16)
        rt.domain = Mock(heavy_shared=Path("/heavy/shared"))
        rt.macro = Mock()
        rt.macro.current_heavy_budget.return_value = 16
        rt.telemetry = Mock(mem_max_mib=96 * 1024)
        rt.telemetry.live_cpu_pressure.return_value = (4., 0.)
        req = Mock(task_group="auto", agent_id="serial")
        for ratio, psi, est_mem, gated in [
            (0.2, 0., 200., False), (0.85, 0., 200., False), (0.88, 0., 64., False),
            (0.88, 0., 200., True), (0.2, 0.05, 200., True),
        ]:
            with self.subTest(ratio=ratio, psi=psi, est_mem=est_mem):
                rt.telemetry.live_mem_ratio.return_value = ratio
                rt.telemetry.live_mem_psi.return_value = psi
                lane, group, aligned, tokens, demote = rt.acquire_lane(
                    req, True, "low_parallel", tier="heavy_serial", est_mem_mib=est_mem)
                self.assertEqual((lane, group, aligned, demote), ("heavy_shared", rt.domain.heavy_shared, 1, False))
                self.assertEqual(tokens > 0, gated)
                self.assertEqual(rt.parallel_gate.snapshot()["reserved_mem_mib"], est_mem if gated else 0.)
                rt.release_lane(tokens, est_mem)
                self.assertEqual(rt.parallel_gate.snapshot()["allocated_tokens"], 0)
                self.assertEqual(rt.parallel_gate.snapshot()["reserved_mem_mib"], 0.)

    def test_abundant_ram_widened_bounded_processor_sharing(self) -> None:
        gate = AdaptiveParallelGate(max_slots=8, total_cpus=16, enable_memory_backpressure=True)
        # Under abundant RAM (25%), core-saturating k_cap = max(8, round(14 * 0.75)) = 10 heavy tools admit
        # immediately while still aligning each tool cleanly to `p >= 2` (preventing thread explosion).
        t0 = time.monotonic()
        held = [gate.acquire(f"h{i}", lambda: 14, lambda: 0.25) for i in range(10)]
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.25)
        self.assertTrue(all(p >= 2 for p in held))
        self.assertEqual(held[-1], 2)
        for p in held:
            gate.release(p)

    def test_burst_waits_at_unified_slot_cap(self) -> None:
        gate = AdaptiveParallelGate(8, 16)
        self.assertEqual(gate._effective_limits(14, .2)[1], 10)
        self.assertEqual(gate._effective_limits(16, .2)[1], 11)
        held = [gate.acquire(str(i), lambda: 16, lambda: .2) for i in range(11)]
        admitted = threading.Event()

        def burst():
            p = gate.acquire("burst", lambda: 16, lambda: .2, .01, 2., "aligned_burst")
            admitted.set()
            gate.release(p)

        thread = threading.Thread(target=burst, daemon=True)
        thread.start()
        try:
            self.assertFalse(admitted.wait(.08))
            self.assertEqual(gate.snapshot()["active_parallel"], 11)
            gate.release(held.pop())
            self.assertTrue(admitted.wait(1.))
        finally:
            for tokens in held:
                gate.release(tokens)
            thread.join(1.)

    def test_estimated_cores_limits_work_under_pressure(self) -> None:
        gate = AdaptiveParallelGate(8, 16)
        self.assertEqual(gate.acquire("a", lambda: 16, lambda: .75, est_cores=1.), 1)
        gate.release(1)
        self.assertEqual(gate.acquire("a", lambda: 16, lambda: .75, est_cores=4.), 4)
        gate.release(4)

    def test_reactive_cpu_parallelism_and_migration(self) -> None:
        macro = MacroBudgetController(None, list(range(16)), use_cpu_weight=True)
        macro.enter_light()
        monitor = ReactiveFallbackMonitor(Path("/unused"), on_demote=macro.demote_light)
        for cpu, eff, pids, mem, expected in [
            (.5, 1., 4, 10., False), (.9, 1.39, 5, 50., False), (.4, 2., 2, 80., True),
            (.01, .2, 8, 50., True), (.01, .2, 1, 512., True), (1.25, 1., 2, 10., True),
        ]:
            self.assertEqual(monitor._should_demote(cpu, eff, pids, mem), expected)
        tight = ReactiveFallbackMonitor(Path("/unused"), trigger_s=.15)
        self.assertTrue(tight._should_demote(.15, 1., 1, 10.))
        monitor.register(Mock(pid=123), allow_demote=True)
        info = monitor._tracked[123]
        with patch("runtime.reactive_fallback.sample_pgid_metrics", return_value=(8, 50., .4)), \
             patch("runtime.reactive_fallback.migrate_pgid_to_cgroup", side_effect=[0, 2]) as migrate:
            for expected in (False, True, True):
                monitor._sample(monitor._tracked, 123, info, 123, info["first_seen_s"])
                self.assertEqual(info["demoted"], expected)
            self.assertEqual(migrate.call_count, 2)
            self.assertEqual(monitor.demotion_count, 1)
            self.assertEqual(macro.compute_desired_lane_weights(), (100, 1000))
            self.assertEqual(macro.snapshot()["heavy_core_demand"], 1.)
            macro.exit_heavy(1.)
            self.assertEqual(macro.compute_desired_lane_weights(), (100, 100))


if __name__ == "__main__":
    unittest.main()
