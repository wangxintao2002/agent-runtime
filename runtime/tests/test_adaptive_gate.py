"""Unit tests for AdaptiveParallelGate: 1->K adaptive parallelism & memory-watermark backpressure."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.scheduler import AdaptiveParallelGate, default_heavy_slots, memory_backpressure_scale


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


if __name__ == "__main__":
    unittest.main()
