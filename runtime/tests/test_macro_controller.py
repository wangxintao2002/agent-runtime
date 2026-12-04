"""Unit tests for MacroBudgetController: demand-proportional reservation, fairness floor, proactive LLM reclaim."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.macro_controller import MacroBudgetController


class TestMacroBudgetController(unittest.TestCase):
    def test_16core_demand_proportional_reservation_and_fairness_floor(self) -> None:
        cpus16 = list(range(34, 50))
        mc = MacroBudgetController(
            domain=None, total_cpus=cpus16, soft_reserve_frac=0.35, max_reserve_frac=0.50, hysteresis_s=0.05
        )

        # Idle -> 100% work-conserving reclaim (all 16 cores available to heavy)
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 16)

        # 1 light call -> reserve 1 clean core (15 for heavy)
        mc.enter_light()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 15)

        # 2 active QA calls + 1 light -> reserve 3 clean cores (13 for heavy, no over-reservation!)
        mc.enter_qa()
        mc.enter_qa()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 13)

        # Heavy QA load under normal latency -> respects soft 35% cap (6 clean cores, >= 10 for heavy)
        for _ in range(10):
            mc.enter_qa()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 10)

        # Only under sustained severe QA latency saturation (>1.2s EMA) may burst to hard 50% cap (8 clean, >=8 floor)
        mc.exit_qa(latency_s=2.5)
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 8)

    def test_proactive_llm_wait_reclaim_bypasses_hysteresis(self) -> None:
        cpus16 = list(range(34, 50))
        mc = MacroBudgetController(domain=None, total_cpus=cpus16, hysteresis_s=5.0)
        mc.enter_qa()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 15)
        mc.exit_qa(latency_s=0.3)

        # Without LLM-wait signal, long 5s hysteresis holds clean cores briefly
        self.assertLess(len(mc.compute_desired_heavy_cpus()), 16)

        # Gateway reports QA agent entered remote LLM wait -> immediate zero-lag reclaim of ALL 16 cores!
        mc.enter_llm_wait("qa_agent_1", "qa")
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 16)
        self.assertEqual(mc.proactive_reclaim_count, 1)


    def test_zero_label_fast_lane_scales_clean_cores_and_reclaims_on_llm_wait(self) -> None:
        cpus16 = list(range(34, 50))
        mc = MacroBudgetController(domain=None, total_cpus=cpus16, hysteresis_s=5.0)
        # 6 unlabeled fast-lane interactive calls reserve 3 clean cores proportionally (zero LC/QA label!)
        for _ in range(6):
            mc.enter_light()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 13)
        for _ in range(6):
            mc.exit_light(latency_s=0.2)
        # Hysteresis holds briefly until unlabeled agent enters remote LLM wait -> immediate full reclaim!
        self.assertLess(len(mc.compute_desired_heavy_cpus()), 16)
        mc.enter_llm_wait("anon_agent_1", "auto")
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 16)
        self.assertEqual(mc.proactive_reclaim_count, 1)

    def test_unlabeled_fast_latency_does_not_trigger_lc_50pct_burst(self) -> None:
        cpus16 = list(range(16))
        mc = MacroBudgetController(
            domain=None, total_cpus=cpus16, soft_reserve_frac=0.35, max_reserve_frac=0.50, hysteresis_s=0.05
        )
        # Routine multi-second shell pipelines (e.g. jq over large logs) must NOT pollute LC burst EMA.
        for _ in range(5):
            mc.enter_light()
            mc.exit_light(latency_s=3.5)
        self.assertEqual(mc.snapshot()["qa_latency_ema_s"], 0.0)

        # Even under heavy concurrent fast-lane bursts + active heavy jobs, unlabeled fast-lane exclusive
        # reservation stays capped at <= 25% (4 cores), keeping >= 12 cores for the heavy pool!
        for _ in range(8):
            mc.enter_heavy()
        for _ in range(12):
            mc.enter_light()
        self.assertGreaterEqual(len(mc.compute_desired_heavy_cpus()), 12)

    def test_heavy_aware_fast_lane_reservation_scales_with_contention(self) -> None:
        cpus16 = list(range(16))
        mc = MacroBudgetController(domain=None, total_cpus=cpus16, hysteresis_s=0.05)
        # Heavy pool saturated (10 active heavy) + 2 light calls -> reserve only 1 clean core (15 for heavy)
        for _ in range(10):
            mc.enter_heavy()
        mc.enter_light()
        mc.enter_light()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 15)
        # Heavy finishes -> light calls can reserve proportionally without starving anyone
        for _ in range(10):
            mc.exit_heavy()
        for _ in range(4):
            mc.enter_light()
        self.assertEqual(len(mc.compute_desired_heavy_cpus()), 13)


if __name__ == "__main__":
    unittest.main()
