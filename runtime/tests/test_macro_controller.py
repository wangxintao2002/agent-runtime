"""Unit tests for MacroBudgetController: demand-proportional reservation, fairness floor, proactive LLM reclaim."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.cgroup_manager import RuntimeCgroupDomain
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

    def test_live_core_demand_drives_weights_without_cpuset_writes(self) -> None:
        cases = [
            (2, 20, (250, 1350)), (5, 20, (550, 1050)), (10, 20, (800, 800)),
            (12, 4, (1200, 400)), (0, 20, (100, 1000)), (10, 0, (1000, 100)),
        ]
        for light, heavy, expected in cases:
            with self.subTest(light=light, heavy=heavy):
                domain = Mock()
                domain.set_heavy_cpus.return_value = {}
                mc = MacroBudgetController(domain, list(range(16)), use_cpu_weight=True)
                self.assertEqual(mc.compute_desired_lane_weights(), (100, 100))
                if heavy:
                    mc.enter_heavy(heavy)
                for _ in range(light):
                    mc.enter_light()
                mc._apply_if_changed()
                mc._apply_if_changed()
                domain.set_lane_weights.assert_called_once_with(*expected)
                domain.set_heavy_cpus.assert_not_called()
                snap = mc.snapshot()
                self.assertEqual(snap["heavy_core_demand"], heavy)
                self.assertEqual(snap["reconfig_count"], 0)
                self.assertEqual(snap["weight_update_count"], 1)
                mc.enter_qa()
                mc._apply_if_changed()
                self.assertLess(mc.current_heavy_budget(), 16)
                mc.exit_qa()
                if heavy:
                    mc.exit_heavy(heavy)
                for _ in range(light):
                    mc.exit_light()
                mc._apply_if_changed()
                self.assertEqual(mc.current_heavy_budget(), 16)
                self.assertEqual(mc.snapshot()["reconfig_count"], 2)
                self.assertEqual(mc.compute_desired_lane_weights(), (100, 100))

    def test_optional_cpu_delegation_and_kernel_weight_range(self) -> None:
        for cpu_available, denied in ((True, False), (True, True), (False, False)):
            with self.subTest(cpu=cpu_available, denied=denied), tempfile.TemporaryDirectory() as td:
                delegated = Path(td)
                required = "cpuset memory pids"
                (delegated / "cgroup.controllers").write_text(required + (" cpu" if cpu_available else ""))
                (delegated / "cgroup.subtree_control").write_text(required)
                write = Path.write_text

                def kernel_write(path, data, **kwargs):
                    if data == "+cpu\n" and denied:
                        raise PermissionError
                    return write(path, data, **kwargs)

                with patch("runtime.cgroup_manager.resolve_delegated_cgroup_root", return_value=delegated), \
                     patch.object(RuntimeCgroupDomain, "set_heavy_cpus"), patch.object(Path, "write_text", kernel_write):
                    dom = RuntimeCgroupDomain.create([0, 1], numa_node=0)
                self.assertEqual(dom.has_cpu_weight, cpu_available and not denied)
                if dom.has_cpu_weight:
                    for parent in (delegated, dom.root, dom.heavy_parent):
                        self.assertIn("+cpu", (parent / "cgroup.subtree_control").read_text())
                    self.assertEqual((dom.lc_lane / "cpu.weight").read_text().strip(), "1000")
                    self.assertEqual((dom.fast_lane / "cpu.weight").read_text().strip(), "100")
                    dom.set_lane_weights(0, 12345)
                    self.assertEqual((dom.fast_lane / "cpu.weight").read_text().strip(), "1")
                    self.assertEqual((dom.heavy_parent / "cpu.weight").read_text().strip(), "10000")
                else:
                    dom.set_lane_weights(10, 100)
                    self.assertFalse((dom.fast_lane / "cpu.weight").exists())


if __name__ == "__main__":
    unittest.main()
