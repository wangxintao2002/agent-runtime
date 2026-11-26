"""Offline unit tests for Experiment 4 + 5b scheduling primitives and error injection."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cgroup_tier  # noqa: E402
import run_exp4  # noqa: E402


class TestExp4OracleReactiveTolerance(unittest.TestCase):
    def test_cpu_parse_and_lane_mapping(self) -> None:
        cpus = cgroup_tier.parse_cpu_range("40-45")
        self.assertEqual(cpus, [40, 41, 42, 43, 44, 45])
        lm = run_exp4.lane_cpu_mapping("two_tier_oracle", cpus)
        self.assertEqual(lm["qa"], [40, 41, 42, 43, 44, 45])
        self.assertEqual(lm["fast"], [40, 41, 42, 43, 44, 45])
        self.assertEqual(lm["heavy"], [43, 44, 45])

    def test_deterministic_noise_injection_rate(self) -> None:
        # 1000 deterministic probes at 20% error rate should flip ~20% reproducibly
        flips1 = [run_exp4.inject_prediction_noise(True, 0.20, f"call_{i}", seed=42) for i in range(1000)]
        flips2 = [run_exp4.inject_prediction_noise(True, 0.20, f"call_{i}", seed=42) for i in range(1000)]
        self.assertEqual(flips1, flips2)
        err_rate = sum(1 for x in flips1 if not x) / len(flips1)
        self.assertGreater(err_rate, 0.16)
        self.assertLess(err_rate, 0.24)
        # 0% error must never flip
        self.assertTrue(all(run_exp4.inject_prediction_noise(True, 0.0, f"c_{i}", seed=42) for i in range(100)))
        self.assertTrue(all(not run_exp4.inject_prediction_noise(False, 0.0, f"c_{i}", seed=42) for i in range(100)))

    def test_fifo_gate_strict_order(self) -> None:
        gate = run_exp4.FifoGate(1)
        gate.acquire()
        order: list[int] = []
        import threading, time

        def w(idx: int) -> None:
            gate.acquire()
            order.append(idx)
            gate.release()

        t1 = threading.Thread(target=w, args=(1,))
        t2 = threading.Thread(target=w, args=(2,))
        t1.start(); time.sleep(0.02)
        t2.start(); time.sleep(0.02)
        gate.release()
        t1.join(); t2.join()
        self.assertEqual(order, [1, 2])

    def test_16core_proportional_reclaimer_and_diskstats(self) -> None:
        cpus16 = list(range(34, 50))
        rec = run_exp4.DynamicMacroReclaimer(domain=None, cpus=cpus16)  # type: ignore[arg-type]
        self.assertEqual(len(rec._desired_heavy_cpus()), 16)
        rec.enter_light()
        self.assertEqual(len(rec._desired_heavy_cpus()), 15)
        rec.enter_qa()
        self.assertEqual(len(rec._desired_heavy_cpus()), 13)
        for _ in range(4):
            rec.enter_qa()
        self.assertEqual(len(rec._desired_heavy_cpus()), 8)
        ds = cgroup_tier.read_host_diskstats()
        self.assertIn("read_sectors", ds)


if __name__ == "__main__":
    unittest.main()
