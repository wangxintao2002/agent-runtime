"""Offline unit tests for Experiment 3 cgroup math, pre-exec classification, and arrival schedule."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cgroup_slots  # noqa: E402
import workloads  # noqa: E402


class TestExp3MicroContention(unittest.TestCase):
    def test_cpu_range_and_partition(self) -> None:
        cpus = cgroup_slots.parse_cpu_range("44-51")
        self.assertEqual(cpus, [44, 45, 46, 47, 48, 49, 50, 51])
        self.assertEqual(cgroup_slots.partition_cpus(cpus, 4), [[44, 45], [46, 47], [48, 49], [50, 51]])
        self.assertEqual(cgroup_slots.partition_cpus(cpus, 2), [[44, 45, 46, 47], [48, 49, 50, 51]])
        with self.assertRaises(ValueError):
            cgroup_slots.partition_cpus(cpus, 3)

    def test_preexec_light_heavy_classifier_matches_exp5a_rule(self) -> None:
        self.assertTrue(workloads.classify_preexec_heavy("Bash", {"command": "python check.py"}))
        self.assertTrue(workloads.classify_preexec_heavy("Bash", {"command": "python -m pytest -q zarr/tests/test_meta.py"}))
        self.assertFalse(workloads.classify_preexec_heavy("Bash", {"command": "git log --oneline -20"}))
        self.assertFalse(workloads.classify_preexec_heavy("Bash", {"command": "grep -rn foo bar/"}))
        self.assertFalse(workloads.classify_preexec_heavy("Read", {"file_path": "a.py"}))

    def test_thread_cap_env(self) -> None:
        base = {"PATH": "/usr/bin", "OMP_NUM_THREADS": "16"}
        uncapped = workloads.apply_thread_cap(base, None)
        self.assertNotIn("OMP_NUM_THREADS", uncapped)
        capped = workloads.apply_thread_cap(base, 1)
        self.assertEqual(capped["OMP_NUM_THREADS"], "1")
        self.assertEqual(capped["OPENBLAS_NUM_THREADS"], "1")

    def test_3b_arrival_schedule_determinism_and_ratios(self) -> None:
        s1 = workloads.generate_3b_arrival_schedule(n_light=40, n_heavy=10, window_s=12.0, seed=123)
        s2 = workloads.generate_3b_arrival_schedule(n_light=40, n_heavy=10, window_s=12.0, seed=123)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 50)
        self.assertEqual(sum(1 for e in s1 if e["true_class"] == "light"), 40)
        self.assertEqual(sum(1 for e in s1 if e["true_class"] == "heavy"), 10)
        self.assertTrue(all(a["arrival_s"] <= b["arrival_s"] for a, b in zip(s1, s1[1:])))


if __name__ == "__main__":
    unittest.main()
