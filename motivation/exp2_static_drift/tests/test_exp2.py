"""Offline unit tests for Experiment 2 harness & analysis logic (synthetic fixtures only)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402
import cgroup_pool  # noqa: E402
import run_sweep  # noqa: E402
import trace_runner  # noqa: E402


class TestExp2Components(unittest.TestCase):
    def test_compute_group_cpus_partition_and_shared(self) -> None:
        cpus = list(range(40, 52))
        shared = cgroup_pool.compute_group_cpus(cpus, None)
        for fam in cgroup_pool.FAMILIES:
            self.assertEqual(shared[fam], cpus)

        part = cgroup_pool.compute_group_cpus(cpus, {"qa": 8, "bcb": 2, "swe": 2})
        self.assertEqual(part["qa"], list(range(40, 48)))
        self.assertEqual(part["bcb"], [48, 49])
        self.assertEqual(part["swe"], [50, 51])
        # Disjoint union == total_cpus
        union = sorted(c for v in part.values() for c in v)
        self.assertEqual(union, cpus)

        with self.assertRaises(ValueError):
            cgroup_pool.compute_group_cpus(cpus, {"qa": 6, "bcb": 6, "swe": 0})
        with self.assertRaises(ValueError):
            cgroup_pool.compute_group_cpus(cpus, {"qa": 6, "bcb": 4, "swe": 4})

    def test_parse_cpu_range(self) -> None:
        self.assertEqual(cgroup_pool.parse_cpu_range("40-43"), [40, 41, 42, 43])
        self.assertEqual(cgroup_pool.parse_cpu_range("40,42-44,47"), [40, 42, 43, 44, 47])

    def test_extract_task_spec_causal_order_and_path_remap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "hotpot-fake-01"
            (root / "workspace").mkdir(parents=True)
            (root / "metadata.json").write_text(json.dumps({"data": "/tmp/fake-data"}), encoding="utf-8")
            (root / "summary.json").write_text(
                json.dumps({"wall_s": 12.0, "phase_wall_s": {"tool_only": 2.0}, "cpu_s": 1.5}),
                encoding="utf-8",
            )
            events = [
                {"monotonic_s": 10.5, "event": "model_request_end", "start_s": 10.0, "end_s": 10.5},
                {"monotonic_s": 10.6, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "t1", "tool_name": "Read", "tool_input": {"file_path": str(root / "workspace" / "question.txt")}}},
                {"monotonic_s": 10.7, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "t1", "tool_name": "Read"}},
                {"monotonic_s": 12.0, "event": "model_request_end", "start_s": 11.0, "end_s": 12.0},
                {"monotonic_s": 12.1, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "t2", "tool_name": "Bash", "tool_input": {"command": 'python search.py "hello"'}}},
                {"monotonic_s": 12.5, "event": "hook", "payload": {"hook_event_name": "PostToolUseFailure", "tool_use_id": "t2", "tool_name": "Bash"}},
            ]
            (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            spec = trace_runner.extract_task_spec({"instance_id": "5ae63dad55429929b0807afe", "source": str(root)}, "/usr/bin/python3")
            self.assertEqual(spec.family, "qa")
            self.assertEqual([s.kind for s in spec.steps], ["model_wait", "tool", "model_wait", "tool"])
            self.assertAlmostEqual(spec.steps[0].duration_s, 0.5, places=4)
            self.assertEqual(spec.steps[1].tool_name, "Read")
            self.assertFalse(spec.steps[1].expected_failed)
            self.assertTrue(spec.steps[3].expected_failed)

            remapped = trace_runner.remap_paths(spec.steps[1].tool_input, spec.original_workspace, "/new/ws")
            self.assertEqual(remapped["file_path"], "/new/ws/question.txt")

    def test_drift_and_penalty_calculation(self) -> None:
        def make_cell(overall_tool: float, qa: float, bcb: float, swe: float) -> dict:
            return {
                "overall": {"mean_tool_total_s": {"mean": overall_tool}},
                "by_family": {
                    "qa": {"mean_tool_total_s": {"mean": qa}},
                    "bcb": {"mean_tool_total_s": {"mean": bcb}},
                    "swe": {"mean_tool_total_s": {"mean": swe}},
                },
            }

        cells = {
            "qa_dominant": {
                "qa_heavy_8_2_2": make_cell(5.0, 4.0, 8.0, 6.0),
                "bcb_heavy_2_8_2": make_cell(10.0, 12.0, 4.0, 6.0),
            },
            "code_dominant": {
                "qa_heavy_8_2_2": make_cell(12.0, 4.0, 16.0, 10.0),
                "bcb_heavy_2_8_2": make_cell(6.0, 10.0, 5.0, 6.0),
            },
        }
        drift = analyze.compute_drift_and_penalties(
            cells, ["qa_dominant", "code_dominant"], ["qa_heavy_8_2_2", "bcb_heavy_2_8_2"], "mean_tool_total_s"
        )
        self.assertTrue(drift["drift_observed"])
        self.assertEqual(drift["best_per_regime"]["qa_dominant"]["policy"], "qa_heavy_8_2_2")
        self.assertEqual(drift["best_per_regime"]["code_dominant"]["policy"], "bcb_heavy_2_8_2")
        self.assertAlmostEqual(drift["max_penalty_pct"], 100.0, places=4)


if __name__ == "__main__":
    unittest.main()
