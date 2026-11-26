"""Unit tests for Experiment 1 workload characterization (synthetic fixtures only)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def make_synthetic_task(
    root: Path,
    name: str,
    family_hint: str,
    events: list[dict],
    resources: list[dict],
    wall_s: float = 10.0,
) -> dict:
    tdir = root / name
    tdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(tdir / "events.jsonl", events)
    write_jsonl(tdir / "resources.jsonl", resources)
    (tdir / "window.json").write_text(json.dumps({"start_s": 100.0, "end_s": 100.0 + wall_s}), encoding="utf-8")
    (tdir / "observation-quality.json").write_text(
        json.dumps({"valid": True, "gap_p95_s": 0.05, "gap_max_s": 0.06}), encoding="utf-8"
    )
    (tdir / "summary.json").write_text(
        json.dumps({
            "wall_s": wall_s,
            "phase_wall_s": {"model_only": wall_s * 0.7, "tool_only": wall_s * 0.25, "overlap": 0.0, "other": wall_s * 0.05},
            "cpu_s": 2.0,
            "mean_cpu_cores": 2.0 / wall_s,
            "cgroup_memory_sampled_peak_mib": 150.0,
            "cgroup_memory_peak_mib": None,
            "model_request_count": 3,
            "tools_rejected_without_hooks": {"rej_1": "Edit"},
        }),
        encoding="utf-8",
    )
    return {"instance_id": family_hint, "source": str(tdir)}


class TestExp1Characterization(unittest.TestCase):
    def test_command_classifier(self) -> None:
        self.assertEqual(analyze.classify_command("Read", {"file_path": "a.py"}), "read")
        self.assertEqual(analyze.classify_command("Bash", {"command": "python -m pytest -q"}), "test_runner")
        self.assertEqual(analyze.classify_command("Bash", {"command": "python check.py"}), "test_runner")
        self.assertEqual(analyze.classify_command("Bash", {"command": 'python search.py "foo"'}), "search_service")
        self.assertEqual(analyze.classify_command("Bash", {"command": "MPLBACKEND=Agg python -c 'print(1)'"}), "python_exec")
        self.assertEqual(analyze.classify_command("Bash", {"command": "git status && ls -la"}), "shell_inspect")
        self.assertEqual(analyze.classify_command("Bash", {"command": "ls -la && python -m pytest"}), "test_runner")

    def test_interpolation_overlap_and_missing_sample_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 50ms samples from t=100.00 to t=104.00
            resources = []
            cpu_usec = 0
            for i in range(81):
                t = 100.0 + i * 0.05
                # Heavy 2.0-core burst between t=101.00 and t=102.00 (100_000 usec per 50ms)
                if 21 <= i <= 40:
                    cpu_usec += 100_000
                    mem = 200 * 2**20
                    pids = 16
                else:
                    cpu_usec += 5_000
                    mem = 100 * 2**20
                    pids = 10
                resources.append({
                    "monotonic_s": t,
                    "pool": {
                        "memory.current": mem,
                        "memory.peak": None,
                        "memory.stat": None,
                        "pids.current": pids,
                        "cpu.stat": {"usage_usec": cpu_usec},
                    },
                })

            events = [
                # Call 1: sub-50ms Read call (100.01 -> 100.03): 0 samples strictly inside!
                {"monotonic_s": 100.01, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c1", "tool_name": "Read", "tool_input": {"file_path": "x"}}},
                {"monotonic_s": 100.03, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c1", "tool_name": "Read"}},
                # Call 2: 1.0s heavy non-overlapping pytest (101.00 -> 102.00)
                {"monotonic_s": 101.00, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c2", "tool_name": "Bash", "tool_input": {"command": "pytest -q"}}},
                {"monotonic_s": 102.00, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c2", "tool_name": "Bash"}},
                # Call 3 & 4: overlapping sibling calls (102.50 -> 103.00 and 102.70 -> 103.20)
                {"monotonic_s": 102.50, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c3", "tool_name": "Bash", "tool_input": {"command": "git status"}}},
                {"monotonic_s": 102.70, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c4", "tool_name": "Bash", "tool_input": {"command": "ls -la"}}},
                {"monotonic_s": 103.00, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c3", "tool_name": "Bash"}},
                {"monotonic_s": 103.20, "event": "hook", "payload": {"hook_event_name": "PostToolUseFailure", "tool_use_id": "c4", "tool_name": "Bash"}},
            ]

            entry = make_synthetic_task(root, "task1", "org__repo-1", events, resources)
            res = analyze.analyze_single_task(entry)
            task = res["task"]
            calls = {c["tool_use_id"]: c for c in res["calls"]}

            self.assertEqual(task["family"], "swe")
            self.assertEqual(task["executed_tool_calls"], 4)
            self.assertEqual(task["failed_tool_calls"], 1)
            self.assertEqual(task["rejected_without_hooks"], 1)
            self.assertEqual(task["overlapping_tool_calls"], 2)
            self.assertFalse(task["mem_peak_available"])
            self.assertFalse(task["mem_stat_available"])

            # Call 1: sub-sample -> peak memory & pids MUST remain None (never zero-filled)
            c1 = calls["c1"]
            self.assertTrue(c1["sub_sample_interval"])
            self.assertIsNone(c1["mem_peak_mib"])
            self.assertIsNone(c1["mem_delta_mib"])
            self.assertIsNone(c1["pids_peak"])
            self.assertIsNone(c1["effective_cores"])

            # Call 2: 1.0s at 2.0 cores, +100 MiB, +6 pids
            c2 = calls["c2"]
            self.assertFalse(c2["overlapping_sibling_tool"])
            self.assertEqual(c2["cmd_class"], "test_runner")
            self.assertAlmostEqual(c2["duration_s"], 1.0, places=4)
            self.assertAlmostEqual(c2["cpu_s"], 2.0, places=2)
            self.assertAlmostEqual(c2["effective_cores"], 2.0, places=2)
            self.assertAlmostEqual(c2["peak_50ms_cores"], 2.0, places=2)
            self.assertAlmostEqual(c2["first_500ms_peak_cores"], 2.0, places=2)
            self.assertAlmostEqual(c2["mem_delta_mib"], 100.0, places=2)
            self.assertEqual(c2["pids_delta"], 6)

            # Call 3 & 4: flagged overlapping -> effective_cores and peak_50ms_cores remain None
            self.assertTrue(calls["c3"]["overlapping_sibling_tool"])
            self.assertTrue(calls["c4"]["overlapping_sibling_tool"])
            self.assertTrue(calls["c4"]["failed"])
            self.assertIsNone(calls["c3"]["effective_cores"])
            self.assertIsNone(calls["c4"]["peak_50ms_cores"])

            # Pareto sums to 100%
            pareto = analyze.build_pareto_table(res["calls"], analyze.DURATION_TIERS)
            self.assertAlmostEqual(sum(r["call_share_pct"] for r in pareto), 100.0, places=6)
            self.assertAlmostEqual(sum(r["wall_share_pct"] for r in pareto), 100.0, places=6)
            self.assertAlmostEqual(sum(r["cpu_share_pct"] for r in pareto), 100.0, places=6)


if __name__ == "__main__":
    unittest.main()
