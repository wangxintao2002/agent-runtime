"""Offline unit tests for Experiment 5a anti-leakage, causality, and high-CPU metric math."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate  # noqa: E402
import extract_dataset  # noqa: E402


class TestExp5aPredictability(unittest.TestCase):
    def test_path_sanitization_strips_workspace_and_run_id(self) -> None:
        ws = "/home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/universe-online-20261018-01/workspace"
        run = "/home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/universe-online-20261018-01"
        cmd = f"python -m pytest {ws}/tests/test_a.py && cat /tmp/debug.log"
        san = extract_dataset.sanitize_text(cmd, ws, run)
        self.assertNotIn("universe-online", san)
        self.assertNotIn("/home/wxt", san)
        self.assertIn("<WORKSPACE>/tests/test_a.py", san)
        self.assertIn("<TMPPATH>", san)

    def test_strict_causal_history_excludes_overlapping_and_future_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "fake-swe-1"
            tdir.mkdir()
            (tdir / "window.json").write_text(json.dumps({"start_s": 100.0, "end_s": 110.0}), encoding="utf-8")
            (tdir / "observation-quality.json").write_text(json.dumps({"valid": True}), encoding="utf-8")
            (tdir / "summary.json").write_text(json.dumps({"tools_rejected_without_hooks": {}}), encoding="utf-8")

            # 50ms cgroup samples from t=100.0 to 106.0
            res_lines = []
            cpu_u = 0
            for i in range(121):
                t = 100.0 + i * 0.05
                # Call 1 (100.5..101.5): 4 CPU-s -> 200_000 usec per 50ms
                if 11 <= i <= 30:
                    cpu_u += 200_000
                else:
                    cpu_u += 10_000
                res_lines.append(json.dumps({
                    "monotonic_s": t,
                    "pool": {"cpu.stat": {"usage_usec": cpu_u}, "memory.peak": None, "memory.stat": None},
                }))
            (tdir / "resources.jsonl").write_text("\n".join(res_lines) + "\n", encoding="utf-8")

            events = [
                # Call 1 (100.5 -> 101.5): completed non-overlapping heavy pytest
                {"monotonic_s": 100.5, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c1", "tool_name": "Bash", "tool_input": {"command": "pytest -q"}}},
                {"monotonic_s": 101.5, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c1", "tool_name": "Bash"}},
                # Call 2 (102.0 -> 104.0) overlaps Call 3 (102.5 -> 103.0)!
                {"monotonic_s": 102.0, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c2", "tool_name": "Bash", "tool_input": {"command": "git status"}}},
                {"monotonic_s": 102.5, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c3", "tool_name": "Read", "tool_input": {"file_path": "a.py"}}},
                {"monotonic_s": 103.0, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c3", "tool_name": "Read"}},
                {"monotonic_s": 104.0, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c2", "tool_name": "Bash"}},
                # Call 4 (104.5 -> 105.0): starts after c1, c2, c3 finished
                {"monotonic_s": 104.5, "event": "hook", "payload": {"hook_event_name": "PreToolUse", "tool_use_id": "c4", "tool_name": "Bash", "tool_input": {"command": "pytest tests/test_x.py"}}},
                {"monotonic_s": 105.0, "event": "hook", "payload": {"hook_event_name": "PostToolUse", "tool_use_id": "c4", "tool_name": "Bash"}},
            ]
            (tdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            out = extract_dataset.process_one_task({"instance_id": "org__repo-12", "source": str(tdir)})
            recs = {r["tool_use_id"]: r for r in out["records"]}

            self.assertEqual(recs["c1"]["swe_repo"], "org__repo")
            self.assertTrue(recs["c1"]["cpu_attributable"])
            self.assertAlmostEqual(recs["c1"]["cpu_s"], 4.0, places=1)
            # Call 1 has 0 prior completed calls
            self.assertEqual(recs["c1"]["causal_history"]["prior_completed_calls"], 0)
            self.assertIsNone(recs["c1"]["causal_history"]["prev_call_cpu_s"])

            # Call 2 & Call 3 overlap -> NOT cpu_attributable; Call 3 must NOT see Call 2 (still in-flight!)
            self.assertTrue(recs["c2"]["overlapping_sibling_tool"])
            self.assertFalse(recs["c2"]["cpu_attributable"])
            self.assertTrue(recs["c3"]["overlapping_sibling_tool"])
            self.assertEqual(recs["c3"]["causal_history"]["prior_completed_calls"], 1)  # only c1 finished!

            # Call 4 sees 3 completed prior calls (c1, c2, c3), but prior CPU history only includes c1 (non-overlapping)
            self.assertEqual(recs["c4"]["causal_history"]["prior_completed_calls"], 3)
            self.assertEqual(recs["c4"]["causal_history"]["prior_high_cpu_count_ge2"], 1)
            self.assertAlmostEqual(recs["c4"]["causal_history"]["prior_same_class_mean_cpu_s"], 4.0, places=1)

    def test_high_cpu_metrics_and_group_split_disjointness(self) -> None:
        # 5 calls: true CPU = [0.1, 0.2, 1.0, 4.0, 10.0], total = 15.3 CPU-s
        # Threshold >= 2.0 => true positives are indices 3, 4 (sum = 14.0 CPU-s)
        # Predict [0, 1, 0, 1, 0] => TP=1 (idx 3, cpu=4.0), FP=1 (idx 1, cpu=0.2), FN=1 (idx 4, cpu=10.0), TN=2
        y_cpu = np.array([0.1, 0.2, 1.0, 4.0, 10.0])
        y_pred = np.array([0, 1, 0, 1, 0])
        m = evaluate.eval_high_cpu_at_pred(y_cpu, y_pred, threshold_s=2.0)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 2))
        self.assertAlmostEqual(m["recall_tpr"], 0.5, places=6)
        self.assertAlmostEqual(m["fpr"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(m["tp_share_of_total_attributable_cpu_pct"], 100.0 * 4.0 / 15.3, places=4)
        self.assertAlmostEqual(m["tp_share_of_true_high_cpu_pct"], 100.0 * 4.0 / 14.0, places=4)

        # Verify SWE repo holdout disjointness
        fake_rows = [
            {"instance_id": f"r{r}-t{t}", "family": "swe", "swe_repo": f"org__repo{r}"}
            for r in range(10) for t in range(2)
        ] + [
            {"instance_id": f"qa-{i}", "family": "hotpotqa", "swe_repo": "non_swe:hotpotqa"}
            for i in range(6)
        ]
        splits = evaluate.make_swe_repo_fullcorpus_splits(fake_rows, n_splits=5)
        self.assertEqual(sum(len(te) for _, te in splits), 20)
        for tr, te in splits:
            self.assertTrue(all(fake_rows[i]["family"] == "swe" for i in te))
            self.assertTrue({fake_rows[i]["swe_repo"] for i in tr if fake_rows[i]["family"] == "swe"}.isdisjoint(
                {fake_rows[i]["swe_repo"] for i in te}
            ))


if __name__ == "__main__":
    unittest.main()
