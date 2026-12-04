from pathlib import Path
import unittest
from unittest.mock import patch

from runtime import bench_sustained
from runtime.sustained import summarize_sustained


def family_rows(suffix):
    return [{"task_id": f"{family}_{suffix}", "family": family} for family in bench_sustained.FAMILIES]


class EngineeringScopeTest(unittest.TestCase):
    def test_engineering_catalog_rejects_other_workloads_and_duplicate_ids(self):
        old = family_rows("old")
        for new in (old, family_rows("new") + [{"task_id": "question", "family": "qa"}]):
            with self.subTest(new=new), patch.object(bench_sustained, "load_recorded_multilang_tasks", side_effect=[list(old), new]):
                with self.assertRaises(ValueError):
                    bench_sustained.engineering_tasks(Path("new"))

    def test_same_completion_window_with_fewer_jobs(self):
        for count in (360, 432):
            rows = [dict(start_s=i-96, end_s=i, returncode=0, replayed_turns=3,
                         expected_turns=3, extra_requests=0, tool_counts_match=True,
                         recorded_output_match=True, task_group="cpp") for i in range(count)]
            s = summarize_sustained(rows, 96, end_rank=240)
            self.assertEqual(s["clean_completions"], 144)
            self.assertEqual(s["mean_inflight"], 96)
