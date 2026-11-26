"""Unit tests for Experiment 6 cross-ecosystem workload builders & command alignment."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze as exp6_analyze  # noqa: E402
import eco_workloads as ew  # noqa: E402


class TestExp6(unittest.TestCase):
    def test_workload_staging_and_alignment_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            nw = ew.stage_node_test_suite(p / "node", n_files=2, rounds=100)
            c_def, _ = nw.build_cmd(None)
            c_aln, e_aln = nw.build_cmd(4)
            self.assertNotIn("--test-concurrency=4", c_def)
            self.assertIn("--test-concurrency=4", c_aln)
            self.assertEqual(e_aln["UV_THREADPOOL_SIZE"], "4")

            gw = ew.stage_go_test_module(p / "go", n_pkgs=2, iters=100)
            gc_def, ge_def = gw.build_cmd(None)
            gc_aln, ge_aln = gw.build_cmd(2)
            self.assertNotIn("GOMAXPROCS", ge_def)
            self.assertEqual(ge_aln["GOMAXPROCS"], "2")
            self.assertIn("-p=2", gc_aln)

            cw = ew.stage_cpp_ninja_build(p / "cpp", n_units=2)
            self.assertTrue((p / "cpp" / "build.ninja").exists())
            cc_aln, _ = cw.build_cmd(4)
            self.assertIn("-j4", cc_aln)

            rw = ew.stage_rust_cargo_build(p / "rust", n_crates=2)
            self.assertTrue((p / "rust" / "Cargo.toml").exists())
            rc_aln, re_aln = rw.build_cmd(2)
            self.assertEqual(re_aln["CARGO_BUILD_JOBS"], "2")
            self.assertIn("2", rc_aln)

            zw = ew.stage_zstd_compress(p / "zstd", size_mib=1)
            zc_def, _ = zw.build_cmd(None)
            zc_aln, _ = zw.build_cmd(4)
            self.assertIn("-T0", zc_def)
            self.assertIn("-T4", zc_aln)

    def test_analyze_6a_math(self) -> None:
        fake = {
            "records": [
                {"wid": "go_test", "ecosystem": "Go", "label": "Go", "scaling_class": "true_parallel", "config": "1c", "wall_s": 8.0, "cpu_s": 8.0, "peak_mem_mib": 100.0, "peak_pids": 10, "cpu_psi_some_frac": 0.01, "ok": True},
                {"wid": "go_test", "ecosystem": "Go", "label": "Go", "scaling_class": "true_parallel", "config": "4c", "wall_s": 2.5, "cpu_s": 8.5, "peak_mem_mib": 150.0, "peak_pids": 20, "cpu_psi_some_frac": 0.02, "ok": True},
                {"wid": "go_test", "ecosystem": "Go", "label": "Go", "scaling_class": "true_parallel", "config": "16c", "wall_s": 1.0, "cpu_s": 9.0, "peak_mem_mib": 200.0, "peak_pids": 40, "cpu_psi_some_frac": 0.05, "ok": True},
                {"wid": "go_test", "ecosystem": "Go", "label": "Go", "scaling_class": "true_parallel", "config": "16c_p1", "wall_s": 8.0, "cpu_s": 8.0, "peak_mem_mib": 100.0, "peak_pids": 10, "cpu_psi_some_frac": 0.0, "ok": True},
            ]
        }
        res = exp6_analyze.analyze_6a(fake)
        self.assertAlmostEqual(res["go_test"]["speedup_1_to_16"], 8.0)
        self.assertAlmostEqual(res["go_test"]["cpu_inflation_1_to_16"], 1.125)


if __name__ == "__main__":
    unittest.main()
