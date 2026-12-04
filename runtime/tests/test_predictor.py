"""Unit tests for PreExecPredictor: cold-start prior, session causality, online self-calibration, and <1ms latency."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.models import ToolRequest
from runtime.predictor import PreExecPredictor


def _req(cmd: str, tool: str = "Bash", agent: str = "a1", group: str = "code") -> ToolRequest:
    return ToolRequest(call_id="c1", agent_id=agent, task_group=group, tool_name=tool, command=cmd, cwd=Path("/tmp"))


class TestPreExecPredictor(unittest.TestCase):
    def test_cold_start_cross_ecosystem_classification(self) -> None:
        p = PreExecPredictor()
        # Light built-in & shell tools -> fast lane
        for cmd, tn in [("git status", "Bash"), ("rg foo src/", "Bash"), ("ls -la", "Bash"), ("x", "Read"), ("pat", "Grep")]:
            d = p.predict(_req(cmd, tool=tn))
            self.assertFalse(d.is_heavy, msg=f"Expected light for {tn}:{cmd}")
            self.assertEqual(d.scaling_class, "light")

        # QA latency-sensitive calls stay light/qa
        d_qa = p.predict(_req("python search_client.py --q foo", group="qa"))
        self.assertFalse(d_qa.is_heavy)

        # True-parallel cross-ecosystem build/test/compression commands
        for cmd in ["ninja", "make -j", "cargo build --workspace", "go test ./...", "node --test tests/*.mjs", "zstd -T0 -9 a.dat"]:
            d = p.predict(_req(cmd))
            self.assertTrue(d.is_heavy, msg=f"Expected heavy for {cmd}")
            self.assertEqual(d.scaling_class, "true_parallel", msg=f"Expected true_parallel for {cmd}")

        # Real Python test/check commands -> heavy low_parallel by default
        d_py = p.predict(_req("pytest tests/test_core.py"))
        self.assertTrue(d_py.is_heavy)
        self.assertEqual(d_py.scaling_class, "low_parallel")

        # Trivial python version check -> light
        d_pyv = p.predict(_req("python3 --version"))
        self.assertFalse(d_pyv.is_heavy)

    def test_unknown_blackbox_script_self_calibration(self) -> None:
        p = PreExecPredictor()
        req = _req("./mystery_job.sh --mode=fast")

        # Beat 1 (unseen custom script): optimistically fast-lane prior
        d1 = p.predict(req)
        self.assertFalse(d1.is_heavy)
        self.assertEqual(d1.source, "prior")

        # Reactive 250ms monitor catches & demotes it with high multi-core CPU/PIDs telemetry
        p.observe_completion(req, d1, wall_s=1.8, cpu_s=6.4, peak_pids=12, peak_mem_mib=420.0, demoted=True)

        # Beat 2: predictor immediately recognizes the script on beat 1 AND upgrades scaling_class to true_parallel!
        d2 = p.predict(req)
        self.assertTrue(d2.is_heavy)
        self.assertEqual(d2.source, "online_calibrated")
        self.assertEqual(d2.scaling_class, "true_parallel")

    def test_session_causal_history_reduces_python_false_positives(self) -> None:
        p = PreExecPredictor()
        # Agent runs 3 quick lightweight python helper calls
        for i in range(3):
            r = _req(f"python3 helper_{i}.py", agent="light_agent")
            d = p.predict(r)
            p.observe_completion(r, d, wall_s=0.04, cpu_s=0.04, peak_pids=1, peak_mem_mib=25.0, demoted=False)

        # Next unseen python script in same lightweight session gets shrunk below threshold via causal history
        d_next = p.predict(_req("python3 helper_new.py", agent="light_agent"))
        self.assertFalse(d_next.is_heavy)
        self.assertEqual(d_next.source, "session_causal")

    def test_compound_shell_pipelines_do_not_pollute_signatures(self) -> None:
        p = PreExecPredictor()
        # Prime `git:diff` and `ls` with light observations (as happens constantly in real LLM sessions)
        for _ in range(6):
            for cmd in ("git diff --stat", "ls -la logs/"):
                r = _req(cmd)
                d = p.predict(r)
                p.observe_completion(r, d, wall_s=0.02, cpu_s=0.02, peak_pids=1, peak_mem_mib=10.0, demoted=False)

        # Compound commands with trailing `&& git diff --stat` / `&& ls -la` / `| tail -60` / `&& ./run_tests`
        # MUST keep their dominant heavy signature and never get misclassified by trailing light commands!
        d_go = p.predict(_req("go build ./... && go test -count=1 ./... && git diff --stat"))
        self.assertTrue(d_go.is_heavy)
        self.assertEqual(d_go.scaling_class, "true_parallel")
        self.assertNotIn("git", d_go.signature)

        d_zstd = p.predict(_req("zstd -T0 -d -f logs/*.zst && ls -la logs/"))
        self.assertTrue(d_zstd.is_heavy)
        self.assertEqual(d_zstd.scaling_class, "true_parallel")
        self.assertEqual(d_zstd.signature, "zstd")

        d_cpp = p.predict(_req("cmake -G Ninja -B build && ninja -C build && ./build/run_tests"))
        self.assertTrue(d_cpp.is_heavy)
        self.assertEqual(d_cpp.scaling_class, "true_parallel")
        self.assertEqual(d_cpp.signature, "ninja")

        d_rust = p.predict(_req("cargo test --workspace 2>&1 | tail -60"))
        self.assertTrue(d_rust.is_heavy)
        self.assertEqual(d_rust.scaling_class, "true_parallel")
        self.assertEqual(d_rust.signature, "cargo:test")

    def test_zero_label_io_bound_python_client_auto_calibrates_fast(self) -> None:
        p = PreExecPredictor()
        # Completely unlabeled (`group="auto"`) Python HTTP/DB/RPC client that waits 0.95s on network I/O
        # while consuming only 0.04s real user+sys CPU time!
        r1 = _req("python3 api_client.py --query status", agent="anon_1", group="auto")
        d1 = p.predict(r1)
        self.assertTrue(d1.is_heavy)  # Cold-start conservative Python prior
        p.observe_completion(r1, d1, wall_s=0.95, cpu_s=0.04, peak_pids=1, peak_mem_mib=28.0, demoted=False)

        # Call #2: automatically recognized as low-CPU I/O-bound interactive call -> fast clean-core lane!
        r2 = _req("python3 api_client.py --query latency", agent="anon_2", group="auto")
        d2 = p.predict(r2)
        self.assertFalse(d2.is_heavy)
        self.assertEqual(d2.source, "online_calibrated")
        self.assertEqual(d2.scaling_class, "light")

    def test_sub_millisecond_hot_path_latency(self) -> None:
        p = PreExecPredictor()
        cmds = ["git diff", "pytest tests/test_a.py", "ninja", "go test ./...", "./custom_eval.sh"]
        for i in range(500):
            p.predict(_req(cmds[i % len(cmds)], agent=f"a{i % 10}"))
        snap = p.stats_snapshot()
        self.assertLess(snap["decision_p95_us"], 1000.0, f"Predictor P95 too slow: {snap['decision_p95_us']} us")

    def test_low_cpu_cfs_delayed_demotion_does_not_pollute_light_signature(self) -> None:
        p = PreExecPredictor()
        # Even if a lightweight shell command (`jq`) waited 0.40s wall time under CFS load with `demoted=True`,
        # its tiny actual CPU consumption (0.03s) must NOT promote `jq` to heavy/low_parallel!
        r1 = _req("jq '.status' logs/a.jsonl", agent="a1", group="auto")
        d1 = p.predict(r1)
        self.assertFalse(d1.is_heavy)
        p.observe_completion(r1, d1, wall_s=0.40, cpu_s=0.03, peak_pids=1, peak_mem_mib=12.0, demoted=True)
        d2 = p.predict(_req("jq '.status' logs/b.jsonl", agent="a2", group="auto"))
        self.assertFalse(d2.is_heavy)
        self.assertEqual(d2.scaling_class, "light")

    def test_cold_vs_incremental_and_workspace_scale_duration_prediction(self) -> None:
        import tempfile

        p = PreExecPredictor()
        with tempfile.TemporaryDirectory() as td_small, tempfile.TemporaryDirectory() as td_large:
            ws_small = Path(td_small)
            ws_large = Path(td_large)
            (ws_small / "src").mkdir()
            for i in range(4):
                (ws_small / "src" / f"m{i}.cpp").write_text("// s", encoding="utf-8")
            (ws_large / "src").mkdir()
            for i in range(20):
                (ws_large / "src" / f"m{i}.cpp").write_text("// l", encoding="utf-8")

            # Cold-start: larger workspace gets higher duration estimate before any observation
            r_small_cold = ToolRequest("c1", "a_s", "auto", "Bash", "ninja -C build", ws_small)
            r_large_cold = ToolRequest("c2", "a_l", "auto", "Bash", "ninja -C build", ws_large)
            ds_cold = p.predict(r_small_cold)
            dl_cold = p.predict(r_large_cold)
            self.assertTrue(ds_cold.dur_key.endswith("@cold"))
            self.assertTrue(dl_cold.dur_key.endswith("@cold"))
            self.assertLess(ds_cold.estimated_exec_s, dl_cold.estimated_exec_s)

            # Observe a long cold build (10s) on the large workspace -> learns normalized cold duration
            p.observe_completion(r_large_cold, dl_cold, wall_s=10.0, cpu_s=16.0, peak_pids=6, peak_mem_mib=200.0, demoted=False)

            # Once `build/build.ninja` exists, subsequent rebuild switches to `@inc` with much shorter estimate!
            (ws_large / "build").mkdir()
            (ws_large / "build" / "build.ninja").write_text("# ninja", encoding="utf-8")
            dl_inc = p.predict(ToolRequest("c3", "a_l", "auto", "Bash", "ninja -C build", ws_large))
            self.assertTrue(dl_inc.dur_key.endswith("@inc"))
            self.assertLess(dl_inc.estimated_exec_s, dl_cold.estimated_exec_s)


if __name__ == "__main__":
    unittest.main()
