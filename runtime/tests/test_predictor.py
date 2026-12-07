"""Unit tests for PreExecPredictor: cold-start prior, session causality, online self-calibration, and <1ms latency."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import tempfile
import threading
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.agentos_cli import LiveAgentOSServer
from runtime.bench_phase_shift_ablation import PolicyGateway
from runtime.claude_gateway import SessionSpec
from runtime.eval_predictor_online import evaluate
from runtime.scheduler import AgentOSRuntime
from runtime.models import ToolRequest, command_metrics_script, parse_cmd_metrics_file
from runtime.predictor import PreExecPredictor, _OnlineLogRidge, extract_command_signature, _estimate_input_bytes_log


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

    def test_diagonal_kalman_gain_and_drift(self) -> None:
        model = _OnlineLogRidge()
        feats = {"phase": 1., "shared": .5}
        prior = 2.
        initial, variance = model.predict(prior, feats)
        self.assertEqual(initial, prior)
        self.assertEqual(variance, 1.25)
        model.update(prior, feats, 8., weight=.5)
        estimate, new_variance = model.predict(prior, feats)
        self.assertAlmostEqual(estimate, 2 * math.exp(1.25 / 2.25 * math.log(4)))
        self.assertAlmostEqual(model.w["shared"], .5 / 2.25 * math.log(4))
        self.assertLess(new_variance, variance)
        for target in (8., .5):
            for _ in range(70):
                before, _ = model.predict(prior, feats)
                model.update(prior, feats, target)
                after, _ = model.predict(prior, feats)
                self.assertLessEqual(abs(after - target), abs(before - target) + 1e-12)
                self.assertGreaterEqual((target - after) * (target - before), -1e-12)
            self.assertAlmostEqual(after, target, places=5)
        self.assertEqual(max(model.g.values()), 6.)

    def test_repeated_misses_relax_precision_after_tenfold_shift(self) -> None:
        feats = {"phase": 1.}
        for target in (10., 0.1):
            with self.subTest(target=target):
                model = _OnlineLogRidge()
                for _ in range(10):
                    model.update(1., feats, 1.)
                precision = model.g["phase"]
                model.update(1., feats, target)
                first, _ = model.predict(1., feats)
                self.assertEqual(model.g["phase"], precision)
                self.assertLess(abs(math.log(first)), math.log(2.))
                model.update(1., feats, target)
                self.assertLess(model.g["phase"], precision)
                for _ in range(6):
                    model.update(1., feats, target)
                estimate, _ = model.predict(1., feats)
                self.assertLess(abs(math.log(estimate / target)), math.log(1.25))

    def test_low_weight_outlier_does_not_confirm_drift(self) -> None:
        model = _OnlineLogRidge()
        feats = {"phase": 1.}
        for _ in range(10):
            model.update(1., feats, 1.)
        model.update(1., feats, 10., weight=0.1)
        self.assertEqual(model.last_err["phase"], 0.)
        self.assertAlmostEqual(model.g["phase"], model.g_max * model.forgetting + 0.1 / model.obs_var)
        model.update(1., feats, 10.)
        self.assertEqual(model.g["phase"], model.g_max)

    def test_one_incremental_observation_does_not_train_cold_build(self) -> None:
        for cmd in ("ninja", "cargo test --workspace"):
            with self.subTest(cmd=cmd), tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                p = PreExecPredictor()
                req = replace(_req(cmd), cwd=ws)
                cold = p.predict(req)
                self.assertEqual(cold.tier, "heavy_parallel")
                (ws / "build").mkdir()
                marker = ws / "build/CMakeCache.txt"
                marker.touch()
                inc = p.predict(req)
                self.assertEqual(inc.tier, "aligned_burst")
                p.observe_completion(req, inc, .11, .12, 3, 48., False)
                self.assertEqual(p.predict(req).tier, "light")
                marker.unlink()
                fresh = p.predict(replace(req, agent_id="new"))
                self.assertTrue(fresh.dur_key.endswith("@cold"))
                self.assertEqual(fresh.tier, "heavy_parallel")
                self.assertEqual(p.predict(req).dur_key, inc.dur_key)

    def test_stream_and_io_client_graduate_after_one_observation(self) -> None:
        for cmd, wall in (("zstd -T0 a.dat", .12), ("python api_client.py", .95)):
            with self.subTest(cmd=cmd):
                req = _req(cmd)
                predictor = PreExecPredictor()
                before = predictor.predict(req)
                self.assertTrue(before.is_heavy)
                predictor.observe_completion(req, before, wall, .04, 1, 28., False)
                self.assertEqual(predictor.predict(req).tier, "light")

    def test_input_scale_generalizes_and_is_captured_before_execution(self) -> None:
        p = PreExecPredictor()
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            for name, size in (("tiny", 4096), ("big", 2**24), ("unseen", 2**23)):
                with (ws / name).open("wb") as f:
                    f.truncate(size)
            self.assertAlmostEqual(_estimate_input_bytes_log("jq . big", ws), math.log1p(2**12) / 8)
            self.assertAlmostEqual(_estimate_input_bytes_log("jq . b*", ws), math.log1p(2**12) / 8)
            small, big, unseen = [replace(_req("jq . " + name), cwd=ws) for name in ("tiny", "big", "unseen")]
            p.observe_completion(small, p.predict(small), .03, .03, 1, 10., False)
            admission = p.predict(big)
            (ws / "big").unlink()
            p.observe_completion(big, admission, 2.5, 2., 1, 50., False)
            self.assertGreater(p.predict(unseen).pred_cpu_s, p.predict(small).pred_cpu_s)

    def test_contention_guard_and_two_core_work(self) -> None:
        for cmd in ("ninja -C build", "node --test tests/*.js"):
            req = _req(cmd)
            p = PreExecPredictor(inspect_files=False)
            initial = p.predict(req)
            p.observe_completion(req, initial, wall_s=24., cpu_s=4., peak_pids=5,
                                 peak_mem_mib=200., demoted=False, allocated_p=2, host_contended=True)
            cold = p.predict(replace(req, agent_id="fresh"))
            self.assertEqual(cold.scaling_class, "true_parallel")
            self.assertEqual(cold.pred_eff_cores, initial.pred_eff_cores)
            self.assertLess(cold.pred_cpu_s, initial.pred_cpu_s)
            self.assertLessEqual(cold.estimated_exec_s, cold.pred_cpu_s / 2)
            self.assertGreater(cold.pred_parallel_cpu_s, 0)
            self.assertAlmostEqual(cold.pred_serial_s + cold.pred_parallel_cpu_s, cold.pred_cpu_s)
            if cmd.startswith("node"):
                self.assertEqual(cold.signature, "node:--test")
            other = PreExecPredictor(inspect_files=False)
            other.observe_completion(req, other.predict(req), 24., 4., 5, 200., False)
            clean = other.predict(replace(req, agent_id="fresh"))
            self.assertLess(clean.pred_eff_cores, cold.pred_eff_cores)
            self.assertGreater(clean.pred_wall_s, cold.pred_wall_s)

    def test_command_metrics_preserve_streams_exit_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a 'quoted' name"
            cmd = "echo output; echo diagnostic >&2; sleep .04; exec bash -c 'exit 19'"
            result = subprocess.run(["bash", "-c", command_metrics_script(cmd, path)],
                                    capture_output=True, text=True)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (19, "output\n", "diagnostic\n"))
            wall, cpu = parse_cmd_metrics_file(path)
            self.assertGreaterEqual(wall, .035)
            self.assertGreaterEqual(cpu, 0.)
            path.write_text("10.5 11.5\n0m1.000s 0m0.500s\n0m2.000s 0m0.500s\n")
            baseline = Path(str(path) + ".start")
            baseline.write_text("0m0.800s 0m0.200s\n0m1.500s 0m0.250s\n")
            self.assertEqual(parse_cmd_metrics_file(path), (1., 1.25))
            baseline.unlink()
            self.assertEqual(parse_cmd_metrics_file(path), (1., None))
            path.unlink()
            self.assertEqual(parse_cmd_metrics_file(path), (None, None))

    def test_interleaved_eval_observes_only_after_post(self) -> None:
        def write(path, events):
            path.mkdir()
            with (path / "events.jsonl").open("w") as f:
                for ts, kind, cid in events:
                    hook = dict(hook_event_name=kind, tool_name="Bash", tool_use_id=cid,
                                tool_input={"command": "ninja"}, session_id="same")
                    print(json.dumps(dict(monotonic_s=ts, event="hook", payload=hook)), file=f)

        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            write(a, [(1, "PreToolUse", "1"), (10, "PostToolUse", "1")])
            write(b, [(2, "PreToolUse", "1"), (3, "PostToolUseFailure", "1"),
                      (4, "PreToolUse", "2"), (5, "PostToolUse", "2"), (6, "PreToolUse", "3")])
            with patch("runtime.predictor._scan_workspace_scale", side_effect=AssertionError):
                rows, counts = evaluate([a, b])
            first, second, last = rows["wall"]
            self.assertEqual(first.ema, last.ema)
            self.assertEqual(first.ridge, last.ridge)
            self.assertAlmostEqual(second.ema, 1.)
            self.assertNotEqual(second.ridge, first.ridge)
            self.assertEqual(counts["failed"], 1)
            self.assertEqual(counts["incomplete"], 1)
            self.assertEqual(counts["missing_cpu"], 3)
            self.assertFalse(rows["cpu"])

    def test_direct_argv_and_bash_hooks_collect_command_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            domain = Mock(root=root, fast_lane=root, lc_lane=root, heavy_shared=root, has_cpu_weight=True, memory_max_gib=1)
            with patch("runtime.scheduler.RuntimeCgroupDomain.create", return_value=domain), \
                 patch("runtime.scheduler.TelemetryCollector.start"), patch("runtime.scheduler.MacroBudgetController.start"):
                rt = AgentOSRuntime([0, 1], numa_node=0)
            try:
                argv = (sys.executable, "-c", "import sys; sys.exit(0 if sys.argv[1] == '$#' else 9)", "$#")
                res = rt.run_tool(replace(_req("python helper.py"), cwd=root, argv=argv))
                self.assertTrue(res.ok, res.error)
                self.assertIsNotNone(res.cpu_s)
                self.assertGreaterEqual(res.exec_s, res.cmd_wall_s)
                self.assertEqual(rt.macro.snapshot()["heavy_core_demand"], 0.)
                spec = SessionSpec("sid", "agent", "auto", [])
                req = {"session_id": "sid", "tool_input": {"command": "sleep .10"}, "cwd": td,
                       "tool_name": "Bash", "tool_use_id": "id", "hook_event_name": "PreToolUse"}
                for mode in ("agentos_full", "os_shared", "rubik_style_reactive", "live"):
                    with self.subTest(mode=mode):
                        if mode == "live":
                            gw = LiveAgentOSServer.__new__(LiveAgentOSServer)
                            gw.hook_requests = 0
                            def hook(payload):
                                return gw._handle_hook(payload, "lc")
                        else:
                            gw = PolicyGateway.__new__(PolicyGateway)
                            gw.managed = mode != "os_shared"
                            gw.policy_id = mode
                            gw._global_fifo_sem = None
                            gw.call_records = []
                            def hook(payload):
                                return gw._handle_hook(spec, payload)
                        gw.rt, gw._active_calls, gw._lock = rt, {}, threading.Lock()
                        gw._pid_dir = root / mode
                        gw._pid_dir.mkdir()
                        response = hook(req)
                        if mode == "os_shared":
                            self.assertEqual(response, {})
                            self.assertFalse(rt.reactive._external)
                            hook({**req, "hook_event_name": "PostToolUse"})
                            self.assertEqual(list(gw._pid_dir.iterdir()), [])
                            continue
                        script = response["hookSpecificOutput"]["updatedInput"]["command"]
                        with rt.reactive._lock:
                            tracked = rt.reactive._external["sid:id"]
                            self.assertEqual(tracked["allow_demote"], mode in ("agentos_full", "rubik_style_reactive"))
                        subprocess.run(["bash", "-c", script], check=True, timeout=3)
                        hook({**req, "hook_event_name": "PostToolUse"})
                        self.assertEqual(list(gw._pid_dir.iterdir()), [])
                        self.assertFalse(rt.reactive._external)
                        if mode != "live":
                            record = gw.call_records[0]
                            self.assertIsNotNone(record.cpu_s)
                            self.assertGreaterEqual(record.cmd_wall_s, .09)
                            self.assertGreaterEqual(record.exec_s, record.cmd_wall_s)
                            self.assertTrue(record.usage_sampled)
                self.assertEqual(rt.macro.snapshot()["qa_active"], 0)
            finally:
                rt.reactive.stop()

    def test_interpreter_subcommands_stay_decoupled_from_fast_oneliners(self) -> None:
        self.assertEqual(extract_command_signature("Bash", "python3 -m unittest test_solver.py")[1], "python3:m:unittest")
        self.assertEqual(extract_command_signature("Bash", "python3 -u -m pytest tests/")[1], "python3:m:pytest")
        self.assertEqual(extract_command_signature("Bash", "python3 -c 'import sqlite3; print(1)'")[1], "python3:-c")
        self.assertEqual(extract_command_signature("Bash", "python3 - <<'PY'\nprint(1)\nPY")[1], "python3:stdin")
        self.assertEqual(extract_command_signature("Bash", "node --test tests/a.test.mjs")[1], "node:--test")
        self.assertEqual(extract_command_signature("Bash", "zstd -T0 -d -f shard_0.zst")[1], "zstd")

        pred = PreExecPredictor(inspect_files=False)
        for i in range(20):
            r = ToolRequest(f"c{i}", f"etl_{i}", "auto", "Bash", "python3 -c 'import sqlite3; print(1)'", Path("/tmp"))
            d = pred.predict(r)
            pred.observe_completion(r, d, wall_s=0.04, cpu_s=0.04, peak_pids=1, peak_mem_mib=18.0, demoted=False)

        # Fast python3:-c should graduate to light without poisoning python3:m:unittest!
        d_inline = pred.predict(ToolRequest("c20", "etl_20", "auto", "Bash", "python3 -c 'import sqlite3; print(1)'", Path("/tmp")))
        self.assertFalse(d_inline.is_heavy)
        d_unit = pred.predict(ToolRequest("u1", "py_0", "auto", "Bash", "python3 -m unittest test_solver.py -v", Path("/tmp")))
        self.assertTrue(d_unit.is_heavy, "Fast python3 -c must never poison python3 -m unittest into unaligned fast lane")
        # Even after 3 light shell calls in the same session, explicit test runners must not drop to light_session prior.
        for i, lc in enumerate(("ls", "cat solver.py", "git status")):
            lr = ToolRequest(f"ls{i}", "py_sess", "auto", "Bash", lc, Path("/tmp"))
            ld = pred.predict(lr)
            pred.observe_completion(lr, ld, wall_s=0.02, cpu_s=0.02, peak_pids=1, peak_mem_mib=10.0, demoted=False)
        d_unit_sess = pred.predict(ToolRequest("u2", "py_sess", "auto", "Bash", "python3 -m unittest test_solver.py -v", Path("/tmp")))
        self.assertTrue(d_unit_sess.is_heavy)

    def test_contended_multiprocess_blackbox_graduates_to_true_parallel(self) -> None:
        pred = PreExecPredictor(inspect_files=False)
        for i in range(2):
            req = ToolRequest(f"b{i}", f"bb_{i}", "auto", "Bash", "./run_worker.sh", Path("/tmp"))
            d = pred.predict(req)
            if i == 0:
                self.assertFalse(d.is_heavy)
            # Observed under heavy host contention: eff_cores compressed to 1.1x, yet spawned 7 PIDs & burned 1.8s CPU
            pred.observe_completion(req, d, wall_s=1.6, cpu_s=1.8, peak_pids=7, peak_mem_mib=180.0,
                                    demoted=(i == 0), host_contended=True)
        d_next = pred.predict(ToolRequest("b2", "bb_2", "auto", "Bash", "./run_worker.sh", Path("/tmp")))
        self.assertTrue(d_next.is_heavy)
        self.assertEqual(d_next.scaling_class, "true_parallel")
        self.assertEqual(d_next.tier, "heavy_parallel")

        # Multi-stage Unix shell pipelines naturally fork 1 PID per stage; they must NOT be misclassified as
        # true_parallel, and non-interpreter flags like `jq -c` must not fragment signatures.
        self.assertEqual(extract_command_signature("Bash", "jq -c '.event' logs.jsonl | sort | head -20")[1], "jq")
        pipe_cmd = "zstdcat logs/a.jsonl.zst | jq -c 'select(.err)' | awk '{print $1}' | sort | head -20"
        p_pipe = PreExecPredictor(inspect_files=False)
        for i in range(3):
            pr = ToolRequest(f"p{i}", f"dev_{i}", "auto", "Bash", pipe_cmd, Path("/tmp"))
            pd = p_pipe.predict(pr)
            p_pipe.observe_completion(pr, pd, wall_s=1.4, cpu_s=1.3, peak_pids=6, peak_mem_mib=80.0, demoted=False)
        pd_next = p_pipe.predict(ToolRequest("p3", "dev_3", "auto", "Bash", pipe_cmd, Path("/tmp")))
        self.assertNotEqual(pd_next.scaling_class, "true_parallel")


if __name__ == "__main__":
    unittest.main()
