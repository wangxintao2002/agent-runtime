"""Real Linux cgroup v2 end-to-end integration tests for AgentOSRuntime & HTTP Daemon.

Must run inside a delegated systemd scope:
  systemd-run --user --scope --quiet --collect -- python3 -m unittest runtime/tests/test_runtime_e2e.py -v
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.daemon import start_daemon_server
from runtime.models import ToolRequest
from runtime.scheduler import AgentOSRuntime


class TestRuntimeE2ECgroup(unittest.TestCase):
    CPUS = [34, 35, 36, 37]  # 4 clean physical cores on NUMA 1

    def test_real_cgroup_isolation_fallback_and_online_self_calibration(self) -> None:
        with tempfile.TemporaryDirectory(prefix="agentos_rt_test_") as td:
            ws = Path(td)
            # Create an unseen custom black-box script that runs ~0.45s of CPU work
            mystery = ws / "mystery_heavy.sh"
            mystery.write_text(
                "#!/usr/bin/env bash\n"
                "python3 -c 'import math; sum(math.isqrt(i*i+3) for i in range(2500000))'\n",
                encoding="utf-8",
            )
            mystery.chmod(0o755)

            rt = AgentOSRuntime(
                cpus=self.CPUS,
                numa_node=1,
                n_heavy_slots=2,
                memory_max_gib=8,
                reactive_trigger_s=0.15,
                prefix="agentos_test",
            )
            cg_root = rt.domain.root
            try:
                # 1. Light fast-lane call executes rapidly with zero demotion
                r_light = rt.run_tool(
                    ToolRequest(call_id="l1", agent_id="a1", task_group="code", tool_name="Bash", command="echo hello && ls", cwd=ws)
                )
                self.assertTrue(r_light.ok)
                self.assertFalse(r_light.prediction.is_heavy)
                self.assertEqual(r_light.lane, "fast")
                self.assertFalse(r_light.demoted)

                # 1b. Pure I/O/sleep wait exceeding 150ms wall time with ~0s CPU MUST NOT trigger false demotion!
                r_io = rt.run_tool(
                    ToolRequest(call_id="l_io", agent_id="a1", task_group="auto", tool_name="Bash", command="sleep 0.30", cwd=ws)
                )
                self.assertTrue(r_io.ok)
                self.assertEqual(r_io.lane, "fast")
                self.assertFalse(r_io.demoted, "Low-CPU sleep/IO wait must NOT be falsely demoted by wall time!")

                # 2. First call to unknown `./mystery_heavy.sh`: enters fast lane -> caught by 150ms Reactive fallback!
                r_m1 = rt.run_tool(
                    ToolRequest(call_id="m1", agent_id="a2", task_group="code", tool_name="Bash", command="./mystery_heavy.sh", cwd=ws)
                )
                self.assertTrue(r_m1.ok, msg=f"m1 failed: {r_m1.error}")
                self.assertFalse(r_m1.prediction.is_heavy)
                self.assertTrue(r_m1.demoted, "Expected ReactiveFallbackMonitor to catch & demote unknown heavy script!")

                # 3. Second call to the SAME unknown script: predictor immediately catches it on Beat 1 (zero demotion)!
                r_m2 = rt.run_tool(
                    ToolRequest(call_id="m2", agent_id="a3", task_group="code", tool_name="Bash", command="./mystery_heavy.sh", cwd=ws)
                )
                self.assertTrue(r_m2.ok)
                self.assertTrue(r_m2.prediction.is_heavy, "Expected online self-calibration to promote unknown script!")
                self.assertEqual(r_m2.prediction.source, "online_calibrated")
                self.assertFalse(r_m2.demoted)
                self.assertNotEqual(r_m2.lane, "fast")

                # 4. True-parallel tool receives budget-aligned heavy_parallel admission
                r_par = rt.run_tool(
                    ToolRequest(call_id="p1", agent_id="a4", task_group="code", tool_name="Bash", command="go version && echo 'go test'", cwd=ws)
                )
                self.assertTrue(r_par.ok)
                self.assertEqual(r_par.lane, "heavy_parallel")
                self.assertIsNotNone(r_par.aligned_parallelism)

                # 5. Live HTTP daemon + Claude Code PreToolUse hook verification
                srv = start_daemon_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    url = f"http://127.0.0.1:{port}"
                    with urllib.request.urlopen(f"{url}/health", timeout=2.0) as resp:
                        health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                    # Test Claude Code PreToolUse hook CLI subprocess
                    hook_in = json.dumps({
                        "session_id": "cc_test_1",
                        "tool_use_id": "tu_1",
                        "tool_name": "Bash",
                        "cwd": str(ws),
                        "tool_input": {"command": "ninja"},
                    })
                    proc = subprocess.run(
                        [sys.executable, "-m", "runtime.daemon", "hook-pre", "--url", url],
                        input=hook_in,
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).resolve().parents[2]),
                        timeout=5.0,
                        check=True,
                    )
                    hook_out = json.loads(proc.stdout)
                    rewritten = hook_out["hookSpecificOutput"]["updatedInput"]["command"]
                    self.assertIn("ninja -j", rewritten)
                    self.assertIn("OMP_NUM_THREADS=", rewritten)

                    # Test proactive LLM wait reclaim endpoint
                    req_llm = urllib.request.Request(
                        f"{url}/llm/enter",
                        data=json.dumps({"agent_id": "qa1", "task_group": "qa"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req_llm, timeout=2.0) as resp:
                        llm_res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(llm_res["ok"])
                finally:
                    srv.shutdown()
                    srv.server_close()

                # Check sub-ms decision overhead
                snap = rt.status()
                self.assertLess(snap["predictor"]["decision_p95_us"], 1000.0)
            finally:
                summary = rt.close()

            self.assertFalse(summary["cgroup_leftover"], f"Leftover cgroup detected: {cg_root}")
            self.assertFalse(cg_root.exists())
            self.assertEqual(summary["telemetry"]["affinity_escapes"], 0)
            self.assertEqual(summary["telemetry"]["oom_kills"], 0)


if __name__ == "__main__":
    unittest.main()
