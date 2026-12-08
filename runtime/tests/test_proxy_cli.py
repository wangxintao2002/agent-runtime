"""Integration test for unified LiveAgentOSServer: upstream LLM pass-through proxy + Claude PreToolUse hook."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import sys
import threading
import time
import unittest
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.agentos_cli import LiveAgentOSServer, generate_claude_settings, probe_clean_physical_cpus
from runtime.scheduler import AgentOSRuntime


class TestLiveProxyAndHooks(unittest.TestCase):
    def test_upstream_llm_proxy_reclaim_and_live_hooks(self) -> None:
        # 1. Start a mock upstream Anthropic/DeepSeek server that streams after 120ms think time
        class UpstreamHandler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                time.sleep(0.12)
                body = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        up = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        up.daemon_threads = True
        threading.Thread(target=up.serve_forever, daemon=True).start()
        up_url = f"http://127.0.0.1:{up.server_port}/anthropic"

        cpus = probe_clean_physical_cpus(4, numa_node=1, sample_s=0.1)
        rt = AgentOSRuntime(cpus=cpus, numa_node=1, memory_max_gib=8.0, prefix="agentos_test_live")
        srv = LiveAgentOSServer(rt, host="127.0.0.1", port=0, upstream_url=up_url)
        srv.start_background()
        try:
            # Verify health & generated Claude settings
            with urllib.request.urlopen(f"{srv.url}/health", timeout=2.0) as r:
                health = json.loads(r.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            cfg = generate_claude_settings(srv.url, task_group="qa")
            self.assertIn("PreToolUse", cfg["hooks"])

            # Verify PreToolUse hook rewrites `ninja` with atomic cgroup migration + `-j4` (solo 4c!)
            pre_req = urllib.request.Request(
                f"{srv.url}/hooks?task_group=code",
                data=json.dumps({
                    "hook_event_name": "PreToolUse",
                    "session_id": "s1",
                    "tool_use_id": "tu_1",
                    "tool_name": "Bash",
                    "tool_input": {"command": "ninja"},
                    "cwd": "/tmp",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(pre_req, timeout=2.0) as r:
                decision = json.loads(r.read().decode("utf-8"))
            updated = decision["hookSpecificOutput"]["updatedInput"]["command"]
            self.assertTrue(updated.startswith("setsid -w bash "))
            script_text = Path(shlex.split(updated)[-1]).read_text(encoding="utf-8")
            self.assertIn("ninja -j4", script_text)
            self.assertIn("cgroup.procs", script_text)

            # Release via PostToolUse
            post_req = urllib.request.Request(
                f"{srv.url}/hooks?task_group=code",
                data=json.dumps({
                    "hook_event_name": "PostToolUse",
                    "session_id": "s1",
                    "tool_use_id": "tu_1",
                    "tool_name": "Bash",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(post_req, timeout=2.0) as r:
                self.assertEqual(r.status, 200)

            # Verify upstream LLM proxy pass-through triggers proactive `LLM_INFLIGHT` reclaim!
            proxy_req = urllib.request.Request(
                f"{srv.url}/anthropic/v1/messages",
                data=json.dumps({"model": "deepseek-flash", "messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-AgentOS-Agent-Id": "qa_live_1", "X-AgentOS-Task-Group": "qa"},
            )
            with urllib.request.urlopen(proxy_req, timeout=5.0) as r:
                streamed = r.read().decode("utf-8")
            self.assertIn("message_stop", streamed)

            with urllib.request.urlopen(f"{srv.url}/metrics", timeout=2.0) as r:
                metrics = json.loads(r.read().decode("utf-8"))
            self.assertEqual(metrics["live_gateway"]["proxy_requests"], 1)
            self.assertGreaterEqual(metrics["macro"]["proactive_reclaim_count"], 1)
        finally:
            srv.close()
            summary = rt.close()
            up.shutdown()
            up.server_close()
            self.assertFalse(summary["cgroup_leftover"])


if __name__ == "__main__":
    unittest.main()
