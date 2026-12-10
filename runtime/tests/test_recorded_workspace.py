"""Regression for absolute paths in tool arguments loaded from a relative corpus directory."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from runtime.claude_gateway import build_recorded_token_counts, build_recorded_turns


class RecordedWorkspaceTest(unittest.TestCase):
    def test_relative_corpus_rewrites_whole_recorded_path(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "recorded"
            destination = Path(temp) / "replayed"
            req = source / "requests/0001"
            req.mkdir(parents=True)
            (req / "meta.json").write_text(json.dumps({
                "path": "/anthropic/v1/messages", "start_s": 10, "status": 200, "error": None,
            }))
            (req / "request.json").write_text('{"stream": true}')
            tool_input = json.dumps({"file_path": str(source / "workspace/main.cpp")})
            event = {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "input_json_delta", "partial_json": tool_input}}
            raw = ("event: content_block_delta\ndata: " + json.dumps(event) + "\n\n").encode()
            raw += b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            (req / "response.bin").write_bytes(raw)
            (req / "chunks.jsonl").write_text(json.dumps({
                "offset": 0, "length": len(raw), "monotonic_s": 12,
            }) + "\n")

            turns = build_recorded_turns(Path(os.path.relpath(source)), destination)
            delay, frame = turns[0][0]
            data = json.loads(frame.splitlines()[1].removeprefix(b"data: "))
            self.assertEqual(json.loads(data["delta"]["partial_json"])["file_path"],
                             str(destination / "main.cpp"))
            self.assertEqual(delay, 2)

    def test_metadata_recorded_workspace_rewrites_opaque_cwd(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "recorded"
            destination = Path(temp) / "replayed"
            opaque_ws = "/tmp/ws_deadbeef1234/workspace"
            req = source / "requests/0001"
            req.mkdir(parents=True)
            (source / "metadata.json").write_text(json.dumps({
                "recorded_workspace": opaque_ws,
            }))
            (req / "meta.json").write_text(json.dumps({
                "path": "/anthropic/v1/messages", "start_s": 5, "status": 200, "error": None,
            }))
            (req / "request.json").write_text('{"stream": true}')
            tool_input = json.dumps({"file_path": f"{opaque_ws}/src/lib.rs"})
            event = {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "input_json_delta", "partial_json": tool_input}}
            raw = ("event: content_block_delta\ndata: " + json.dumps(event) + "\n\n").encode()
            raw += b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            (req / "response.bin").write_bytes(raw)
            (req / "chunks.jsonl").write_text(json.dumps({
                "offset": 0, "length": len(raw), "monotonic_s": 6.5,
            }) + "\n")

            turns = build_recorded_turns(source, destination)
            delay, frame = turns[0][0]
            data = json.loads(frame.splitlines()[1].removeprefix(b"data: "))
            self.assertEqual(json.loads(data["delta"]["partial_json"])["file_path"],
                             str(destination.resolve() / "src/lib.rs"))
            self.assertAlmostEqual(delay, 1.5)

    def test_build_recorded_token_counts_replays_exact_payload_and_delay(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "recorded"
            req = source / "requests/0003"
            req.mkdir(parents=True)
            (req / "meta.json").write_text(json.dumps({
                "path": "/anthropic/v1/messages/count_tokens?beta=true",
                "start_s": 10.0,
                "end_s": 10.4,
                "status": 200,
                "error": None,
            }))
            (req / "response.bin").write_bytes(b'{"input_tokens": 24193}')

            counts = build_recorded_token_counts(source, delay_scale=0.5)
            self.assertEqual(len(counts), 1)
            delay_s, raw = counts[0]
            self.assertAlmostEqual(delay_s, 0.2)
            self.assertEqual(json.loads(raw), {"input_tokens": 24193})
