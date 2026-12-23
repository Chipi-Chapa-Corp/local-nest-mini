from array import array
import http.server
import json
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

from app import processor, t3_tools
from app.ambient_bed import AmbientAssets, AmbientBed, FRAME_SAMPLES, FADE_OUT_SAMPLES
from app.tasks import TaskCancelled
from app.voice_live import VoiceLive


class _FakeMcpHandler(http.server.BaseHTTPRequestHandler):
    responses = {}
    calls = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "sess-1")
            self.end_headers()
            self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {}}).encode())
            return
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        params = body.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        self.calls.append((name, args))
        handler = self.responses.get(name)
        payload = handler(args) if callable(handler) else handler
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
        }).encode())

    def log_message(self, fmt, *args):
        pass


class AmbientBedTests(unittest.TestCase):
    def test_typing_bed_plays_overlay_and_fades_out_cleanly(self):
        assets = AmbientAssets()
        assets._loaded = True
        assets.keys = [array("h", [5000] * 100)]

        chunks = []
        bed = AmbientBed(chunks.append, lambda: None, assets, pace=False)
        bed.start()
        bed.pulse_activity("wait", "thread-1")
        speech = array("h", [2000] * (FRAME_SAMPLES * 2)).tobytes()
        bed.speak_overlay(speech)
        time.sleep(0.05)
        bed.stop(fade=True)

        total_pcm = b"".join(chunks)
        samples = array("h")
        samples.frombytes(total_pcm)
        self.assertGreater(len(samples), FRAME_SAMPLES * 2 + FADE_OUT_SAMPLES)
        tail = samples[-20:]
        self.assertLess(max(abs(s) for s in tail), 200)

    def test_cancel_stops_immediately_without_fade(self):
        assets = AmbientAssets()
        assets._loaded = True
        assets.keys = [array("h", [8000] * 100)]

        calls = 0

        def check():
            nonlocal calls
            calls += 1
            if calls > 2:
                raise TaskCancelled("interrupted")

        chunks = []
        bed = AmbientBed(chunks.append, check, assets, pace=False)
        bed.start()
        bed._thread.join(timeout=2.0)
        self.assertFalse(bed._thread.is_alive())
        self.assertLessEqual(len(chunks), 2)

    def test_bundled_keystroke_assets_decode(self):
        assets = AmbientAssets()
        self.assertTrue(assets.ready())
        self.assertEqual(len(assets.keys), 12)
        self.assertGreater(len(assets.space), 0)


class T3ToolsTests(unittest.TestCase):
    def _serve(self, responses):
        calls = []
        handler = type("Handler", (_FakeMcpHandler,), {"responses": responses, "calls": calls})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        t3_tools._CLIENT._reset_session()
        return calls, f"http://127.0.0.1:{server.server_port}/mcp"

    def test_list_projects_returns_compact_records(self):
        calls, url = self._serve({
            "t3_project_list": {
                "projects": [
                    {"id": "p1", "title": "Housik", "workspaceRoot": "/repo/housik", "faviconPath": "/big.png"},
                ]
            }
        })
        with patch.dict(os.environ, {"T3_MCP_URL": url, "T3_MCP_TOKEN": "tok"}):
            result = json.loads(t3_tools.execute("t3_list_projects", "{}"))
        self.assertEqual(result, {"projects": [{"id": "p1", "title": "Housik", "workspaceRoot": "/repo/housik"}]})
        self.assertEqual(calls, [("t3_project_list", {})])

    def test_read_thread_returns_compact_messages(self):
        calls, url = self._serve({
            "t3_thread_read": {
                "thread": {"title": "Fix cards", "status": "completed", "branch": "main", "itemCount": 99},
                "items": [
                    {"role": "assistant", "text": "Done!", "visibility": "local", "itemId": "huge-id"},
                    {"role": "user", "text": "Fix it", "createdBy": "user"},
                ],
            }
        })
        with patch.dict(os.environ, {"T3_MCP_URL": url, "T3_MCP_TOKEN": "tok"}):
            result = json.loads(t3_tools.execute("t3_read_thread", '{"thread_id": "th-1"}'))
        self.assertEqual(
            result,
            {
                "title": "Fix cards",
                "status": "completed",
                "messages": [{"role": "assistant", "text": "Done!"}, {"role": "user", "text": "Fix it"}],
            },
        )
        self.assertEqual(calls[0][0], "t3_thread_read")

    def test_launch_wait_reads_reply_and_archives_scratch(self):
        wait_calls = 0

        def handle_wait(args):
            nonlocal wait_calls
            wait_calls += 1
            if wait_calls == 1:
                return {"status": "running", "timedOut": True}
            return {"status": "completed"}

        calls, url = self._serve({
            "t3_thread_launch": {"threadId": "th-1", "runId": "run-1"},
            "t3_thread_wait": handle_wait,
            "t3_thread_read": {"items": [{"role": "assistant", "text": "No urgent emails."}]},
            "t3_thread_organize": {"ok": True},
        })
        activities = []
        with patch.dict(os.environ, {"T3_MCP_URL": url, "T3_MCP_TOKEN": "tok"}):
            result = json.loads(t3_tools.execute(
                "t3_launch_thread",
                json.dumps({"title": "Check email", "message": "Check Brevlada", "scratch": True, "wait": True}),
                on_activity=lambda k, t: activities.append((k, t)),
            ))
        self.assertEqual(result["reply"], "No urgent emails.")
        self.assertEqual(result["threadId"], "th-1")
        self.assertEqual(len(activities), 2)
        self.assertEqual(
            [name for name, _ in calls],
            ["t3_thread_launch", "t3_thread_wait", "t3_thread_wait", "t3_thread_read", "t3_thread_organize"],
        )

    def test_voice_live_routes_t3_tool_directly(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(t3_tools.TOOL_DEFINITIONS)
        voice.send = Mock()
        voice.check = Mock()
        tool = {
            "type": "function_call",
            "name": "t3_list_threads",
            "call_id": "call_1",
            "arguments": '{"limit": 3}',
        }
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
            [
                {"type": "response.audio.delta", "delta": "AAE="},
                {"type": "response.audio_transcript.delta", "delta": "Один агент работает."},
                {"type": "response.done", "response": {"status": "completed", "output": []}},
            ],
        ])
        order = []
        with (
            patch("app.voice_live.TOOL_ANNOUNCE_DELAY", 0.0),
            patch("app.voice_live.t3_tools.execute",
                  side_effect=lambda name, args, **kw: order.append((name, args)) or '{"threads":[]}'),
        ):
            reply = voice.respond(
                "ru",
                on_audio=Mock(),
                on_tool=lambda name: order.append(("announce", name)),
            )
        self.assertEqual(order, [("announce", "t3_list_threads"), ("t3_list_threads", '{"limit": 3}')])
        self.assertEqual(reply, "Один агент работает.")
        requests = [call.kwargs["response"] for call in voice.send.call_args_list if call.args[0] == "response.create"]
        self.assertIn(processor.T3_INSTRUCTIONS, requests[0]["instructions"])

    def test_launch_with_high_reasoning_selects_favorite_available_model(self):
        t3_tools._CAPABILITIES_CACHE = None
        calls, url = self._serve({
            "orchestrator_capabilities": {
                "providers": [
                    {
                        "providerInstanceId": "claudeAgent",
                        "models": [
                            {"id": "claude-sonnet-5-6", "favorite": False,
                             "options": [{"id": "effort", "values": ["low", "medium", "high"]}]},
                        ],
                    },
                    {
                        "providerInstanceId": "codex",
                        "models": [
                            {"id": "gpt-6.3-astra", "favorite": True,
                             "options": [{"id": "reasoningEffort", "values": ["low", "medium", "high"]}]},
                        ],
                    },
                ],
            },
            "t3_thread_launch": {"threadId": "th-high", "runId": "r-high"},
        })
        with patch.dict(os.environ, {"T3_MCP_URL": url, "T3_MCP_TOKEN": "tok",
                                     "T3_DEFAULT_PROVIDER": "", "T3_DEFAULT_MODEL": ""}):
            out = json.loads(t3_tools.execute(
                "t3_launch_thread",
                json.dumps({"title": "Deep task", "message": "Analyze", "scratch": True, "reasoning_effort": "high"}),
            ))
        self.assertEqual(out["threadId"], "th-high")
        launch_args = dict(calls)["t3_thread_launch"]
        self.assertEqual(launch_args["modelSelection"], {
            "instanceId": "codex",
            "model": "gpt-6.3-astra",
            "options": {"reasoningEffort": "high"},
        })


if __name__ == "__main__":
    unittest.main()
