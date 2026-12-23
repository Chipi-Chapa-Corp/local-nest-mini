from array import array
import http.server
import json
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

from app import processor, vacuum_tools
from app.ambient_bed import AmbientAssets, AmbientBed, FRAME_SAMPLES
from app.live_turn import LiveTurns
from app.tasks import TaskStore
from app.voice_live import TOOL_LABELS, VoiceLive


class _FakeVacuumMcpHandler(http.server.BaseHTTPRequestHandler):
    responses = {}
    calls = []
    auth_headers = []

    def do_POST(self):
        self.auth_headers.append(self.headers.get("Authorization"))
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "vac-sess-1")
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


class VacuumToolsTests(unittest.TestCase):
    def _serve(self, responses):
        calls = []
        auth_headers = []
        handler = type(
            "Handler",
            (_FakeVacuumMcpHandler,),
            {"responses": responses, "calls": calls, "auth_headers": auth_headers},
        )
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        vacuum_tools._CLIENT._reset_session()
        return calls, auth_headers, f"http://127.0.0.1:{server.server_port}/mcp"

    def test_state_merges_compact_status_and_rooms_and_clean_normalizes_ids(self):
        calls, auth_headers, url = self._serve({
            "vacuum_status": {
                "connected": True, "status": "charging", "battery": 95,
                "cleaning": False, "paused": False, "docking": False,
                "suction": "normal", "water": "low", "mopInstalled": False,
                "recentEvents": ["huge noisy event"], "consumables": {"brush": 90},
            },
            "vacuum_rooms": {
                "name": "Silly",
                "rooms": [{
                    "id": 1, "name": "Kitchen", "areaM2": 12.5,
                    "color": "#fff", "center": {"x": 10, "y": 20},
                    "bounds": {"minX": 0, "maxX": 20, "minY": 0, "maxY": 40},
                }],
                "map": {"bounds": {"minX": 0}, "dock": {"x": 1, "y": 2}},
            },
            "vacuum_clean_rooms": {"started": True, "status": {"battery": 95, "cleaning": True, "recentEvents": ["x"]}},
            "vacuum_control": {"ok": True, "action": "dock"},
        })
        with patch.dict(os.environ, {"VACUUM_MCP_URL": url}):
            state = json.loads(vacuum_tools.execute("vacuum_state", "{}"))
            state_map = json.loads(vacuum_tools.execute("vacuum_state", '{"include_map": true}'))
            cleaned = json.loads(vacuum_tools.execute(
                "vacuum_clean",
                json.dumps({"rooms": ["1", "Kitchen"], "passes": 2, "suction": "max"}),
            ))
            docked = json.loads(vacuum_tools.execute("vacuum_control", '{"action": "dock"}'))

        self.assertEqual(state["battery"], 95)
        self.assertEqual(state["rooms"], [{"id": 1, "name": "Kitchen", "areaM2": 12.5}])
        self.assertNotIn("recentEvents", state)
        self.assertNotIn("map", state)
        self.assertIn("center", state_map["rooms"][0])
        self.assertIn("map", state_map)
        self.assertTrue(cleaned["started"])
        self.assertNotIn("recentEvents", cleaned["status"])
        self.assertTrue(docked["ok"])
        self.assertIn(("vacuum_clean_rooms", {"rooms": [1, "Kitchen"], "passes": 2, "suction": "max"}), calls)
        self.assertIn(("vacuum_control", {"action": "dock"}), calls)
        self.assertTrue(all(h is None for h in auth_headers))

    def test_processor_exposes_vacuum_tools_only_when_configured(self):
        with patch.dict(os.environ, {"VACUUM_MCP_URL": "http://192.168.0.102/vacuum/mcp", "T3_MCP_URL": "", "KEENABLE_API_KEY": ""}):
            tools = processor.available_tools()
            names = {t["function"]["name"] for t in tools}
            self.assertEqual(names, vacuum_tools.TOOL_NAMES)
            self.assertIn(processor.VACUUM_INSTRUCTIONS, processor.tool_instructions(tools))
        with patch.dict(os.environ, {"VACUUM_MCP_URL": "", "T3_MCP_URL": "", "KEENABLE_API_KEY": ""}):
            self.assertEqual(processor.available_tools(), [])

    def test_voice_live_routes_vacuum_tool_directly(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(vacuum_tools.TOOL_DEFINITIONS)
        voice.send = Mock()
        voice.check = Mock()
        tool = {
            "type": "function_call",
            "name": "vacuum_state",
            "call_id": "vac_1",
            "arguments": "{}",
        }
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
            [
                {"type": "response.audio.delta", "delta": "AAE="},
                {"type": "response.audio_transcript.delta", "delta": "На карте четыре комнаты."},
                {"type": "response.done", "response": {"status": "completed", "output": []}},
            ],
        ])
        order = []
        with (
            patch("app.voice_live.TOOL_ANNOUNCE_DELAY", 0.0),
            patch("app.voice_live.vacuum_tools.execute",
                  side_effect=lambda name, args, **kw: order.append((name, args)) or '{"rooms":[]}'),
        ):
            reply = voice.respond(
                "ru",
                on_audio=Mock(),
                on_tool=lambda name: order.append(("announce", name)),
            )
        self.assertEqual(order, [("announce", "vacuum_state"), ("vacuum_state", "{}")])
        self.assertEqual(reply, "На карте четыре комнаты.")
        self.assertIn("vacuum_state", TOOL_LABELS)
        requests = [call.kwargs["response"] for call in voice.send.call_args_list if call.args[0] == "response.create"]
        self.assertIn(processor.VACUUM_INSTRUCTIONS, requests[0]["instructions"])


class ContinuousWaitingBedTests(unittest.TestCase):
    def test_drop_pending_speech_fades_out_smoothly_without_hard_cut(self):
        assets = AmbientAssets()
        assets._loaded = True
        assets.keys = [array("h", [3000] * 100)]

        chunks = []
        bed = AmbientBed(chunks.append, lambda: None, assets, pace=False)
        bed.start()
        bed.speak_overlay(array("h", [12000] * (FRAME_SAMPLES * 4)).tobytes())
        time.sleep(0.02)
        bed.stop(fade=True, drop_pending_speech=True)

        samples = array("h")
        samples.frombytes(b"".join(chunks))
        self.assertLess(max(abs(s) for s in samples[-20:]), 250)

    def test_ambient_bed_does_not_pile_up_typing_before_cast_client_connects(self):
        assets = AmbientAssets()
        assets._loaded = True
        assets.keys = [array("h", [3000] * 100)]

        connected = threading.Event()
        chunks = []
        bed = AmbientBed(chunks.append, lambda: None, assets, pace=True, wait_connected=connected)
        bed.start()
        time.sleep(0.25)
        before_connect = sum(len(c) for c in chunks)
        bed.stop(fade=True, drop_pending_speech=True)
        total_bytes = sum(len(c) for c in chunks)
        self.assertGreater(before_connect, 0)
        self.assertLessEqual(before_connect, 24000)
        self.assertLessEqual(total_bytes, 36000)

    def test_live_turn_plays_typing_bed_even_without_tool_calls(self):
        store = TaskStore()
        player = Mock()
        turns = LiveTurns(store, player, "http://127.0.0.1:8099/tts", Mock(), lambda *a: b"\x01\x00" * 200)
        turns.ambient._loaded = True
        turns.ambient.keys = [array("h", [4000] * 100)]

        appended = []

        class FakeStream:
            def __init__(self, url, task_id, st, pl):
                self.url, self.task_id = url, task_id
                self.closed = False

            def warm(self):
                pass

            def append(self, pcm):
                appended.append(pcm)

            def close(self):
                self.closed = True
                return {"played": True, "state": "PLAYING", "url": self.url}

        class FakeVoice:
            def __init__(self, lang, check, history=None):
                self.metrics = {
                    "transcribe": {"cloud": True, "total_seconds": 0.1},
                    "process": {"cloud": True, "total_seconds": 0.2},
                    "tts": {"cloud": True, "total_seconds": 0.1},
                }

            def append(self, chunk):
                pass

            def commit(self, history):
                return "Привет"

            def respond(self, lang, *, on_audio, on_tool, on_activity=None):
                time.sleep(0.08)
                self.bed_chunks_before_answer = len(appended)
                on_audio(b"\x10\x00" * 200)
                return "Привет!"

            def close(self):
                pass

        created_voice = {}

        def make_voice(*args, **kwargs):
            v = FakeVoice(*args, **kwargs)
            created_voice["v"] = v
            return v

        with (
            patch("app.live_turn.CastStream", FakeStream),
            patch("app.live_turn.VoiceLive", side_effect=make_voice),
            patch.object(processor, "_history", processor.deque(maxlen=processor.HISTORY_LIMIT)),
        ):
            turns.run("a" * 32, [b"\x00\x01" * 100], "ru", lambda: None)

        self.assertGreater(created_voice["v"].bed_chunks_before_answer, 0)
        self.assertGreater(len(appended), created_voice["v"].bed_chunks_before_answer)

    def test_live_turn_skips_typing_bed_on_empty_transcript(self):
        store = TaskStore()
        player = Mock()
        turns = LiveTurns(store, player, "http://127.0.0.1:8099/tts", Mock(), lambda *a: b"")
        turns.ambient._loaded = True
        turns.ambient.keys = [array("h", [4000] * 100)]

        appended = []

        class FakeStream:
            def __init__(self, url, task_id, st, pl):
                self.url, self.task_id = url, task_id
                self.closed = False

            def warm(self):
                pass

            def append(self, pcm):
                appended.append(pcm)

            def close(self):
                self.closed = True
                return None

        class EmptyVoice:
            def __init__(self, lang, check, history=None):
                self.metrics = {"transcribe": {}}

            def append(self, chunk):
                pass

            def commit(self, history):
                return ""

            def close(self):
                pass

        with (
            patch("app.live_turn.CastStream", FakeStream),
            patch("app.live_turn.VoiceLive", EmptyVoice),
        ):
            turns.run("b" * 32, [b"\x00\x01" * 100], "ru", lambda: None)

        self.assertEqual(appended, [])


if __name__ == "__main__":
    unittest.main()
