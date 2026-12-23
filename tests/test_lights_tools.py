import http.server
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

from app import lights_tools, processor
from app.voice_live import TOOL_LABELS, VoiceLive


class _FakeLightsMcpHandler(http.server.BaseHTTPRequestHandler):
    responses = {}
    calls = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        method = body.get("method")
        if method == "initialize":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "lights-sess-1")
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


class LightsToolsTests(unittest.TestCase):
    def _serve(self, responses):
        calls = []
        handler = type("Handler", (_FakeLightsMcpHandler,), {"responses": responses, "calls": calls})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        lights_tools._CLIENT._reset_session()
        return calls, f"http://127.0.0.1:{server.server_port}/mcp"

    def test_state_set_and_manage_roundtrip(self):
        calls, url = self._serve({
            "lights_status": {
                "connected": True,
                "permitJoinRemaining": 0,
                "lights": [
                    {
                        "id": "00:11",
                        "name": "Lamp 1",
                        "on": True,
                        "brightness": 80,
                        "colorTempK": 2700,
                        "available": True,
                        "capabilities": {"brightness": True, "colorTemp": True, "color": False},
                    }
                ],
            },
            "lights_control": {
                "ok": True,
                "lights": [{"name": "Lamp 1", "on": False, "brightness": 80, "available": True}],
            },
            "lights_manage": {"ok": True, "light": {"name": "Стол", "on": False}},
        })
        with patch.dict(os.environ, {"LIGHTS_MCP_URL": url}):
            st = json.loads(lights_tools.execute("lights_state", '{"refresh": true}'))
            res = json.loads(lights_tools.execute("lights_set", '{"target": "Lamp 1", "on": false}'))
            ren = json.loads(lights_tools.execute("lights_manage", '{"action": "rename", "target": "Lamp 1", "name": "Стол"}'))

        self.assertTrue(st["connected"])
        self.assertEqual(st["lights"][0]["name"], "Lamp 1")
        self.assertEqual(st["lights"][0]["color_temp_k"], 2700)
        self.assertTrue(res["ok"])
        self.assertEqual(ren["light"]["name"], "Стол")
        self.assertIn(("lights_status", {"refresh": True}), calls)
        self.assertIn(("lights_control", {"target": "Lamp 1", "on": False}), calls)
        self.assertIn(("lights_manage", {"action": "rename", "target": "Lamp 1", "name": "Стол"}), calls)

    def test_ambient_tool_posts_config_and_returns_state(self):
        received = []

        class _AmbHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "ok": True,
                    "state": {"enabled": body.get("enabled"), "monitor": "DP-3", "darkOff": True, "monitors": [{"name": "DP-3"}]},
                }).encode())

            def log_message(self, fmt, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AmbHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        with patch.dict(os.environ, {"AMBIENT_API_URL": f"http://127.0.0.1:{srv.server_port}"}):
            res = json.loads(lights_tools.execute("lights_ambient", '{"enabled": true, "monitor": "DP-3"}'))
        self.assertTrue(res["ok"])
        self.assertTrue(res["enabled"])
        self.assertEqual(res["monitor"], "DP-3")
        self.assertEqual(received, [("/api/config", {"enabled": True, "monitor": "DP-3"})])

    def test_processor_exposes_lights_tools_only_when_configured(self):
        with patch.dict(os.environ, {"LIGHTS_MCP_URL": "http://192.168.0.102/lights/mcp", "VACUUM_MCP_URL": "", "T3_MCP_URL": "", "KEENABLE_API_KEY": ""}):
            tools = processor.available_tools()
            names = {t["function"]["name"] for t in tools}
            self.assertEqual(names, lights_tools.TOOL_NAMES)
            self.assertIn(processor.LIGHTS_INSTRUCTIONS, processor.tool_instructions(tools))
        with patch.dict(os.environ, {"LIGHTS_MCP_URL": "", "VACUUM_MCP_URL": "", "T3_MCP_URL": "", "KEENABLE_API_KEY": ""}):
            self.assertEqual(processor.available_tools(), [])

    def test_voice_live_routes_lights_tool_directly(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(lights_tools.TOOL_DEFINITIONS)
        voice.send = Mock()
        voice.check = Mock()
        tool = {
            "type": "function_call",
            "name": "lights_set",
            "call_id": "light_1",
            "arguments": '{"target": "all", "on": true}',
        }
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
            [
                {"type": "response.audio.delta", "delta": "AAE="},
                {"type": "response.audio_transcript.delta", "delta": "Включил свет."},
                {"type": "response.done", "response": {"status": "completed", "output": []}},
            ],
        ])
        order = []
        with patch("app.voice_live.lights_tools.execute",
                   side_effect=lambda name, args, **kw: order.append((name, args)) or '{"ok":true}'):
            reply = voice.respond(
                "ru",
                on_audio=Mock(),
                on_tool=lambda name: order.append(("announce", name)),
            )
        self.assertEqual(order, [("lights_set", '{"target": "all", "on": true}')])
        self.assertEqual(reply, "Включил свет.")
        self.assertIn("lights_set", TOOL_LABELS)
        requests = [call.kwargs["response"] for call in voice.send.call_args_list if call.args[0] == "response.create"]
        self.assertIn(processor.LIGHTS_INSTRUCTIONS, requests[0]["instructions"])

    def test_voice_live_silent_lights_action_skips_second_round_trip(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(lights_tools.TOOL_DEFINITIONS)
        voice.use_polly = True
        voice.send = Mock()
        voice.check = Mock()
        tool = {
            "type": "function_call",
            "name": "lights_set",
            "call_id": "light_silent_1",
            "arguments": '{"target": "all", "on": true, "silent": true}',
        }
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
        ])
        audio = Mock()
        announced = []
        with patch("app.voice_live.lights_tools.execute", return_value='{"ok": true, "lights": [{"name": "Lamp", "on": true}]}'):
            reply = voice.respond("ru", on_audio=audio, on_tool=announced.append)
        self.assertEqual(reply, "")
        self.assertTrue(voice.silent)
        self.assertIn("lights_set", voice.history_note)
        self.assertEqual(announced, [])
        audio.assert_not_called()
        creates = [c for c in voice.send.call_args_list if c.args[0] == "response.create"]
        self.assertEqual(len(creates), 1)

    def test_voice_live_silent_lights_error_falls_back_to_spoken_explanation(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(lights_tools.TOOL_DEFINITIONS)
        voice.use_polly = False
        voice.send = Mock()
        voice.check = Mock()
        tool = {
            "type": "function_call",
            "name": "lights_set",
            "call_id": "light_err_1",
            "arguments": '{"target": "all", "on": true, "silent": true}',
        }
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
            [
                {"type": "response.audio.delta", "delta": "AAE="},
                {"type": "response.audio_transcript.delta", "delta": "Лампа недоступна."},
                {"type": "response.done", "response": {"status": "completed", "output": []}},
            ],
        ])
        audio = Mock()
        with patch("app.voice_live.lights_tools.execute", return_value='{"error": "offline"}'):
            reply = voice.respond("ru", on_audio=audio, on_tool=Mock())
        self.assertEqual(reply, "Лампа недоступна.")
        self.assertFalse(voice.silent)
        audio.assert_called_once_with(b"\x00\x01")
        creates = [c for c in voice.send.call_args_list if c.args[0] == "response.create"]
        self.assertEqual(len(creates), 2)

    def test_voice_live_no_reply_token_is_silent_in_polly_mode(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = list(lights_tools.TOOL_DEFINITIONS)
        voice.use_polly = True
        voice.send = Mock()
        voice.check = Mock()
        voice.events = Mock(side_effect=[
            [
                {"type": "response.text.delta", "delta": "NO_REPLY"},
                {"type": "response.text.done"},
                {"type": "response.done", "response": {"status": "completed", "output": []}},
            ],
        ])
        audio = Mock()
        with patch("app.voice_live.polly_tts.stream_pcm") as polly:
            reply = voice.respond("ru", on_audio=audio, on_tool=Mock())
        self.assertEqual(reply, "")
        self.assertTrue(voice.silent)
        polly.assert_not_called()
        audio.assert_not_called()


if __name__ == "__main__":
    unittest.main()
