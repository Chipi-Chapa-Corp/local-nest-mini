from array import array
import http.server
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from app import polly_tts
from app.live_turn import LiveTurns
from app.tasks import TaskStore
from app.voice_live import SILENT_TOOL_ANNOUNCE, TOOL_LABELS, VoiceLive


class PollyTtsTests(unittest.TestCase):
    def test_upsampler_16k_to_24k_is_exact_and_chunk_boundary_invariant(self):
        src = array("h", [i * 100 - 5000 for i in range(100)])
        raw = src.tobytes()

        full = polly_tts._Upsampler16to24().feed(raw)
        up = polly_tts._Upsampler16to24()
        pieces = b"".join(up.feed(raw[i:i + 7]) for i in range(0, len(raw), 7))

        self.assertEqual(full, pieces)
        out = array("h")
        out.frombytes(full)
        self.assertEqual(len(out), 149)
        self.assertEqual(out[0], src[0])
        self.assertEqual(out[1], (src[0] + 2 * src[1]) // 3)
        self.assertEqual(out[2], (2 * src[1] + src[2]) // 3)
        self.assertEqual(out[3], src[2])

    def test_stream_pcm_signs_request_and_streams_24k_audio(self):
        captured = {}
        pcm_16k = array("h", [1000, 2000, 3000, 4000] * 10).tobytes()

        class FakePolly(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["auth"] = self.headers.get("Authorization", "")
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm")
                self.end_headers()
                self.wfile.write(pcm_16k)

            def log_message(self, fmt, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakePolly)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        orig_post = polly_tts._SESSION.post
        chunks = []

        def redirect_post(url, **kwargs):
            return orig_post(f"http://127.0.0.1:{server.server_port}/v1/speech", **kwargs)

        with (
            patch.dict(os.environ, {
                "AWS_ACCESS_KEY_ID": "AKIATEST",
                "AWS_SECRET_ACCESS_KEY": "SECRETTEST",
                "AWS_REGION": "eu-central-1",
                "POLLY_VOICE": "Maxim",
            }),
            patch.object(polly_tts._SESSION, "post", side_effect=redirect_post),
        ):
            _, metrics = polly_tts.stream_pcm("Привет, мир!", on_chunk=chunks.append)

        self.assertEqual(captured["path"], "/v1/speech")
        self.assertTrue(captured["auth"].startswith("AWS4-HMAC-SHA256 Credential=AKIATEST/"))
        self.assertIn("/eu-central-1/polly/aws4_request", captured["auth"])
        self.assertEqual(captured["body"]["VoiceId"], "Maxim")
        self.assertEqual(captured["body"]["OutputFormat"], "pcm")
        self.assertEqual(captured["body"]["SampleRate"], "16000")
        self.assertGreater(len(b"".join(chunks)), len(pcm_16k))
        self.assertEqual(metrics["characters"], len("Привет, мир!"))
        self.assertAlmostEqual(metrics["cost_usd"], len("Привет, мир!") * 4.0 / 1_000_000)

    def test_voice_live_streams_text_only_sentences_into_polly(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = []
        voice.use_polly = True
        voice.send = Mock()
        voice.check = Mock()
        voice.events = lambda: iter([
            {"type": "response.text.delta", "delta": "Первая фраза. "},
            {"type": "response.text.delta", "delta": "Вторая фраза."},
            {"type": "response.text.done"},
            {"type": "response.done", "response": {"status": "completed", "output": []}},
        ])
        spoken = []
        audio_chunks = []

        def fake_polly(text, *, on_chunk=None, check=None):
            spoken.append(text)
            on_chunk(b"\x01\x00" * 100)
            return b"", {"characters": len(text), "cost_usd": len(text) * 4.0 / 1_000_000}

        with patch("app.voice_live.polly_tts.stream_pcm", side_effect=fake_polly):
            reply = voice.respond("ru", on_audio=audio_chunks.append, on_tool=Mock())

        self.assertEqual(reply, "Первая фраза. Вторая фраза.")
        self.assertEqual(spoken, ["Первая фраза.", "Вторая фраза."])
        self.assertEqual(len(audio_chunks), 2)
        self.assertEqual(
            voice.send.call_args.kwargs["response"],
            {"modalities": ["text"], "tool_choice": "none"},
        )
        self.assertEqual(voice.metrics["tts"]["characters"], len("Первая фраза.") + len("Вторая фраза."))

    def test_live_turns_warm_caches_tool_labels_with_polly_when_configured(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_tts = Mock(return_value=b"\x02\x00")
            turns = LiveTurns(TaskStore(), Mock(), "http://127.0.0.1:8099/tts", Mock(), local_tts, cache_dir=tmpdir)
            turns.ambient._loaded = True
            turns.ambient.keys = [array("h", [100] * 10)]
            with (
                patch("app.live_turn.polly_tts.available", return_value=True),
                patch("app.live_turn.polly_tts.voice", return_value="Maxim"),
                patch("app.live_turn.polly_tts.engine", return_value="standard"),
                patch("app.live_turn.polly_tts.synthesize_mp3", return_value=b"\xff\xfb\x90\x00" * 10),
                patch("app.live_turn.polly_tts.synthesize_pcm", return_value=b"\x03\x00" * 50) as synth,
            ):
                turns.warm()
            expected_labels = [name for name in TOOL_LABELS if name not in SILENT_TOOL_ANNOUNCE]
            self.assertEqual(synth.call_count, len(expected_labels) * 2)
            local_tts.assert_not_called()
            self.assertEqual(turns.status_audio["vacuum_state", "ru"], b"\x03\x00" * 50)
            self.assertEqual(turns.status_mp3["vacuum_state", "ru"], b"\xff\xfb\x90\x00" * 10)

    def test_stream_pcm_native_16k_skips_upsampling(self):
        pcm_16k = array("h", [1000, -2000, 3000, -4000] * 10).tobytes()

        class FakePolly(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm")
                self.end_headers()
                self.wfile.write(pcm_16k)

            def log_message(self, fmt, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakePolly)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        orig_post = polly_tts._SESSION.post
        chunks = []
        with (
            patch.dict(os.environ, {
                "AWS_ACCESS_KEY_ID": "AKIATEST",
                "AWS_SECRET_ACCESS_KEY": "SECRETTEST",
                "AWS_REGION": "eu-central-1",
                "POLLY_VOICE": "Maxim",
            }),
            patch.object(
                polly_tts._SESSION,
                "post",
                side_effect=lambda url, **kw: orig_post(f"http://127.0.0.1:{server.server_port}/v1/speech", **kw),
            ),
        ):
            _, metrics = polly_tts.stream_pcm("Тест", on_chunk=chunks.append, output_rate=16000)

        self.assertEqual(b"".join(chunks), pcm_16k)
        self.assertAlmostEqual(metrics["audio_seconds"], len(pcm_16k) / 32000)


if __name__ == "__main__":
    unittest.main()
