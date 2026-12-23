import base64
import shutil
import threading
import unittest
from unittest.mock import Mock, patch

from app import processor
from app.cast_stream import CastStream
from app.tasks import TaskStore
from app.voice_live import VoiceLive


class VoiceLiveTests(unittest.TestCase):
    def test_tool_status_precedes_execution_and_russian_streams_harper(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = [object()]
        voice.send = Mock()
        voice.check = Mock()
        tool = {"type": "function_call", "name": "web_search", "call_id": "id",
                "arguments": '{"query":"example"}'}
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
            [{"type": "response.audio.delta", "delta": "AAE="},
             {"type": "response.audio_transcript.delta", "delta": "Откройте GitHub."},
             {"type": "response.done", "response": {"status": "completed", "output": []}}],
        ])
        order = []
        audio = Mock()
        with (
            patch("app.voice_live.TOOL_ANNOUNCE_DELAY", 0.0),
            patch("app.voice_live.web_tools.execute",
                  side_effect=lambda *args: order.append("execute") or "result"),
        ):
            reply = voice.respond("ru", on_audio=audio, on_tool=lambda name: order.append(name))
        self.assertEqual(order, ["web_search", "execute"])
        self.assertEqual(reply, "Откройте GitHub.")
        audio.assert_called_once_with(b"\x00\x01")
        requests = [call.kwargs["response"] for call in voice.send.call_args_list
                    if call.args[0] == "response.create"]
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertEqual(request["modalities"], ["text", "audio"])
            self.assertEqual(request["voice"], {
                "type": "azure-standard", "name": "en-US-Harper:MAI-Voice-2.1-Flash",
                "style": "narrator",
            })
            self.assertIn("original spelling and script", request["instructions"])
            self.assertIn(processor.TOOL_INSTRUCTIONS, request["instructions"])
            self.assertNotIn(processor.LOCAL_SPEECH_RULES, request["instructions"])

    def test_english_uses_azure_audio_and_transcript(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = []
        voice.send = Mock()
        voice.check = Mock()
        voice.events = lambda: iter([
            {"type": "response.audio.delta", "delta": base64.b64encode(b"\x00\x01").decode()},
            {"type": "response.audio_transcript.delta", "delta": "Hello."},
            {"type": "response.done", "response": {"status": "completed", "output": []}},
        ])
        out = Mock()
        reply = voice.respond("en", on_audio=out, on_tool=Mock())
        self.assertEqual(reply, "Hello.")
        out.assert_called_once_with(b"\x00\x01")
        self.assertEqual(voice.send.call_args.kwargs["response"],
                         {"modalities": ["text", "audio"], "tool_choice": "none"})

    def test_voice_usage_is_split_by_stage(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = []
        voice.send = Mock()
        voice.events = lambda: iter([
            {"type": "response.audio_transcript.delta", "delta": "Hello."},
            {"type": "response.audio.delta", "delta": base64.b64encode(bytes(48000)).decode()},
            {"type": "response.done", "response": {"status": "completed", "usage": {
                "output_tokens": 28,
                "input_token_details": {"text_tokens": 100, "audio_tokens": 35,
                                        "cached_tokens_details": {"text_tokens": 20, "audio_tokens": 5}},
                "output_token_details": {"text_tokens": 5, "reasoning_tokens": 3, "audio_tokens": 20},
            }}},
        ])
        with patch.dict("os.environ", {"LLM_MODEL": "gpt-6.1-sol"}):
            voice.respond("en", on_audio=Mock(), on_tool=Mock())
        stt, llm, tts = (voice.metrics[name] for name in ("transcribe", "process", "tts"))
        self.assertEqual(stt["usage"], {"input_tokens": 35, "cached_tokens": 5, "output_tokens": 0})
        self.assertEqual(llm["usage"], {"input_tokens": 100, "cached_tokens": 20, "output_tokens": 8})
        self.assertEqual(tts["audio_seconds"], 1)
        self.assertAlmostEqual(tts["cost_usd"], 20 * 31 / 1_000_000)
        self.assertTrue(all(stage["cost_estimated"] for stage in (stt, llm, tts)))


@unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
class CastStreamTests(unittest.TestCase):
    def test_cast_starts_before_encoder_finishes_and_loads_only_once(self):
        store = TaskStore()
        task = store.create()["id"]
        started = threading.Event()
        player = Mock()
        player.play.side_effect = lambda *a, **kw: started.set() or {"played": True}
        stream = CastStream("http://localhost/audio.mp3", task, store, player)
        try:
            stream.append(bytes(24000))
            self.assertTrue(started.wait(3))
            self.assertFalse(stream.done)
            self.assertTrue(next(stream.read()))
            stream.append(bytes(24000))
        finally:
            stream.close()
        player.play.assert_called_once_with(stream.url, task, live=True)
        self.assertEqual(b"".join(stream.read()), bytes(stream.data))

    def test_parallel_web_tools_preserve_order_and_execute_concurrently(self):
        voice = VoiceLive.__new__(VoiceLive)
        voice.tools = [object()]
        voice.send = Mock()
        voice.check = Mock()
        calls = [
            {"type": "function_call", "name": "web_search", "call_id": "c1", "arguments": '{"query":"a"}'},
            {"type": "function_call", "name": "web_search", "call_id": "c2", "arguments": '{"query":"b"}'},
        ]
        voice.events = Mock(side_effect=[
            [{"type": "response.done", "response": {"status": "completed", "output": calls}}],
            [{"type": "response.audio.delta", "delta": "AAE="},
             {"type": "response.audio_transcript.delta", "delta": "Done."},
             {"type": "response.done", "response": {"status": "completed", "output": []}}],
        ])
        barrier = threading.Barrier(2, timeout=2)
        def parallel_exec(name, args):
            barrier.wait()
            return f"res:{args}"
        with patch("app.voice_live.web_tools.execute", side_effect=parallel_exec):
            reply = voice.respond("en", on_audio=Mock(), on_tool=Mock())
        self.assertEqual(reply, "Done.")
        outputs = [c.kwargs["item"] for c in voice.send.call_args_list
                   if c.args[0] == "conversation.item.create"]
        self.assertEqual([o["call_id"] for o in outputs], ["c1", "c2"])
        self.assertEqual([o["output"] for o in outputs], ['res:{"query":"a"}', 'res:{"query":"b"}'])

    def test_delayed_announcement_skips_fast_tool_and_announces_slow_tool(self):
        import time

        def run_with_sleep(duration):
            voice = VoiceLive.__new__(VoiceLive)
            voice.tools = [object()]
            voice.send = Mock()
            voice.check = Mock()
            tool = {"type": "function_call", "name": "web_search", "call_id": "c1", "arguments": '{"query":"x"}'}
            voice.events = Mock(side_effect=[
                [{"type": "response.done", "response": {"status": "completed", "output": [tool]}}],
                [{"type": "response.audio.delta", "delta": "AAE="},
                 {"type": "response.audio_transcript.delta", "delta": "Ok."},
                 {"type": "response.done", "response": {"status": "completed", "output": []}}],
            ])
            announced = []
            def slow_exec(*_args):
                if duration:
                    time.sleep(duration)
                return "result"
            with (
                patch("app.voice_live.TOOL_ANNOUNCE_DELAY", 0.06),
                patch("app.voice_live.web_tools.execute", side_effect=slow_exec),
            ):
                voice.respond("en", on_audio=Mock(), on_tool=announced.append)
            return announced

        self.assertEqual(run_with_sleep(0.0), [])
        self.assertEqual(run_with_sleep(0.12), ["web_search"])

    def test_live_turn_webaudio_starts_bed_before_stt_and_handles_silent_action(self):
        from app.live_turn import LiveTurns

        events = []

        class FakeWebAudioPlayer:
            def warm(self):
                pass

            def stop(self, url):
                pass

            def live_stop(self, task_id=None):
                events.append(("live_stop", task_id))

            def live_start_bed(self, task_id):
                events.append(("bed_start", task_id))
                return True

            def live_stop_bed(self, task_id, fade_ms=110):
                events.append(("bed_stop", task_id, fade_ms))

            def live_bed_started_at(self, task_id, *, wait=0.0):
                return 123.45

            def live_send_mp3(self, task_id, mp3):
                events.append(("mp3", task_id, len(mp3)))
                return True

            def live_end(self, task_id):
                events.append(("end", task_id))
                return True

            def live_started_at(self, task_id, *, wait=0.0):
                return 124.5

        class SilentVoice:
            def __init__(self, lang, check, history=None):
                self.use_polly = True
                self.silent = False
                self.history_note = ""
                self.metrics = {
                    "transcribe": {"cloud": True, "total_seconds": 0.1},
                    "process": {"cloud": True, "total_seconds": 0.5},
                    "tts": {"cloud": True},
                }

            def append(self, chunk):
                pass

            def commit(self, history):
                events.append(("commit",))
                return "Включи свет."

            def respond(self, lang, *, on_audio, on_tool, on_activity=None, polly_format="pcm"):
                events.append(("respond", polly_format))
                self.silent = True
                self.history_note = "Выполнено без голосового ответа: lights_set"
                return ""

            def close(self):
                pass

        store = TaskStore()
        player = FakeWebAudioPlayer()
        turns = LiveTurns(store, player, "http://127.0.0.1:8099/tts", Mock(), Mock())
        with (
            patch("app.live_turn.VoiceLive", SilentVoice),
            patch.object(processor, "_history", processor.deque(maxlen=processor.HISTORY_LIMIT)),
        ):
            turns.run("c" * 32, [b"\x00\x01" * 100], "ru", lambda: events.append(("received",)))
            history_copy = list(processor._history)

        self.assertEqual(events[:4], [
            ("received",),
            ("bed_start", "c" * 32),
            ("commit",),
            ("respond", "mp3"),
        ])
        self.assertIn(("bed_stop", "c" * 32, 110), events)
        task = store.get("c" * 32)
        self.assertEqual(task["status"], "done")
        stages = {s["name"]: s for s in task["stages"]}
        self.assertEqual(stages["tts"]["status"], "skipped")
        self.assertEqual(stages["output"]["detail"]["transport"], "cast-mse")
        self.assertTrue(stages["output"]["detail"]["silent"])
        self.assertEqual(history_copy[-1]["content"], "Выполнено без голосового ответа: lights_set")
