"""Azure Voice Live input, Sol tools, and language-specific streaming output."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import threading
import time
from urllib.parse import urlencode, urlsplit

from . import lights_tools, polly_tts, processor, t3_tools, vacuum_tools, web_tools
from .sentences import LineBuffer
from .telemetry import combine_usage, voice_usage

TOOL_LABELS = {
    "web_search": {"en": "Searching the web.", "ru": "Ищу в интернете."},
    "read_web_page": {"en": "Checking sources.", "ru": "Проверяю источники."},
    "t3_list_projects": {"en": "Checking T3.", "ru": "Смотрю проекты."},
    "t3_list_threads": {"en": "Checking agents.", "ru": "Проверяю агентов."},
    "t3_read_thread": {"en": "Reading thread.", "ru": "Читаю тред."},
    "t3_send_thread": {"en": "Messaging agent.", "ru": "Пишу агенту."},
    "t3_launch_thread": {"en": "Starting an agent.", "ru": "Запускаю агента."},
    "t3_interrupt_thread": {"en": "Stopping agent.", "ru": "Останавливаю агента."},
    "vacuum_state": {"en": "Checking the vacuum.", "ru": "Проверяю пылесос."},
    "vacuum_clean": {"en": "Starting the vacuum.", "ru": "Запускаю пылесос."},
    "vacuum_control": {"en": "Controlling the vacuum.", "ru": "Передаю команду пылесосу."},
    "vacuum_voice": {"en": "Playing on the vacuum.", "ru": "Включаю звук на пылесосе."},
    "lights_state": {"en": "Checking the lights.", "ru": "Проверяю свет."},
    "lights_set": {"en": "Adjusting the lights.", "ru": "Переключаю свет."},
    "lights_manage": {"en": "Updating the lights.", "ru": "Настраиваю лампы."},
    "lights_ambient": {"en": "Updating screen sync.", "ru": "Переключаю эмбиент."},
}
SILENT_TOOL_ANNOUNCE = frozenset({
    "lights_set",
    "lights_ambient",
    "lights_state",
    "vacuum_control",
    "t3_interrupt_thread",
})
TOOL_ANNOUNCE_DELAY = float(os.environ.get("TOOL_ANNOUNCE_DELAY", "0.85"))
AZURE_VOICE = "en-US-AvaMultilingualNeural"
RUSSIAN_VOICE = {
    "type": "azure-standard",
    "name": "en-US-Harper:MAI-Voice-2.1-Flash",
    "style": "narrator",
}
MULTILINGUAL_SPEECH_RULES = """- Answer in the request's language. Keep foreign names, technical terms, and acronyms in their original spelling and script.
- Write numbers as they should be spoken in the request's language."""


def enabled():
    return os.environ.get("NEST_VOICE_LIVE", "0").lower() in {"1", "true", "yes"}


def endpoint_url():
    host = urlsplit(os.environ.get("LLM_BASE_URL", "")).hostname or ""
    if not host.endswith(".openai.azure.com"):
        raise RuntimeError("Voice Live requires an Azure OpenAI LLM_BASE_URL")
    foundry = host.removesuffix(".openai.azure.com") + ".services.ai.azure.com"
    query = urlencode({"api-version": "2026-04-10", "model": os.environ["LLM_MODEL"]})
    return f"wss://{foundry}/voice-live/realtime?{query}"


class VoiceLive:
    def __init__(self, lang, check, history=None):
        import websocket

        self.lang, self.check = lang, check
        self.metrics = {}
        self.timeout = websocket.WebSocketTimeoutException
        self.tools = processor.available_tools()
        self.use_polly = polly_tts.available()
        self._sent_history = []
        self.ws = websocket.create_connection(
            endpoint_url(), header={"api-key": os.environ["LLM_API_KEY"]},
            timeout=5, suppress_origin=True,
        )
        try:
            self.ws.settimeout(.25)
            settings = {
                "modalities": ["text"] if self.use_polly else ["text", "audio"],
                "input_audio_format": "pcm16",
                "input_audio_sampling_rate": 16000,
                "input_audio_noise_reduction": {"type": "azure_deep_noise_suppression"},
                "input_audio_transcription": {
                    "model": "azure-speech",
                    "language": {"en": "en-US", "ru": "ru-RU"}.get(lang, "ru-RU,en-US"),
                },
                "turn_detection": None,
                "instructions": processor.SYSTEM_PROMPT + processor.tool_instructions(self.tools),
            }
            if not self.use_polly:
                settings["output_audio_format"] = "pcm16"
                settings["voice"] = {"type": "azure-standard", "name": AZURE_VOICE}
            if effort := os.environ.get("LLM_REASONING_EFFORT"):
                settings["reasoning_effort"] = effort
            if self.tools:
                settings["tools"] = [{"type": "function", **item["function"]} for item in self.tools]
            self.send("session.update", session=settings)
            for event in self.events(10):
                if event["type"] == "session.updated":
                    break
            if history:
                self._upload_history(history)
        except BaseException:
            self.close()
            raise

    def _upload_history(self, history):
        for message in history:
            role = message["role"]
            content = {"type": "text" if role == "assistant" else "input_text",
                       "text": message["content"]}
            self.send("conversation.item.create", item={"type": "message", "role": role,
                                                        "content": [content]})
        self._sent_history = list(history)

    def close(self):
        self.ws.close(timeout=.2)

    def send(self, kind, **payload):
        self.check()
        self.ws.send(json.dumps({"type": kind, **payload}, ensure_ascii=False))

    def events(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            try:
                data = self.ws.recv()
            except self.timeout:
                continue
            if not data:
                raise RuntimeError("Azure Voice Live disconnected")
            event = json.loads(data)
            if event["type"] == "error":
                code = event.get("error", {}).get("code") or "unknown"
                raise RuntimeError(f"Azure Voice Live error ({code})")
            yield event
        raise RuntimeError("Azure Voice Live timed out")

    def append(self, pcm):
        self.send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode("ascii"))

    def commit(self, history):
        sent = getattr(self, "_sent_history", [])
        if history and history[:len(sent)] == sent:
            remaining = history[len(sent):]
        else:
            remaining = history
        if remaining:
            self._upload_history(remaining)
            self._sent_history = list(history)
        started = time.monotonic()
        first = None
        self.send("input_audio_buffer.commit")
        for event in self.events(15):
            match event["type"]:
                case "conversation.item.input_audio_transcription.delta":
                    if event.get("delta") and first is None:
                        first = time.monotonic() - started
                case "conversation.item.input_audio_transcription.completed":
                    total = time.monotonic() - started
                    self.metrics["transcribe"] = {
                        "cloud": True, "total_seconds": total,
                        "first_chunk_seconds": total if first is None else first,
                    }
                    return event.get("transcript", "").strip()
                case "conversation.item.input_audio_transcription.failed":
                    raise RuntimeError("Azure Voice Live transcription failed")

    def respond(self, lang, *, on_audio, on_tool, on_activity=None,
                polly_rate=polly_tts.OUTPUT_SAMPLE_RATE, polly_format="pcm"):
        tools_left = processor.MAX_TOOL_CALLS if self.tools else 0
        announced = False
        use_polly = getattr(self, "use_polly", False)
        settings = {"modalities": ["text"] if use_polly else ["text", "audio"]}
        if lang == "ru" and not use_polly:
            instructions = processor.SYSTEM_PROMPT.replace(
                processor.LOCAL_SPEECH_RULES, MULTILINGUAL_SPEECH_RULES)
            instructions += processor.tool_instructions(self.tools)
            settings.update(voice=RUSSIAN_VOICE, instructions=instructions)
        self.metrics = getattr(self, "metrics", {})
        self.silent = False
        self.history_note = ""
        entries = []
        executed_tools: list[tuple[str, str, str]] = []
        started = time.monotonic()
        first_text = None

        def _finalize_metrics(done_at, *, text_done=None, first_audio=None, last_audio=None,
                              request_started=None, audio_bytes=0, audio_rate=24000,
                              polly_chars=0, polly_cost=0.0):
            for stage in ("transcribe", "process", "tts"):
                self.metrics.setdefault(stage, {}).update(
                    cloud=True, **combine_usage([entry[stage] for entry in entries]))
            self.metrics["process"].update(
                total_seconds=(text_done or done_at) - started,
                first_chunk_seconds=(first_text or text_done or done_at) - started,
            )
            if first_audio is not None and request_started is not None:
                audio_seconds = (
                    audio_bytes / 6000.0
                    if (use_polly and polly_format == "mp3")
                    else audio_bytes / (audio_rate * 2)
                )
                tts_update = {
                    "first_chunk_seconds": first_audio - request_started,
                    "total_seconds": last_audio - request_started,
                    "audio_seconds": audio_seconds,
                    "timing_scope": "Audio measured from the Azure response request",
                }
                if use_polly:
                    tts_update.update(
                        characters=polly_chars,
                        cost_usd=polly_cost,
                        cost_estimated=True,
                    )
                self.metrics["tts"].update(tts_update)

        while True:
            request_started = time.monotonic()
            self.send("response.create", response={
                **settings,
                "tool_choice": "auto" if tools_left else "none",
            })
            words = []
            first_audio = last_audio = text_done = None
            audio_bytes = 0
            polly_chars = 0
            polly_cost = 0.0
            polly_queue: queue.Queue[str | None] | None = None
            polly_thread: threading.Thread | None = None
            polly_error: list[BaseException] = []
            spoken_sentences = 0

            def _emit_polly_chunk(chunk: bytes) -> None:
                nonlocal first_audio, last_audio, audio_bytes
                last_audio = time.monotonic()
                if first_audio is None:
                    first_audio = last_audio
                audio_bytes += len(chunk)
                on_audio(chunk)

            def _polly_worker(q: queue.Queue[str | None]) -> None:
                nonlocal polly_chars, polly_cost
                try:
                    while True:
                        sentence = q.get()
                        if sentence is None:
                            return
                        if polly_format == "mp3":
                            _, stats = polly_tts.stream_mp3(
                                sentence, on_chunk=_emit_polly_chunk, check=self.check
                            )
                        else:
                            polly_kwargs = dict(on_chunk=_emit_polly_chunk, check=self.check)
                            if polly_rate != polly_tts.OUTPUT_SAMPLE_RATE:
                                polly_kwargs["output_rate"] = polly_rate
                            _, stats = polly_tts.stream_pcm(sentence, **polly_kwargs)
                        polly_chars += stats["characters"]
                        polly_cost += stats["cost_usd"]
                except BaseException as exc:
                    polly_error.append(exc)

            def _queue_sentence(sentence: str) -> None:
                nonlocal polly_queue, polly_thread, spoken_sentences
                if polly_error:
                    raise polly_error[0]
                if not spoken_sentences and processor.is_silent_reply(sentence):
                    return
                spoken_sentences += 1
                if polly_queue is None:
                    polly_queue = queue.Queue()
                    polly_thread = threading.Thread(
                        target=_polly_worker, args=(polly_queue,), name="polly-stream", daemon=True
                    )
                    polly_thread.start()
                polly_queue.put(sentence)

            sentences = LineBuffer(_queue_sentence) if use_polly else None
            try:
                for event in self.events():
                    kind = event["type"]
                    if not use_polly and kind in {"response.audio.delta", "response.output_audio.delta"}:
                        audio = base64.b64decode(event["delta"])
                        if audio:
                            last_audio = time.monotonic()
                            if first_audio is None:
                                first_audio = last_audio
                            audio_bytes += len(audio)
                            on_audio(audio)
                    elif kind in {
                        "response.audio_transcript.delta",
                        "response.output_audio_transcript.delta",
                        "response.text.delta",
                        "response.output_text.delta",
                    }:
                        delta = event.get("delta") or ""
                        words.append(delta)
                        if first_text is None and delta:
                            first_text = time.monotonic()
                        if sentences is not None and delta:
                            sentences.feed(delta)
                    elif kind in {
                        "response.audio_transcript.done",
                        "response.output_audio_transcript.done",
                        "response.text.done",
                        "response.output_text.done",
                    }:
                        text_done = time.monotonic()
                    elif kind == "response.done":
                        response = event["response"]
                        if response["status"] != "completed":
                            raise RuntimeError(f"Azure Voice Live response {response['status']}")
                        break
                entries.append(voice_usage(response, os.environ.get("LLM_MODEL", "")))
                calls = [item for item in response.get("output", []) if item["type"] == "function_call"]
                if not calls:
                    full_text = "".join(words).strip()
                    if processor.is_silent_reply(full_text) or (executed_tools and not full_text):
                        self.silent = True
                        self.history_note = (
                            processor.silent_history_note(executed_tools) if executed_tools else ""
                        )
                        _finalize_metrics(time.monotonic(), text_done=text_done)
                        return ""
                    if sentences is not None:
                        sentences.finish()
                    if polly_queue is not None and polly_thread is not None:
                        polly_queue.put(None)
                        polly_thread.join()
                        polly_thread = None
                    if polly_error:
                        raise polly_error[0]
                    _finalize_metrics(
                        time.monotonic(),
                        text_done=text_done,
                        first_audio=first_audio,
                        last_audio=last_audio,
                        request_started=request_started,
                        audio_bytes=audio_bytes,
                        audio_rate=polly_rate if use_polly else 24000,
                        polly_chars=polly_chars,
                        polly_cost=polly_cost,
                    )
                    return full_text
            finally:
                if polly_queue is not None and polly_thread is not None:
                    polly_queue.put(None)
                    polly_thread.join(timeout=5.0)
            if not tools_left:
                raise RuntimeError("Azure Voice Live requested tools after reaching the tool limit")
            planned = []
            announce_candidate = None
            for call in calls:
                self.check()
                if tools_left:
                    tools_left -= 1
                    name = call["name"]
                    if (announce_candidate is None and not announced
                            and name in TOOL_LABELS and name not in SILENT_TOOL_ANNOUNCE):
                        announce_candidate = name
                    planned.append((call, name, True))
                else:
                    planned.append((call, call["name"], False))

            def _run_tool(name, arguments):
                if name in t3_tools.TOOL_NAMES:
                    return t3_tools.execute(name, arguments, check=self.check, on_activity=on_activity)
                if name in vacuum_tools.TOOL_NAMES:
                    return vacuum_tools.execute(name, arguments, check=self.check)
                if name in lights_tools.TOOL_NAMES:
                    return lights_tools.execute(name, arguments, check=self.check)
                return web_tools.execute(name, arguments)

            announce_timer = None
            announce_done = threading.Event()
            announce_lock = threading.Lock()
            if announce_candidate is not None:
                if TOOL_ANNOUNCE_DELAY <= 0:
                    on_tool(announce_candidate)
                    announced = True
                else:
                    def _delayed_announce(tool_name=announce_candidate):
                        nonlocal announced
                        with announce_lock:
                            if announce_done.is_set() or announced:
                                return
                            announced = True
                        try:
                            self.check()
                            on_tool(tool_name)
                        except Exception:
                            pass
                    announce_timer = threading.Timer(TOOL_ANNOUNCE_DELAY, _delayed_announce)
                    announce_timer.daemon = True
                    announce_timer.start()

            run_indices = [idx for idx, (_, _, run) in enumerate(planned) if run]
            results: dict[int, str] = {}
            try:
                if len(run_indices) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(run_indices))) as pool:
                        futures = {
                            idx: pool.submit(_run_tool, planned[idx][1], planned[idx][0].get("arguments", ""))
                            for idx in run_indices
                        }
                        for idx, future in futures.items():
                            self.check()
                            results[idx] = future.result()
                elif len(run_indices) == 1:
                    idx = run_indices[0]
                    results[idx] = _run_tool(planned[idx][1], planned[idx][0].get("arguments", ""))
            finally:
                with announce_lock:
                    announce_done.set()
                if announce_timer is not None:
                    announce_timer.cancel()

            batch_executed: list[tuple[str, str, str]] = []
            all_silent = True
            for idx, (call, name, run) in enumerate(planned):
                self.check()
                if not run:
                    result = "The tool limit is reached. Give your final answer."
                    all_silent = False
                else:
                    result = results[idx]
                    args = call.get("arguments", "")
                    batch_executed.append((name, args, result))
                    executed_tools.append((name, args, result))
                    if not (processor.tool_requested_silent(name, args) and processor.tool_output_succeeded(result)):
                        all_silent = False
                self.send("conversation.item.create", item={
                    "type": "function_call_output", "call_id": call["call_id"], "output": result,
                })
            if batch_executed and all_silent:
                self.silent = True
                self.history_note = processor.silent_history_note(executed_tools)
                _finalize_metrics(time.monotonic())
                return ""
