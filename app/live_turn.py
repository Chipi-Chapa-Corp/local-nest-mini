"""Run a microphone turn and expose its response as one live Cast stream."""

import hashlib
import os
import threading
from pathlib import Path
import tempfile
import time
import wave

from . import polly_tts, processor
from .ambient_bed import AmbientAssets, AmbientBed
from .cast_stream import CastStream
from .s3_audio import strip_wake_word
from .tasks import TaskCancelled
from .voice_live import SILENT_TOOL_ANNOUNCE, TOOL_LABELS, VoiceLive


class LiveTurns:
    def __init__(self, store, player, base_url, transcribe, speak_pcm, cache_dir=None):
        self.store, self.player = store, player
        self.base_url, self.transcribe, self.speak_pcm = base_url, transcribe, speak_pcm
        self.status_audio = {}
        self.status_mp3 = {}
        self.ambient = AmbientAssets()
        self.cache_dir = Path(cache_dir) if cache_dir else Path(os.environ.get("DATA_DIR", "/data")) / "tts" / "status-cache"
        self.lock = threading.Lock()
        self.current = None

    def warm(self):
        self.ambient.warm()
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        use_polly = polly_tts.available()
        backend = (
            f"polly:{polly_tts.voice()}:{polly_tts.engine()}"
            if use_polly
            else os.environ.get("TTS_BACKEND", "silero_pocket").lower()
        )
        for name, labels in TOOL_LABELS.items():
            if name in SILENT_TOOL_ANNOUNCE:
                continue
            for lang, text in labels.items():
                key = hashlib.sha256(f"{backend}:{lang}:{text}".encode("utf-8")).hexdigest()[:16]
                cached = self.cache_dir / f"{name}-{lang}-{key}.pcm"
                cached_mp3 = self.cache_dir / f"{name}-{lang}-{key}.mp3"
                if use_polly:
                    try:
                        if cached_mp3.is_file() and cached_mp3.stat().st_size > 0:
                            self.status_mp3[name, lang] = cached_mp3.read_bytes()
                        else:
                            mp3 = polly_tts.synthesize_mp3(text)
                            if mp3:
                                self.status_mp3[name, lang] = mp3
                                cached_mp3.write_bytes(mp3)
                    except Exception:
                        pass
                try:
                    if cached.is_file() and cached.stat().st_size > 0:
                        self.status_audio[name, lang] = cached.read_bytes()
                        continue
                except OSError:
                    pass
                pcm = b""
                if use_polly:
                    try:
                        pcm = polly_tts.synthesize_pcm(text)
                    except Exception:
                        pcm = b""
                if not pcm:
                    pcm = self.speak_pcm(text, lang, None)
                self.status_audio[name, lang] = pcm
                try:
                    cached.write_bytes(pcm)
                except OSError:
                    pass

    def get(self, task_id):
        with self.lock:
            if self.current is not None and self.current.task_id == task_id:
                return self.current
        return None

    def run(self, task_id, chunks, lang, received):
        url = f"{self.base_url}/live/{task_id}.mp3"
        stream = CastStream(url, task_id, self.store, self.player)
        with self.lock:
            previous = self.current
            self.current = stream
        if previous is not None:
            if previous.task_id != task_id:
                prior = self.store.get(previous.task_id)
                if prior and prior["status"] == "loading":
                    self.store.cancel(previous.task_id)
            live_stop = getattr(self.player, "live_stop", None)
            if callable(live_stop):
                threading.Thread(target=live_stop, args=(previous.task_id,), daemon=True).start()
            threading.Thread(target=self.player.stop, args=(previous.url,), daemon=True).start()

        check = lambda: self.store.check(task_id)
        stage = "received"
        self.store.create(task_id, source="nest", transport="cast-live")
        self.store.start(task_id, stage)
        warm_player = getattr(self.player, "warm", None)
        if callable(warm_player):
            threading.Thread(target=warm_player, daemon=True).start()
        voice = None
        active_bed: AmbientBed | None = None
        webaudio = False
        webaudio_finished = False
        try:
            pcm = bytearray()
            try:
                with processor._conversation_lock:
                    initial_history = list(processor._history)[-(processor.HISTORY_LIMIT - 1):]
                voice = VoiceLive(lang, check, history=initial_history)
            except TaskCancelled:
                raise
            except Exception as exc:
                self.store.start(task_id, stage, voice_live_error=type(exc).__name__)
            for chunk in chunks:
                check()
                pcm.extend(chunk)
                if voice:
                    try:
                        voice.append(chunk)
                    except TaskCancelled:
                        raise
                    except Exception:
                        voice.close()
                        voice = None
            received()
            self.store.finish(task_id, stage, bytes=len(pcm))
            if not pcm:
                self.store.skip(task_id, "output", "empty audio")
                return

            live_start = getattr(self.player, "live_start_bed", None)
            if callable(live_start):
                try:
                    webaudio = live_start(task_id) is True
                except Exception:
                    webaudio = False
            if webaudio:
                self.store.start(task_id, "output", transport="cast-mse")
            else:
                stream.warm()
                prepare_live = getattr(self.player, "prepare_live", None)
                if callable(prepare_live):
                    threading.Thread(target=prepare_live, daemon=True).start()
            if polly_tts.available():
                threading.Thread(target=polly_tts.warm_connection, daemon=True).start()

            stage = "transcribe"
            self.store.start(task_id, stage, engine="Azure Speech" if voice else "Whisper")
            answer_started = False
            silent_done = False
            local_audio_bytes = 0
            local_audio_mp3 = False
            local_started = local_first = local_done = None
            local_peaks = {}

            def ensure_bed():
                nonlocal active_bed
                if webaudio:
                    return None
                if active_bed is None:
                    bed = AmbientBed(
                        stream.append, check, self.ambient,
                        wait_connected=getattr(stream, "client_connected", None),
                    )
                    bed.start()
                    if bed._thread is not None:
                        active_bed = bed
                return active_bed

            def stop_bed(*, fade=True, drop_pending_speech=False):
                nonlocal active_bed
                if webaudio:
                    self.player.live_stop_bed(task_id, fade_ms=110 if fade else 25)
                    return
                bed, active_bed = active_bed, None
                if bed is not None:
                    bed.stop(fade=fade, drop_pending_speech=drop_pending_speech)

            def _voice_tts_engine():
                if getattr(voice, "use_polly", False):
                    return f"Amazon Polly / {polly_tts.voice()}"
                return "Azure / Harper Narrator" if lang == "ru" else "Azure / Ava"

            def append_answer(audio, *, is_mp3=None):
                nonlocal answer_started
                if audio:
                    if not answer_started:
                        if not webaudio:
                            stop_bed(fade=True, drop_pending_speech=True)
                        if voice:
                            self.store.start(task_id, "tts", engine=_voice_tts_engine())
                    answer_started = True
                    if webaudio:
                        mp3_mode = is_mp3 if is_mp3 is not None else bool(voice and getattr(voice, "use_polly", False))
                        if mp3_mode:
                            self.player.live_send_mp3(task_id, audio)
                        else:
                            self.player.live_send_pcm(task_id, audio, rate=24000)
                    else:
                        stream.append(audio)

            fallback_polly = False

            def speak(text):
                nonlocal local_audio_bytes, local_audio_mp3, local_started, local_first, local_done, fallback_polly
                if local_started is None:
                    local_started = time.monotonic()
                if polly_tts.available():
                    try:
                        self.store.start(task_id, "tts", engine=f"Amazon Polly / {polly_tts.voice()}")
                        def _on_polly(chunk):
                            nonlocal local_audio_bytes, local_first, local_done
                            local_audio_bytes += len(chunk)
                            local_done = time.monotonic()
                            if local_first is None:
                                local_first = local_done
                            append_answer(chunk, is_mp3=webaudio)
                        if webaudio:
                            local_audio_mp3 = True
                            polly_tts.stream_mp3(text, on_chunk=_on_polly, check=check)
                        else:
                            local_audio_mp3 = False
                            polly_tts.stream_pcm(text, on_chunk=_on_polly, check=check)
                        fallback_polly = True
                        return
                    except TaskCancelled:
                        raise
                    except Exception:
                        pass
                local_audio_mp3 = False
                self.store.start(task_id, "tts", engine="Silero / Xenia" if lang == "ru" else "Pocket / Alba")
                audio = self.speak_pcm(text, lang, task_id)
                local_audio_bytes += len(audio)
                local_done = time.monotonic()
                if local_first is None:
                    local_first = local_done
                metrics = self.store.detail(task_id, "tts").get("metrics", {})
                for key in ("peak_rss_mib", "peak_vram_mib"):
                    if key in metrics:
                        local_peaks[key] = max(local_peaks.get(key, 0), metrics[key])
                append_answer(audio, is_mp3=False)

            def announce(name):
                labels = TOOL_LABELS[name]
                self.store.start(task_id, "process", tool=labels[lang])
                if webaudio:
                    mp3_clip = self.status_mp3.get((name, lang))
                    if not mp3_clip and polly_tts.available():
                        try:
                            mp3_clip = polly_tts.synthesize_mp3(labels[lang], check=check)
                        except TaskCancelled:
                            raise
                        except Exception:
                            mp3_clip = b""
                    if mp3_clip:
                        self.player.live_send_overlay_mp3(task_id, mp3_clip)
                        return
                clip = self.status_audio.get((name, lang))
                if not clip and polly_tts.available():
                    try:
                        clip = polly_tts.synthesize_pcm(labels[lang], check=check)
                    except TaskCancelled:
                        raise
                    except Exception:
                        clip = b""
                if not clip:
                    clip = self.speak_pcm(labels[lang], lang, task_id)
                if webaudio:
                    self.player.live_send_overlay(task_id, clip, rate=24000)
                    return
                bed = ensure_bed()
                if bed is not None:
                    bed.speak_overlay(clip)
                else:
                    stream.append(clip)

            def pulse(kind, title):
                if webaudio:
                    self.player.live_pulse_bed(task_id)
                elif active_bed is not None:
                    active_bed.pulse_activity(kind, title)

            if voice:
                try:
                    with processor._conversation_lock:
                        query = strip_wake_word(voice.commit(
                            list(processor._history)[-(processor.HISTORY_LIMIT - 1):]))
                        if not query:
                            if webaudio:
                                self.player.live_stop_bed(task_id, fade_ms=80)
                                webaudio_finished = True
                            self.store.finish(task_id, stage, text="")
                            self.store.skip(task_id, "output", "empty transcript")
                            return
                        lang = reply_language(lang, query)
                        input_seconds = len(pcm) / 32000
                        self.store.finish(task_id, stage, text=query, lang=lang,
                                          metrics={**voice.metrics["transcribe"], "audio_seconds": input_seconds})
                        stage = "process"
                        self.store.start(task_id, stage, text=query, engine="Azure Voice Live")
                        ensure_bed()
                        respond_kwargs = dict(on_audio=append_answer, on_tool=announce, on_activity=pulse)
                        if webaudio and getattr(voice, "use_polly", False):
                            respond_kwargs["polly_format"] = "mp3"
                        reply = voice.respond(lang, **respond_kwargs)
                        if not answer_started:
                            if getattr(voice, "silent", False):
                                silent_done = True
                                stop_bed(fade=True, drop_pending_speech=True)
                            else:
                                raise RuntimeError("Azure Voice Live returned no audio")
                        check()
                        self.store.update_detail(task_id, "transcribe", metrics={
                            **voice.metrics["transcribe"], "audio_seconds": input_seconds,
                        })
                        if reply:
                            processor._history.extend(({"role": "user", "content": query},
                                                       {"role": "assistant", "content": reply}))
                        elif getattr(voice, "history_note", ""):
                            processor._history.extend(({"role": "user", "content": query},
                                                       {"role": "assistant", "content": voice.history_note}))
                except TaskCancelled:
                    raise
                except Exception as exc:
                    if answer_started:
                        raise
                    if not webaudio:
                        stop_bed(fade=False)
                    self.store.start(task_id, stage, voice_live_error=str(exc))
                    voice.close()
                    voice = None

            if voice is None:
                stage = "transcribe"
                self.store.start(task_id, stage, engine="Whisper")
                with tempfile.TemporaryDirectory(prefix="nest-voice-") as directory:
                    wav = Path(directory) / "input.wav"
                    with wave.open(str(wav), "wb") as audio:
                        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        audio.writeframes(pcm)
                    query = strip_wake_word(self.transcribe(wav, lang, task_id))
                self.store.finish(task_id, stage, text=query)
                if not query:
                    if webaudio:
                        self.player.live_stop_bed(task_id, fade_ms=80)
                        webaudio_finished = True
                    self.store.skip(task_id, "output", "empty transcript")
                    return
                lang = reply_language(lang, query)
                stage = "process"
                self.store.start(task_id, stage, text=query, engine="Responses fallback")
                ensure_bed()
                reply = processor.respond(query, check=check, on_sentence=speak, task_id=task_id)
                if not answer_started and reply == "":
                    silent_done = True
                    stop_bed(fade=True, drop_pending_speech=True)
            if voice:
                engine = _voice_tts_engine()
                self.store.finish(task_id, "process", response=reply, lang=lang,
                                  silent=silent_done, metrics=voice.metrics["process"])
                if silent_done:
                    self.store.skip(task_id, "tts", "silent action")
                else:
                    self.store.finish(task_id, "tts", engine=engine, metrics=voice.metrics["tts"])
            else:
                engine = (
                    f"Amazon Polly / {polly_tts.voice()}"
                    if fallback_polly
                    else ("Silero / Xenia" if lang == "ru" else "Pocket / Alba")
                )
                self.store.finish(task_id, "process", response=reply, lang=lang, silent=silent_done)
                if silent_done:
                    self.store.skip(task_id, "tts", "silent action")
                else:
                    audio_seconds = (
                        local_audio_bytes / 6000.0 if local_audio_mp3 else local_audio_bytes / 48000.0
                    )
                    metrics = {"local": not fallback_polly, "cloud": fallback_polly,
                               **local_peaks, "audio_seconds": audio_seconds}
                    if local_started is not None:
                        metrics.update(first_chunk_seconds=local_first - local_started,
                                       total_seconds=local_done - local_started)
                    self.store.finish(task_id, "tts", engine=engine, metrics=metrics)
            stage = "output"
            if webaudio:
                bed_at = self.player.live_bed_started_at(task_id, wait=0.2)
                if silent_done:
                    webaudio_finished = True
                    check()
                    detail = {"transport": "cast-mse", "silent": True, "played": True}
                    if bed_at is not None:
                        detail["bed_started_at"] = bed_at
                    self.store.finish(task_id, stage, **detail)
                else:
                    self.player.live_end(task_id)
                    started_at = self.player.live_started_at(task_id, wait=1.5)
                    webaudio_finished = True
                    check()
                    detail = {"transport": "cast-mse", "played": True, "state": "PLAYING"}
                    if started_at is not None:
                        detail["cast_started_at"] = started_at
                    if bed_at is not None:
                        detail["bed_started_at"] = bed_at
                    self.store.finish(task_id, stage, **detail)
                return
            result = stream.close()
            check()
            if silent_done:
                self.store.finish(task_id, stage, transport="cast-live", silent=True, **(result or {}))
                return
            if not result:
                raise RuntimeError("No Cast playback started")
            self.store.finish(task_id, stage, transport="cast-live", **result)
        except (EOFError, TaskCancelled):
            self.store.cancel(task_id)
        except Exception as exc:
            self.store.fail(task_id, stage, f"{type(exc).__name__}: {exc}")
        finally:
            if webaudio and not webaudio_finished:
                try:
                    self.player.live_stop(task_id)
                except Exception:
                    pass
            if active_bed is not None:
                try:
                    active_bed.stop(fade=False)
                except Exception:
                    pass
            if voice:
                voice.close()
            if not stream.closed:
                try:
                    stream.close()
                except Exception:
                    pass


def reply_language(lang, text):
    if lang in {"en", "ru"}:
        return lang
    return "ru" if any("\u0400" <= char <= "\u04ff" for char in text) else "en"
