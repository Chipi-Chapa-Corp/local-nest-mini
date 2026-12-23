"""Play generated WAV files on the selected Cast device."""

import base64
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .tasks import TASKS, TaskCancelled

CAST_NAME = os.environ.get("CAST_NAME", "Office speaker")
ENABLED = os.environ.get("PLAYER_ENABLED", "0").lower() in {"1", "true", "yes"}
TIMEOUT = float(os.environ.get("CAST_TIMEOUT", "10"))
DISCOVERY_TIMEOUT = float(os.environ.get("CAST_DISCOVERY_TIMEOUT", "3"))
CONNECT_TIMEOUT = float(os.environ.get("CAST_CONNECT_TIMEOUT", "3"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
NEST_ADDRESS_PATH = DATA_DIR / "nest-address.json"
DEFAULT_MEDIA_RECEIVER = "CC1AD845"
LIVE_NAMESPACE = "urn:x-cast:local.nest"
LIVE_MP3_CHUNK_BYTES = 16384


def _pcm_to_mp3(pcm_bytes: bytes, rate: int = 24000) -> bytes:
    if not pcm_bytes:
        return b""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-threads", "1", "-filter_threads", "1",
            "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
            "-c:a", "libmp3lame", "-b:a", "64k", "-write_xing", "0",
            "-id3v2_version", "0", "-f", "mp3", "pipe:1",
        ],
        input=pcm_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("PCM to MP3 encoding failed")
    return proc.stdout


def _make_live_controller():
    from pychromecast.controllers import BaseController

    class _LiveAudioController(BaseController):
        def __init__(self):
            super().__init__(LIVE_NAMESPACE, DEFAULT_MEDIA_RECEIVER)
            self._lock = threading.Lock()
            self._pong_event = threading.Event()
            self._pong_data: dict | None = None
            self._events: dict[tuple[str, str], threading.Event] = {}
            self._stamps: dict[tuple[str, str], float] = {}

        def receive_message(self, _message, data):
            if not isinstance(data, dict):
                return False
            kind = data.get("type")
            if kind == "pong":
                with self._lock:
                    self._pong_data = dict(data)
                    self._pong_event.set()
                return True
            if kind in {"bed_started", "started", "ended"}:
                turn = str(data.get("turn") or "")
                key = (turn, kind)
                with self._lock:
                    self._stamps[key] = time.time()
                    ev = self._events.get(key)
                    if ev is not None:
                        ev.set()
                    if len(self._stamps) > 64:
                        oldest = next(iter(self._stamps))
                        self._stamps.pop(oldest, None)
                        self._events.pop(oldest, None)
                return True
            return False

        def prepare_turn(self, turn: str) -> None:
            with self._lock:
                for kind in ("bed_started", "started", "ended"):
                    self._events[(turn, kind)] = threading.Event()
                    self._stamps.pop((turn, kind), None)

        def wait_event(self, turn: str, kind: str, timeout: float = 2.0) -> float | None:
            with self._lock:
                if (turn, kind) in self._stamps:
                    return self._stamps[(turn, kind)]
                ev = self._events.setdefault((turn, kind), threading.Event())
            ev.wait(timeout=timeout)
            with self._lock:
                return self._stamps.get((turn, kind))

        def stamp(self, turn: str, kind: str) -> float | None:
            with self._lock:
                return self._stamps.get((turn, kind))

        def ping(self, timeout: float = 2.0) -> dict | None:
            with self._lock:
                self._pong_event.clear()
                self._pong_data = None
            self.send_message({"type": "ping"})
            self._pong_event.wait(timeout=timeout)
            with self._lock:
                return dict(self._pong_data) if self._pong_data is not None else None

        def send_cmd(self, payload: dict) -> None:
            self.send_message(payload)

    return _LiveAudioController()


class _StatusWake:
    def __init__(self, event: threading.Event):
        self._event = event

    def new_media_status(self, _status):
        self._event.set()

    def load_media_failed(self, _item, _error_code):
        self._event.set()


def _lease_host() -> str | None:
    try:
        payload = json.loads(NEST_ADDRESS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    address = payload.get("address")
    expires = payload.get("expires_at", 0)
    if isinstance(address, str) and address and (not expires or time.time() < float(expires)):
        return address
    return None


class _Player:
    def __init__(self):
        self._lock = threading.Lock()
        self._cast = None
        self._browser = None
        self._status_event = threading.Event()
        self._listener_attached = False
        self._live_ctrl = None
        self._live_reloaded = False
        self._live_supported: bool | None = None

    def available(self):
        try:
            import pychromecast  # noqa: F401
        except ImportError:
            return False
        return True

    def _is_connected(self, cast) -> bool:
        socket_client = getattr(cast, "socket_client", None)
        if socket_client is None:
            return True
        return bool(getattr(socket_client, "is_connected", True))

    def _attach_listener(self, cast):
        if self._listener_attached:
            return
        register = getattr(cast.media_controller, "register_status_listener", None)
        if callable(register):
            try:
                register(_StatusWake(self._status_event))
                self._listener_attached = True
            except Exception:
                pass
        register_handler = getattr(cast, "register_handler", None)
        if callable(register_handler) and self._live_ctrl is None:
            try:
                ctrl = _make_live_controller()
                register_handler(ctrl)
                self._live_ctrl = ctrl
            except Exception:
                self._live_ctrl = None

    def _connect(self):
        if self._cast is not None:
            if self._is_connected(self._cast):
                self._attach_listener(self._cast)
                return self._cast
            self.close()
        import pychromecast

        host = _lease_host()
        if host:
            try:
                cast = pychromecast.get_chromecast_from_host(
                    (host, 8009, None, None, CAST_NAME),
                    tries=1,
                    timeout=CONNECT_TIMEOUT,
                )
                cast.wait(timeout=CONNECT_TIMEOUT)
                self._cast = cast
                self._attach_listener(cast)
                return cast
            except Exception:
                pass

        casts, browser = pychromecast.get_chromecasts(timeout=DISCOVERY_TIMEOUT)
        cast = next((item for item in casts if item.name == CAST_NAME), None)
        if cast is None:
            pychromecast.discovery.stop_discovery(browser)
            raise RuntimeError(f"Cast device not found: {CAST_NAME}")
        cast.wait(timeout=CONNECT_TIMEOUT)
        self._cast = cast
        self._browser = browser
        self._attach_listener(cast)
        return cast

    def warm(self):
        if not ENABLED:
            return
        try:
            with self._lock:
                self._connect()
        except Exception:
            pass

    def prepare_live(self):
        if not ENABLED:
            return
        try:
            with self._lock:
                cast = self._connect()
                if getattr(cast, "app_id", None) != DEFAULT_MEDIA_RECEIVER:
                    start_app = getattr(cast, "start_app", None)
                    if callable(start_app):
                        start_app(DEFAULT_MEDIA_RECEIVER, timeout=CONNECT_TIMEOUT)
        except Exception:
            try:
                with self._lock:
                    self.close()
            except Exception:
                pass

    def play(self, url: str, task_id: str | None = None, *, wait=False, duration=None, live=False):
        if not ENABLED:
            return {"played": False, "reason": "player disabled"}
        with self._lock:
            TASKS.check(task_id)
            try:
                result = self._play_locked(url, task_id, live=live)
            except TaskCancelled:
                self.close()
                raise
            except Exception:
                self.close()
                TASKS.check(task_id)
                result = self._play_locked(url, task_id, live=live)
            if wait and result.get("played"):
                try:
                    self._wait_finished(url, task_id, duration)
                except TaskCancelled:
                    self._stop_media(self._cast.media_controller)
                    raise
            return result

    def _wait_finished(self, url, task_id, duration):
        media = self._cast.media_controller
        deadline = time.monotonic() + max(TIMEOUT, (duration or 0) + TIMEOUT)
        while time.monotonic() < deadline:
            TASKS.check(task_id)
            media.update_status()
            if media.status.content_id and media.status.content_id != url:
                raise RuntimeError("Cast playback was replaced")
            if media.status.player_state == "IDLE":
                reason = media.status.idle_reason
                if reason in {None, "FINISHED"}:
                    return
                raise RuntimeError(f"Cast playback ended: {reason}")
            time.sleep(.1)
        self._stop_media(media)
        raise RuntimeError("Cast playback did not finish in time")

    @staticmethod
    def _stop_media(media):
        try:
            media.stop(timeout=1)
        except Exception:
            pass

    def _play_locked(self, url: str, task_id: str | None = None, *, live=False):
        cast = self._connect()
        media = cast.media_controller
        self._status_event.clear()
        if live:
            media.play_media(url, "audio/mpeg", stream_type="LIVE")
        else:
            media.play_media(url, "audio/wav")
        state = "UNKNOWN"
        deadline = time.monotonic() + TIMEOUT
        while True:
            if TASKS.cancelled(task_id):
                self._stop_media(media)
                raise TaskCancelled("task interrupted")
            state = media.status.player_state
            if state in {"PLAYING", "BUFFERING"} and media.status.content_id == url:
                break
            if (state == "IDLE" and media.status.content_id == url
                    and media.status.idle_reason == "FINISHED"):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._status_event.wait(timeout=min(0.05, remaining))
            self._status_event.clear()
        content_id = media.status.content_id or ""
        if state in {"PLAYING", "BUFFERING"} and content_id == url:
            return {"played": True, "state": state, "url": url}
        if state == "IDLE" and content_id == url:
            return {"played": True, "state": state, "url": url}
        raise RuntimeError(f"Cast did not start playback: {state}")

    def stop(self, url):
        with self._lock:
            if self._cast is not None:
                media = self._cast.media_controller
                if media.status.content_id == url:
                    self._stop_media(media)

    def _has_live_namespace(self, cast) -> bool:
        status = getattr(cast, "status", None)
        namespaces = getattr(status, "namespaces", None) or ()
        return LIVE_NAMESPACE in namespaces

    def _ensure_live_locked(self):
        if not ENABLED or self._live_supported is False:
            return None
        cast = self._connect()
        if self._live_ctrl is None:
            return None
        if getattr(cast, "app_id", None) != DEFAULT_MEDIA_RECEIVER:
            start_app = getattr(cast, "start_app", None)
            if not callable(start_app):
                return None
            start_app(DEFAULT_MEDIA_RECEIVER, timeout=CONNECT_TIMEOUT)
        if not self._has_live_namespace(cast):
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not self._has_live_namespace(cast):
                time.sleep(0.05)
        if not self._has_live_namespace(cast) and not self._live_reloaded:
            self._live_reloaded = True
            quit_app = getattr(cast, "quit_app", None)
            start_app = getattr(cast, "start_app", None)
            if callable(quit_app) and callable(start_app):
                try:
                    quit_app(timeout=CONNECT_TIMEOUT)
                    time.sleep(0.3)
                    start_app(DEFAULT_MEDIA_RECEIVER, timeout=CONNECT_TIMEOUT)
                    deadline = time.monotonic() + 4.0
                    while time.monotonic() < deadline and not self._has_live_namespace(cast):
                        time.sleep(0.05)
                except Exception:
                    pass
        if self._has_live_namespace(cast):
            self._live_supported = True
            return self._live_ctrl
        self._live_supported = False
        return None

    def _send_live(self, payload: dict) -> bool:
        if not ENABLED:
            return False
        with self._lock:
            try:
                ctrl = self._ensure_live_locked()
                if ctrl is None:
                    return False
                ctrl.send_cmd(payload)
                return True
            except Exception:
                self.close()
                try:
                    ctrl = self._ensure_live_locked()
                    if ctrl is None:
                        return False
                    ctrl.send_cmd(payload)
                    return True
                except Exception:
                    return False

    def live_ping(self, timeout: float = 2.0) -> dict | None:
        if not ENABLED:
            return None
        with self._lock:
            try:
                ctrl = self._ensure_live_locked()
                if ctrl is None:
                    return None
                return ctrl.ping(timeout=timeout)
            except Exception:
                return None

    def live_start_bed(self, task_id: str) -> bool:
        if not ENABLED:
            return False
        with self._lock:
            try:
                ctrl = self._ensure_live_locked()
                if ctrl is None:
                    return False
                ctrl.prepare_turn(task_id)
                ctrl.send_cmd({"type": "bed_start", "turn": task_id})
                return True
            except Exception:
                self.close()
                try:
                    ctrl = self._ensure_live_locked()
                    if ctrl is None:
                        return False
                    ctrl.prepare_turn(task_id)
                    ctrl.send_cmd({"type": "bed_start", "turn": task_id})
                    return True
                except Exception:
                    return False

    def live_pulse_bed(self, task_id: str) -> None:
        self._send_live({"type": "bed_pulse", "turn": task_id})

    def live_stop_bed(self, task_id: str, fade_ms: int = 120) -> None:
        self._send_live({"type": "bed_stop", "turn": task_id, "fade_ms": fade_ms})

    def _send_mp3_chunks(self, kind: str, task_id: str, mp3_bytes: bytes) -> bool:
        if not mp3_bytes:
            return True
        for offset in range(0, len(mp3_bytes), LIVE_MP3_CHUNK_BYTES):
            chunk = mp3_bytes[offset:offset + LIVE_MP3_CHUNK_BYTES]
            ok = self._send_live({
                "type": kind,
                "turn": task_id,
                "data": base64.b64encode(chunk).decode("ascii"),
            })
            if not ok:
                return False
        return True

    def live_send_mp3(self, task_id: str, mp3_bytes: bytes) -> bool:
        return self._send_mp3_chunks("mp3", task_id, mp3_bytes)

    def live_send_overlay_mp3(self, task_id: str, mp3_bytes: bytes) -> bool:
        return self._send_mp3_chunks("overlay_mp3", task_id, mp3_bytes)

    def live_send_overlay(self, task_id: str, pcm_bytes: bytes, rate: int = 24000) -> bool:
        return self.live_send_overlay_mp3(task_id, _pcm_to_mp3(pcm_bytes, rate=rate))

    def live_send_pcm(self, task_id: str, pcm_bytes: bytes, rate: int = 24000) -> bool:
        return self.live_send_mp3(task_id, _pcm_to_mp3(pcm_bytes, rate=rate))

    def live_end(self, task_id: str) -> bool:
        return self._send_live({"type": "end", "turn": task_id})

    def live_started_at(self, task_id: str, *, wait: float = 0.0) -> float | None:
        ctrl = self._live_ctrl
        if ctrl is None:
            return None
        if wait > 0:
            return ctrl.wait_event(task_id, "started", timeout=wait)
        return ctrl.stamp(task_id, "started")

    def live_bed_started_at(self, task_id: str, *, wait: float = 0.0) -> float | None:
        ctrl = self._live_ctrl
        if ctrl is None:
            return None
        if wait > 0:
            return ctrl.wait_event(task_id, "bed_started", timeout=wait)
        return ctrl.stamp(task_id, "bed_started")

    def live_stop(self, task_id: str | None = None, fade_ms: int = 25) -> None:
        payload: dict = {"type": "stop", "fade_ms": fade_ms}
        if task_id:
            payload["turn"] = task_id
        with self._lock:
            if self._cast is not None and self._live_ctrl is not None and self._has_live_namespace(self._cast):
                try:
                    self._live_ctrl.send_cmd(payload)
                except Exception:
                    pass

    def close(self):
        self._listener_attached = False
        self._live_ctrl = None
        if self._cast is not None:
            try:
                self._cast.disconnect(timeout=1)
            except Exception:
                pass
            self._cast = None
        if self._browser is not None:
            try:
                import pychromecast

                pychromecast.discovery.stop_discovery(self._browser)
            finally:
                self._browser = None
                self._cast = None


PLAYER = _Player()
