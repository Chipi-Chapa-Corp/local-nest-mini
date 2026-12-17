"""Play generated WAV files on the selected Cast device."""

import json
import os
from pathlib import Path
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

    def close(self):
        self._listener_attached = False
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
