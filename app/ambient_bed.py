"""Real-time paced soft mechanical typing bed with spoken progress overlays."""

from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import subprocess
import threading
import time

SAMPLE_RATE = 24000
FRAME_SAMPLES = 2400
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
LEAD_SECONDS = 0.25
BOOTSTRAP_SAMPLES = int(SAMPLE_RATE * 0.25)
FADE_OUT_SAMPLES = int(SAMPLE_RATE * 0.18)
SPEECH_GAP_SAMPLES = int(SAMPLE_RATE * 0.12)
SOUNDS_DIR = Path(__file__).resolve().parent / "sounds"


def _decode_pcm24k(path: Path) -> array:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return array("h")
    usable = len(proc.stdout) - (len(proc.stdout) % 2)
    samples = array("h")
    samples.frombytes(proc.stdout[:usable])
    return samples


class AmbientAssets:
    def __init__(self, sounds_dir: Path | None = None):
        self.sounds_dir = sounds_dir or SOUNDS_DIR
        self._lock = threading.Lock()
        self._loaded = False
        self.keys: list[array] = []
        self.space: array = array("h")

    def warm(self) -> None:
        with self._lock:
            if self._loaded:
                return
            key_paths = sorted(self.sounds_dir.glob("key_*.ogg"))
            space_path = self.sounds_dir / "space.ogg"
            targets = list(key_paths) + ([space_path] if space_path.is_file() else [])
            decoded_map: dict[Path, array] = {}
            if targets:
                with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
                    for path, decoded in zip(targets, pool.map(_decode_pcm24k, targets)):
                        decoded_map[path] = decoded
            self.keys = [decoded_map[p] for p in key_paths if decoded_map.get(p)]
            self.space = decoded_map.get(space_path, array("h"))
            self._loaded = True

    def ready(self) -> bool:
        self.warm()
        return bool(self.keys)


class AmbientBed:
    def __init__(self, append_pcm, check, assets: AmbientAssets, *, pace: bool = True,
                 wait_connected: threading.Event | None = None):
        self._append_pcm = append_pcm
        self._check = check
        self._assets = assets
        self._pace = pace
        self._wait_connected = wait_connected
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._fade_on_stop = True
        self._drop_pending_speech = False
        self._speech_queue: deque[array] = deque()
        self._activity_boost = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._assets.ready():
            return
        self._thread = threading.Thread(target=self._run, name="ambient-bed", daemon=True)
        self._thread.start()

    def pulse_activity(self, _kind: str = "", _title: str = "") -> None:
        with self._lock:
            self._activity_boost = True

    def speak_overlay(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return
        samples = array("h")
        samples.frombytes(pcm_bytes[:usable])
        if SPEECH_GAP_SAMPLES:
            samples.extend([0] * SPEECH_GAP_SAMPLES)
        with self._lock:
            self._speech_queue.append(samples)

    def stop(self, *, fade: bool = True, drop_pending_speech: bool = False) -> None:
        if drop_pending_speech:
            with self._lock:
                self._speech_queue.clear()
        self._drop_pending_speech = drop_pending_speech
        self._fade_on_stop = fade
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def _run(self) -> None:
        keys = self._assets.keys
        space = getattr(self._assets, "space", array("h"))
        rng = random.Random()

        active_keys: list[list] = []
        last_idx = -1
        burst_left = rng.randint(2, 9) if keys else 0
        next_key_in = int(SAMPLE_RATE * rng.uniform(0.14, 0.42)) if keys else 0
        want_space = False

        cur_speech: array | None = None
        cur_speech_pos = 0
        total_emitted = 0
        fading_out = False
        fade_out_left = FADE_OUT_SAMPLES
        started_at = time.monotonic()
        connected_synced = self._wait_connected is None or self._wait_connected.is_set()

        def next_stroke_delay() -> int:
            roll = rng.random()
            if roll < 0.30:
                sec = rng.uniform(0.045, 0.085)
            elif roll < 0.80:
                sec = rng.uniform(0.085, 0.175)
            else:
                sec = rng.uniform(0.180, 0.340)
            return int(SAMPLE_RATE * sec)

        def next_pause_delay() -> int:
            if rng.random() < 0.70:
                sec = rng.uniform(0.22, 0.68)
            else:
                sec = rng.uniform(0.70, 1.55)
            return int(SAMPLE_RATE * sec)

        while True:
            try:
                self._check()
            except Exception:
                return

            with self._lock:
                if cur_speech is None and self._speech_queue:
                    cur_speech = self._speech_queue.popleft()
                    cur_speech_pos = 0
                has_more_speech = cur_speech is not None or bool(self._speech_queue)
                boosted = self._activity_boost
                self._activity_boost = False

            if not connected_synced and total_emitted >= BOOTSTRAP_SAMPLES:
                while not self._wait_connected.is_set():
                    try:
                        self._check()
                    except Exception:
                        return
                    if self._stop_event.is_set():
                        if not self._fade_on_stop:
                            return
                        if self._drop_pending_speech and not active_keys:
                            return
                        break
                    self._wait_connected.wait(timeout=0.02)
                if self._wait_connected.is_set():
                    connected_synced = True
                    started_at = time.monotonic()
                    total_emitted = 0

            if self._stop_event.is_set():
                if not self._fade_on_stop:
                    return
                if self._drop_pending_speech:
                    has_more_speech = False
                if not has_more_speech and not fading_out:
                    fading_out = True
                    fade_out_left = FADE_OUT_SAMPLES

            if boosted and keys and next_key_in > int(SAMPLE_RATE * 0.2):
                next_key_in = int(SAMPLE_RATE * rng.uniform(0.06, 0.16))
                if burst_left <= 0:
                    burst_left = rng.randint(5, 10)

            frame_len = min(FRAME_SAMPLES, fade_out_left) if fading_out else FRAME_SAMPLES
            if frame_len <= 0:
                return

            out = array("h", [0] * frame_len)
            for idx in range(frame_len):
                speech_sample = 0
                if cur_speech is not None:
                    speech_sample = cur_speech[cur_speech_pos]
                    cur_speech_pos += 1
                    if cur_speech_pos >= len(cur_speech):
                        with self._lock:
                            if self._speech_queue:
                                cur_speech = self._speech_queue.popleft()
                                cur_speech_pos = 0
                            else:
                                cur_speech = None
                                cur_speech_pos = 0

                speaking = speech_sample != 0 or cur_speech is not None
                mixed = 0.0

                if keys and not speaking and not fading_out:
                    next_key_in -= 1
                    if next_key_in <= 0:
                        if want_space and space:
                            sample = space
                            gain = rng.uniform(0.28, 0.42)
                            want_space = False
                            burst_left = rng.randint(2, 11)
                            next_key_in = next_pause_delay()
                        else:
                            if len(keys) > 1:
                                idx_pick = rng.randrange(len(keys) - 1)
                                if idx_pick >= last_idx and last_idx >= 0:
                                    idx_pick += 1
                            else:
                                idx_pick = 0
                            last_idx = idx_pick
                            sample = keys[idx_pick]
                            gain = rng.uniform(0.28, 0.50) if rng.random() > 0.15 else rng.uniform(0.20, 0.28)
                            burst_left -= 1
                            if burst_left <= 0:
                                if space and rng.random() < 0.65:
                                    want_space = True
                                    next_key_in = int(SAMPLE_RATE * rng.uniform(0.06, 0.13))
                                else:
                                    burst_left = rng.randint(2, 11)
                                    next_key_in = next_pause_delay()
                            else:
                                next_key_in = next_stroke_delay()
                        active_keys.append([sample, 0, gain])

                if active_keys:
                    still_active = []
                    key_scale = 0.20 if speaking else 1.0
                    for entry in active_keys:
                        ksamp, kpos, kgain = entry
                        mixed += ksamp[kpos] * kgain * key_scale
                        kpos += 1
                        if kpos < len(ksamp):
                            entry[1] = kpos
                            still_active.append(entry)
                    active_keys = still_active

                if fading_out:
                    if self._drop_pending_speech:
                        mixed = (mixed + speech_sample) * (fade_out_left / FADE_OUT_SAMPLES)
                    else:
                        mixed = mixed * (fade_out_left / FADE_OUT_SAMPLES) + speech_sample
                    fade_out_left -= 1
                else:
                    mixed += speech_sample
                val = int(mixed)
                if val > 32767:
                    val = 32767
                elif val < -32768:
                    val = -32768
                out[idx] = val
                total_emitted += 1

            try:
                self._append_pcm(out.tobytes())
            except Exception:
                return

            if fading_out and fade_out_left <= 0:
                return

            if self._pace:
                emitted_seconds = total_emitted / SAMPLE_RATE
                sleep_for = (started_at + emitted_seconds - LEAD_SECONDS) - time.monotonic()
                if sleep_for > 0:
                    deadline = time.monotonic() + sleep_for
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        if self._stop_event.wait(timeout=min(0.04, remaining)):
                            if not self._fade_on_stop:
                                return
                            break
