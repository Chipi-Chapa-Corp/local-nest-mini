"""Direct Amazon Polly streaming PCM synthesis using AWS Signature Version 4."""

from __future__ import annotations

from array import array
import datetime
import hashlib
import hmac
import json
import os
import threading
import time

try:
    import requests as _requests
except ImportError:
    _requests = None

POLLY_STANDARD_RATE_PER_MILLION = 4.0
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
MAX_POLLY_CHARS = 2900

_SESSION = _requests.Session() if _requests is not None else None
_SESSION_LOCK = threading.Lock()
_LAST_USED = 0.0
_WARM_IDLE_SECONDS = 40.0


def voice() -> str:
    return os.environ.get("POLLY_VOICE", "").strip()


def engine() -> str:
    return os.environ.get("POLLY_ENGINE", "standard").strip() or "standard"


def region() -> str:
    return os.environ.get("AWS_REGION", "eu-central-1").strip() or "eu-central-1"


def available() -> bool:
    return bool(
        voice()
        and os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
        and os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
        and _requests is not None
    )


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sign_headers(body: bytes, *, host: str, aws_region: str, access_key: str, secret_key: str) -> dict[str, str]:
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()
    canonical_headers = f"content-type:application/json\nhost:{host}\nx-amz-date:{amz_date}\n"
    signed_headers = "content-type;host;x-amz-date"
    canonical_request = f"POST\n/v1/speech\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    scope = f"{date_stamp}/{aws_region}/polly/aws4_request"
    string_to_sign = (
        f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n"
        f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    )
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, aws_region)
    k_service = _hmac_sha256(k_region, "polly")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    return {
        "Content-Type": "application/json",
        "X-Amz-Date": amz_date,
        "Authorization": auth,
    }


class _Upsampler16to24:
    """Stateful exact 3:2 linear-interpolation upsampler for 16 kHz -> 24 kHz s16le mono."""

    def __init__(self):
        self._carry = b""
        self._has_prev = False
        self._prev = 0
        self._phase = 0

    def feed(self, pcm_16k: bytes) -> bytes:
        data = self._carry + pcm_16k
        usable = len(data) - (len(data) % 2)
        self._carry = data[usable:]
        if usable <= 0:
            return b""
        src = array("h")
        src.frombytes(data[:usable])
        out = array("h")
        has_prev = self._has_prev
        prev = self._prev
        phase = self._phase
        for cur in src:
            if not has_prev:
                out.append(cur)
                has_prev = True
                prev = cur
                phase = 1
            elif phase == 1:
                out.append((prev + 2 * cur) // 3)
                prev = cur
                phase = 2
            else:
                out.append((2 * prev + cur) // 3)
                out.append(cur)
                prev = cur
                phase = 1
        self._has_prev = has_prev
        self._prev = prev
        self._phase = phase
        return out.tobytes()


def _split_chunks(text: str, limit: int = MAX_POLLY_CHARS) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]
    parts = []
    while len(clean) > limit:
        cut = clean.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        parts.append(clean[:cut].strip())
        clean = clean[cut:].strip()
    if clean:
        parts.append(clean)
    return parts


def warm_connection(*, force: bool = False) -> None:
    global _LAST_USED
    if not available() or _SESSION is None:
        return
    now = time.monotonic()
    with _SESSION_LOCK:
        if not force and _LAST_USED and (now - _LAST_USED) < _WARM_IDLE_SECONDS:
            return
        _LAST_USED = now
    try:
        _SESSION.head(f"https://polly.{region()}.amazonaws.com/", timeout=3.0)
    except Exception:
        pass


def stream_pcm(
    text: str,
    *,
    on_chunk=None,
    check=None,
    timeout: float = 15.0,
    output_rate: int = OUTPUT_SAMPLE_RATE,
) -> tuple[bytes, dict]:
    global _LAST_USED
    if _SESSION is None:
        raise RuntimeError("requests library is not installed")
    voice_id = voice()
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
    if not voice_id or not access_key or not secret_key:
        raise RuntimeError("Amazon Polly is not configured")
    if output_rate not in {INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE}:
        raise ValueError("output_rate must be 16000 or 24000")

    aws_region = region()
    polly_engine = engine()
    host = f"polly.{aws_region}.amazonaws.com"
    url = f"https://{host}/v1/speech"

    started = time.monotonic()
    first_chunk_at = None
    upsampler = _Upsampler16to24() if output_rate == OUTPUT_SAMPLE_RATE else None
    carry = b""
    collected = bytearray() if on_chunk is None else None
    total_bytes = 0
    total_chars = 0

    for piece in _split_chunks(text):
        if check:
            check()
        total_chars += len(piece)
        body = json.dumps(
            {
                "Engine": polly_engine,
                "OutputFormat": "pcm",
                "SampleRate": str(INPUT_SAMPLE_RATE),
                "Text": piece,
                "VoiceId": voice_id,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = _sign_headers(
            body,
            host=host,
            aws_region=aws_region,
            access_key=access_key,
            secret_key=secret_key,
        )
        try:
            with _SESSION.post(url, data=body, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"Amazon Polly returned HTTP {resp.status_code}")
                for raw in resp.iter_content(chunk_size=1600):
                    if check:
                        check()
                    if not raw:
                        continue
                    if upsampler is not None:
                        pcm = upsampler.feed(raw)
                    else:
                        data = carry + raw
                        usable = len(data) - (len(data) % 2)
                        carry = data[usable:]
                        pcm = data[:usable]
                    if not pcm:
                        continue
                    if first_chunk_at is None:
                        first_chunk_at = time.monotonic()
                    total_bytes += len(pcm)
                    if on_chunk is not None:
                        on_chunk(pcm)
                    else:
                        collected.extend(pcm)
                _LAST_USED = time.monotonic()
        except RuntimeError:
            raise
        except _requests.RequestException as exc:
            raise RuntimeError(f"Amazon Polly request failed: {type(exc).__name__}") from None

    done = time.monotonic()
    metrics = {
        "cloud": True,
        "first_chunk_seconds": (first_chunk_at - started) if first_chunk_at is not None else (done - started),
        "total_seconds": done - started,
        "audio_seconds": total_bytes / (output_rate * 2),
        "characters": total_chars,
        "cost_usd": total_chars * POLLY_STANDARD_RATE_PER_MILLION / 1_000_000,
        "cost_estimated": True,
    }
    return (bytes(collected) if collected is not None else b""), metrics


def synthesize_pcm(text: str, *, check=None, timeout: float = 15.0, output_rate: int = OUTPUT_SAMPLE_RATE) -> bytes:
    pcm, _ = stream_pcm(text, check=check, timeout=timeout, output_rate=output_rate)
    return pcm


def stream_mp3(text: str, *, on_chunk=None, check=None, timeout: float = 15.0) -> tuple[bytes, dict]:
    global _LAST_USED
    if _SESSION is None:
        raise RuntimeError("requests library is not installed")
    voice_id = voice()
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
    if not voice_id or not access_key or not secret_key:
        raise RuntimeError("Amazon Polly is not configured")

    aws_region = region()
    polly_engine = engine()
    host = f"polly.{aws_region}.amazonaws.com"
    url = f"https://{host}/v1/speech"

    started = time.monotonic()
    first_chunk_at = None
    collected = bytearray() if on_chunk is None else None
    total_bytes = 0
    total_chars = 0

    for piece in _split_chunks(text):
        if check:
            check()
        total_chars += len(piece)
        body = json.dumps(
            {
                "Engine": polly_engine,
                "OutputFormat": "mp3",
                "SampleRate": "22050",
                "Text": piece,
                "VoiceId": voice_id,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = _sign_headers(
            body,
            host=host,
            aws_region=aws_region,
            access_key=access_key,
            secret_key=secret_key,
        )
        try:
            with _SESSION.post(url, data=body, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"Amazon Polly returned HTTP {resp.status_code}")
                for raw in resp.iter_content(chunk_size=4096):
                    if check:
                        check()
                    if not raw:
                        continue
                    if first_chunk_at is None:
                        first_chunk_at = time.monotonic()
                    total_bytes += len(raw)
                    if on_chunk is not None:
                        on_chunk(raw)
                    else:
                        collected.extend(raw)
                _LAST_USED = time.monotonic()
        except RuntimeError:
            raise
        except _requests.RequestException as exc:
            raise RuntimeError(f"Amazon Polly request failed: {type(exc).__name__}") from None

    done = time.monotonic()
    metrics = {
        "cloud": True,
        "first_chunk_seconds": (first_chunk_at - started) if first_chunk_at is not None else (done - started),
        "total_seconds": done - started,
        "audio_seconds": total_bytes / 6000.0,
        "characters": total_chars,
        "cost_usd": total_chars * POLLY_STANDARD_RATE_PER_MILLION / 1_000_000,
        "cost_estimated": True,
    }
    return (bytes(collected) if collected is not None else b""), metrics


def synthesize_mp3(text: str, *, check=None, timeout: float = 15.0) -> bytes:
    mp3, _ = stream_mp3(text, check=check, timeout=timeout)
    return mp3
