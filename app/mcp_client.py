"""Shared Streamable HTTP JSON-RPC client for local MCP servers."""

from __future__ import annotations

import json
import threading
from typing import Callable

try:
    import requests as _requests
except ImportError:
    _requests = None

MAX_OUTPUT_BYTES = 16000
PROTOCOL_VERSION = "2025-03-26"


def requests_available() -> bool:
    return _requests is not None


def tool_def(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def truncate_output(output: str, limit: int = MAX_OUTPUT_BYTES) -> str:
    encoded = output.encode("utf-8")
    if len(encoded) > limit:
        return encoded[:limit].decode("utf-8", errors="ignore") + "\n[Tool result truncated.]"
    return output


def _parse_rpc(response, label: str) -> dict:
    ctype = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if ctype == "text/event-stream":
        last = None
        for line in response.text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    last = json.loads(payload)
        if last is None:
            raise RuntimeError(f"{label} returned empty event stream")
        return last
    return response.json()


class HttpMcpClient:
    def __init__(
        self,
        url_getter: Callable[[], str],
        *,
        token_getter: Callable[[], str] | None = None,
        label: str = "MCP",
    ):
        self._url_getter = url_getter
        self._token_getter = token_getter
        self._label = label
        self._lock = threading.Lock()
        self._session = _requests.Session() if _requests is not None else None
        self._mcp_session_id: str | None = None
        self._session_url: str | None = None
        self._next_id = 0

    def _headers(self, token: str, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        return headers

    def _next_rpc_id(self) -> int:
        with self._lock:
            self._next_id += 1
            return self._next_id

    def _ensure_session(self, url: str, token: str) -> str | None:
        with self._lock:
            if self._mcp_session_id and self._session_url == url:
                return self._mcp_session_id
            req_id = self._next_id + 1
            self._next_id = req_id
            resp = self._session.post(
                url,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "local-nest-mini", "version": "1.0"},
                    },
                },
                headers=self._headers(token),
                timeout=10,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"{self._label} initialize returned HTTP {resp.status_code}")
            sid = resp.headers.get("mcp-session-id")
            self._mcp_session_id = sid
            self._session_url = url
            try:
                self._session.post(
                    url,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=self._headers(token, sid),
                    timeout=5,
                )
            except Exception:
                pass
            return sid

    def _reset_session(self) -> None:
        with self._lock:
            self._mcp_session_id = None
            self._session_url = None

    def call_tool(self, name: str, arguments: dict, *, timeout: float = 35.0) -> dict | str:
        if self._session is None:
            raise RuntimeError("requests library is not installed")
        url = self._url_getter()
        token = self._token_getter() if self._token_getter is not None else ""
        if not url or (self._token_getter is not None and not token):
            raise RuntimeError(f"{self._label} is not configured")

        for attempt in range(2):
            try:
                sid = self._ensure_session(url, token)
                req_id = self._next_rpc_id()
                resp = self._session.post(
                    url,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments},
                    },
                    headers=self._headers(token, sid),
                    timeout=timeout,
                )
            except _requests.RequestException as exc:
                self._reset_session()
                if attempt == 0:
                    continue
                raise RuntimeError(f"{self._label} request failed: {type(exc).__name__}") from None

            if resp.status_code in (400, 404) and attempt == 0:
                self._reset_session()
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"{self._label} returned HTTP {resp.status_code}")

            rpc = _parse_rpc(resp, self._label)
            if "error" in rpc:
                err = rpc["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"{self._label} error: {msg}")
            result = rpc.get("result") or {}
            content = result.get("content") or []
            texts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
            joined = "\n".join(t for t in texts if t).strip()
            if result.get("isError"):
                raise RuntimeError(joined or f"{self._label} tool {name} failed")
            if not joined:
                return {}
            try:
                return json.loads(joined)
            except ValueError:
                return joined
        raise RuntimeError(f"{self._label} call failed")
