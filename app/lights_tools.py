"""Direct HTTP JSON-RPC client for the local smart lights MCP server."""

from __future__ import annotations

import json
import os

from .mcp_client import HttpMcpClient, requests_available, tool_def, truncate_output

TOOL_NAMES = frozenset({
    "lights_state",
    "lights_set",
    "lights_manage",
    "lights_ambient",
})

TOOL_DEFINITIONS = [
    tool_def(
        "lights_state",
        "Get live status of all smart lamps (name, on, brightness, colorTempK, colorHex, capabilities).",
        {
            "refresh": {"type": "boolean", "description": "Read fresh live state before returning."},
        },
        [],
    ),
    tool_def(
        "lights_set",
        "Control one lamp, a list, or 'all': power, brightness (0-100), color_temp_k (2700 warm..6000 cool), or color (hex or name).",
        {
            "target": {"type": "string", "description": "Lamp name, ID, 1-based number, substring, or 'all'."},
            "targets": {"type": "array", "items": {"type": "string"}},
            "on": {"type": "boolean"},
            "toggle": {"type": "boolean"},
            "brightness": {"type": "integer", "description": "0-100%."},
            "color_temp_k": {"type": "integer", "description": "Kelvin (e.g. 2700 warm, 4000 neutral, 6000 cool)."},
            "color": {"type": "string", "description": "Hex (#rrggbb) or color/warmth name."},
            "transition": {"type": "number", "description": "Seconds."},
            "silent": {"type": "boolean", "description": "True when no spoken reply is needed on success."},
        },
        [],
    ),
    tool_def(
        "lights_manage",
        "Manage lamps: commission (Matter pairing code), rename, identify (blink), refresh, or remove.",
        {
            "action": {
                "type": "string",
                "enum": ["commission", "rename", "identify", "refresh", "remove"],
            },
            "target": {"type": "string"},
            "name": {"type": "string"},
            "code": {"type": "string"},
            "seconds": {"type": "integer"},
        },
        ["action"],
    ),
    tool_def(
        "lights_ambient",
        "Control PC screen ambient light sync (Ambilight). Omit enabled to check status.",
        {
            "enabled": {"type": "boolean"},
            "monitor": {"type": "string"},
            "dark_off": {"type": "boolean"},
            "silent": {"type": "boolean", "description": "True when no spoken reply is needed on success."},
        },
        [],
    ),
]


def mcp_url() -> str:
    return os.environ.get("LIGHTS_MCP_URL", "").strip()


def available() -> bool:
    return bool(mcp_url() and requests_available())


_CLIENT = HttpMcpClient(mcp_url, label="Lights MCP")


def warm() -> None:
    if not available():
        return
    try:
        _CLIENT._ensure_session(mcp_url(), "")
    except Exception:
        pass


def _compact_light(item: dict) -> dict:
    caps = item.get("capabilities") or {}
    out = {
        "name": item.get("name"),
        "device_type": item.get("deviceType"),
        "on": item.get("on"),
        "brightness": item.get("brightness"),
        "color_temp_k": item.get("colorTempK"),
        "color_hex": item.get("colorHex"),
        "available": item.get("available"),
        "supports_brightness": caps.get("brightness"),
        "supports_color_temp": caps.get("colorTemp"),
        "supports_color": caps.get("color"),
    }
    return {k: v for k, v in out.items() if v is not None}


def _compact_state(data) -> dict:
    if not isinstance(data, dict):
        return {"result": data}
    out = {
        "connected": data.get("connected"),
        "permit_join_remaining": data.get("permitJoinRemaining", 0),
        "lights": [_compact_light(x) for x in (data.get("lights") or []) if isinstance(x, dict)],
    }
    if data.get("lastError"):
        out["last_error"] = data["lastError"]
    return out


def ambient_url() -> str:
    explicit = os.environ.get("AMBIENT_API_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    base = mcp_url()
    if base.endswith("/lights/mcp"):
        return base[: -len("/lights/mcp")] + "/ambient"
    return ""


def _execute(name: str, arguments: str, *, check=None) -> str:
    if check:
        check()
    if name not in TOOL_NAMES:
        raise ValueError(f"Unknown lights tool: {name}")
    args = json.loads(arguments) if arguments else {}
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")

    if name == "lights_state":
        payload = {"refresh": True} if args.get("refresh") else {}
        res = _CLIENT.call_tool("lights_status", payload, timeout=15.0)
        return json.dumps(_compact_state(res), ensure_ascii=False)

    if name == "lights_set":
        payload = {}
        if args.get("targets"):
            payload["target"] = args["targets"]
        elif args.get("target") is not None:
            payload["target"] = args["target"]
        for key in ("on", "toggle", "brightness", "color_temp_k", "color", "transition"):
            if args.get(key) is not None:
                payload[key] = args[key]
        res = _CLIENT.call_tool("lights_control", payload, timeout=20.0)
        if isinstance(res, dict) and isinstance(res.get("lights"), list):
            res = {"ok": bool(res.get("ok", True)), "lights": [_compact_light(x) for x in res["lights"] if isinstance(x, dict)]}
        return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res

    if name == "lights_manage":
        payload = {k: args[k] for k in ("action", "target", "name", "code", "seconds") if args.get(k) is not None}
        res = _CLIENT.call_tool("lights_manage", payload, timeout=125.0)
        if isinstance(res, dict):
            if isinstance(res.get("light"), dict):
                res = {**res, "light": _compact_light(res["light"])}
            if isinstance(res.get("lights"), list):
                res = {**res, "lights": [_compact_light(x) for x in res["lights"] if isinstance(x, dict)]}
        return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res

    if name == "lights_ambient":
        import requests

        base = ambient_url()
        if not base:
            raise RuntimeError("Ambient screen sync URL is not configured")
        patch = {}
        if args.get("enabled") is not None:
            patch["enabled"] = bool(args["enabled"])
        if args.get("monitor") is not None:
            patch["monitor"] = str(args["monitor"])
        if args.get("dark_off") is not None:
            patch["darkOff"] = bool(args["dark_off"])
        if patch:
            resp = requests.post(f"{base}/api/config", json=patch, timeout=5.0)
        else:
            resp = requests.get(f"{base}/api/state", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        st = data.get("state", data) if isinstance(data, dict) else data
        return json.dumps({
            "ok": True,
            "enabled": st.get("enabled"),
            "monitor": st.get("monitor"),
            "dark_off": st.get("darkOff"),
            "monitors": [m.get("name") for m in (st.get("monitors") or [])],
        }, ensure_ascii=False)

    raise ValueError(f"Unknown lights tool: {name}")


def execute(name: str, arguments: str, *, check=None) -> str:
    try:
        output = _execute(name, arguments, check=check)
    except (ValueError, TypeError, RuntimeError) as exc:
        output = json.dumps({"error": str(exc)}, ensure_ascii=False)
    return truncate_output(output)
