"""Direct HTTP JSON-RPC client for the local robot vacuum MCP server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os

from .mcp_client import HttpMcpClient, requests_available, tool_def, truncate_output

SUCTION_VALUES = ["closed", "gentle", "normal", "strong", "max"]
WATER_VALUES = ["closed", "low", "middle", "high"]
CLEAN_MODES = ["smart", "wall_follow", "spiral", "chargego"]

TOOL_NAMES = frozenset({
    "vacuum_state",
    "vacuum_clean",
    "vacuum_control",
    "vacuum_voice",
})

TOOL_DEFINITIONS = [
    tool_def(
        "vacuum_state",
        "Get robot vacuum (Silly) live status, battery, settings, room list, and named map objects/furniture. Set include_map=true when coordinates (room & object centers/corners/cleanZones) are needed for zones or goto.",
        {
            "include_map": {"type": "boolean", "description": "Include room and object centers, corners, bounds, and map bounds."},
        },
        [],
    ),
    tool_def(
        "vacuum_clean",
        "Start vacuum cleaning: specific rooms (names or IDs), rectangular map zones, or full home (mode). Optional settings apply before starting.",
        {
            "rooms": {"type": "array", "items": {"type": "string"}, "description": "Room names or IDs."},
            "mode": {"type": "string", "enum": CLEAN_MODES},
            "zones": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "x1": {"type": "integer"},
                        "y1": {"type": "integer"},
                        "x2": {"type": "integer"},
                        "y2": {"type": "integer"},
                    },
                    "required": ["x1", "y1", "x2", "y2"],
                    "additionalProperties": False,
                },
            },
            "passes": {"type": "integer", "description": "1 or 2."},
            "suction": {"type": "string", "enum": SUCTION_VALUES},
            "water": {"type": "string", "enum": WATER_VALUES},
            "carpet_boost": {"type": "boolean"},
            "volume": {"type": "integer"},
        },
        [],
    ),
    tool_def(
        "vacuum_control",
        "Control vacuum (pause, resume, stop, dock, dust_now, seek), move to (x, y) (goto), update settings, or rename rooms.",
        {
            "action": {
                "type": "string",
                "enum": ["pause", "resume", "stop", "dock", "dust_now", "seek", "goto", "settings", "rename_rooms"],
            },
            "x": {"type": "integer"},
            "y": {"type": "integer"},
            "target": {"type": "string", "description": "Named map object (e.g. bed) or room name for goto."},
            "silent": {"type": "boolean", "description": "Turn suction off during goto."},
            "suction": {"type": "string", "enum": SUCTION_VALUES},
            "water": {"type": "string", "enum": WATER_VALUES},
            "volume": {"type": "integer"},
            "dnd": {"type": "boolean"},
            "carpet_boost": {"type": "boolean"},
            "continuous": {"type": "boolean"},
            "dust_freq": {"type": "integer"},
            "rooms": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "name": {"type": "string"},
                    },
                    "required": ["id", "name"],
                    "additionalProperties": False,
                },
            },
        },
        ["action"],
    ),
    tool_def(
        "vacuum_voice",
        "List Silly's voice cues, play a cue_id, or speak Russian text in Maxim's voice on the robot.",
        {
            "action": {"type": "string", "enum": ["list", "play_cue", "say_maxim"]},
            "search": {"type": "string"},
            "cue_id": {"type": "string"},
            "text": {"type": "string"},
        },
        ["action"],
    ),
]


def mcp_url() -> str:
    return os.environ.get("VACUUM_MCP_URL", "").strip()


def available() -> bool:
    return bool(mcp_url() and requests_available())


_CLIENT = HttpMcpClient(mcp_url, label="Vacuum MCP")


def warm() -> None:
    if not available():
        return
    try:
        _CLIENT._ensure_session(mcp_url(), "")
    except Exception:
        pass


def _compact_status(data) -> dict:
    if not isinstance(data, dict):
        return {"result": data}
    out = {
        "connected": data.get("connected"),
        "status": data.get("status"),
        "battery": data.get("battery"),
        "cleaning": data.get("cleaning"),
        "paused": data.get("paused"),
        "docking": data.get("docking"),
        "mode": data.get("mode"),
        "suction": data.get("suction"),
        "water": data.get("water"),
        "mop": data.get("mopInstalled"),
        "carpet_boost": data.get("carpetBoost"),
        "volume": data.get("volume"),
        "dnd": data.get("dnd"),
    }
    if data.get("faults"):
        out["faults"] = data["faults"]
    if data.get("activeTarget"):
        out["active_target"] = data["activeTarget"]
    if data.get("lastError"):
        out["last_error"] = data["lastError"]
    return {k: v for k, v in out.items() if v is not None}


def _compact_rooms(data, *, include_map: bool = False) -> dict:
    if not isinstance(data, dict):
        return {}
    rooms = []
    for r in data.get("rooms") or []:
        if not isinstance(r, dict):
            continue
        item = {"id": r.get("id"), "name": r.get("name"), "areaM2": r.get("areaM2")}
        if include_map:
            for key in ("center", "bounds", "corners"):
                if key in r:
                    item[key] = r[key]
        rooms.append(item)
    out: dict = {"name": data.get("name", "Silly"), "rooms": rooms}
    objects = []
    for o in data.get("objects") or []:
        if not isinstance(o, dict):
            continue
        item = {"id": o.get("id"), "name": o.get("name"), "shape": o.get("shape"), "roomName": o.get("roomName")}
        if include_map:
            for key in ("center", "bounds", "corners", "cleanZone", "vertices", "radius"):
                if key in o:
                    item[key] = o[key]
        objects.append({k: v for k, v in item.items() if v is not None})
    if objects:
        out["objects"] = objects
    if include_map and isinstance(data.get("map"), dict):
        m = data["map"]
        out["map"] = {k: m[k] for k in ("bounds", "dock", "floorAreaM2") if k in m}
    return out


def _normalize_room_specs(rooms: list) -> list:
    return [int(x.strip()) if isinstance(x, str) and x.strip().isdigit() else x for x in rooms]


def _execute(name: str, arguments: str, *, check=None) -> str:
    if check:
        check()
    if name not in TOOL_NAMES:
        raise ValueError(f"Unknown vacuum tool: {name}")
    args = json.loads(arguments) if arguments else {}
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")

    if name == "vacuum_state":
        include_map = bool(args.get("include_map"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_status = pool.submit(_CLIENT.call_tool, "vacuum_status", {}, timeout=15.0)
            f_rooms = pool.submit(_CLIENT.call_tool, "vacuum_rooms", {}, timeout=15.0)
            status_data = f_status.result()
            rooms_data = f_rooms.result()
        merged = {**_compact_rooms(rooms_data, include_map=include_map), **_compact_status(status_data)}
        return json.dumps(merged, ensure_ascii=False)

    if name == "vacuum_clean":
        opts = {k: args[k] for k in ("passes", "suction", "water", "carpet_boost", "volume") if args.get(k) is not None}
        if args.get("rooms"):
            payload = {"rooms": _normalize_room_specs(args["rooms"]), **opts}
            res = _CLIENT.call_tool("vacuum_clean_rooms", payload, timeout=20.0)
        elif args.get("zones"):
            payload = {"zones": args["zones"], **{k: v for k, v in opts.items() if k != "volume"}}
            res = _CLIENT.call_tool("vacuum_clean_zones", payload, timeout=20.0)
        else:
            payload = {k: v for k, v in opts.items() if k != "passes"}
            if args.get("mode"):
                payload["mode"] = args["mode"]
            res = _CLIENT.call_tool("vacuum_clean", payload, timeout=20.0)
        if isinstance(res, dict) and "status" in res:
            res = {**res, "status": _compact_status(res["status"])}
        return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res

    if name == "vacuum_control":
        action = str(args.get("action") or "").strip()
        if action == "goto":
            payload = {}
            if args.get("target"):
                payload["target"] = str(args["target"])
            elif args.get("x") is not None and args.get("y") is not None:
                payload["x"] = int(args["x"])
                payload["y"] = int(args["y"])
            else:
                raise ValueError("x and y or target are required for goto")
            if args.get("silent") is not None:
                payload["silent"] = bool(args["silent"])
            res = _CLIENT.call_tool("vacuum_goto", payload, timeout=20.0)
        elif action == "settings":
            payload = {
                k: args[k]
                for k in ("suction", "water", "volume", "dnd", "carpet_boost", "continuous", "dust_freq")
                if args.get(k) is not None
            }
            res = _CLIENT.call_tool("vacuum_settings", payload, timeout=20.0)
        elif action == "rename_rooms":
            rooms = args.get("rooms")
            if not rooms:
                raise ValueError("rooms is required for rename_rooms")
            res = _CLIENT.call_tool("vacuum_rename_rooms", {"rooms": rooms}, timeout=20.0)
            res = _compact_rooms(res)
        else:
            res = _CLIENT.call_tool("vacuum_control", {"action": action}, timeout=20.0)
        if isinstance(res, dict) and "status" in res:
            res = {**res, "status": _compact_status(res["status"])}
        return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res

    if name == "vacuum_voice":
        payload = {k: args[k] for k in ("action", "search", "cue_id", "text") if args.get(k) is not None}
        res = _CLIENT.call_tool("vacuum_voice", payload, timeout=20.0)
        return json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res

    raise ValueError(f"Unknown vacuum tool: {name}")


def execute(name: str, arguments: str, *, check=None) -> str:
    try:
        output = _execute(name, arguments, check=check)
    except (ValueError, TypeError, RuntimeError) as exc:
        output = json.dumps({"error": str(exc)}, ensure_ascii=False)
    return truncate_output(output)
