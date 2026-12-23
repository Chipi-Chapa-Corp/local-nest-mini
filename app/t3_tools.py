"""Direct HTTP JSON-RPC client for T3 Code's local MCP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from .mcp_client import HttpMcpClient, requests_available, tool_def as _tool_def, truncate_output as _truncate

WAIT_CHUNK_MS = 20000
MAX_WAIT_SECONDS = 180.0

TOOL_NAMES = frozenset({
    "t3_list_projects",
    "t3_list_threads",
    "t3_read_thread",
    "t3_send_thread",
    "t3_launch_thread",
    "t3_interrupt_thread",
})


TOOL_DEFINITIONS = [
    _tool_def(
        "t3_list_projects",
        "List T3 Code projects (id, title, workspaceRoot).",
        {"limit": {"type": "integer"}},
        [],
    ),
    _tool_def(
        "t3_list_threads",
        "List recent T3 Code threads newest first.",
        {
            "project_id": {"type": "string"},
            "title_contains": {"type": "string"},
            "statuses": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer"},
        },
        [],
    ),
    _tool_def(
        "t3_read_thread",
        "Read recent messages from a T3 Code thread.",
        {
            "thread_id": {"type": "string"},
            "limit": {"type": "integer"},
        },
        ["thread_id"],
    ),
    _tool_def(
        "t3_send_thread",
        "Message an existing T3 Code thread. Set wait=true only when asked to wait for the reply.",
        {
            "thread_id": {"type": "string"},
            "message": {"type": "string"},
            "wait": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["auto", "queue", "steer", "restart"]},
        },
        ["thread_id", "message"],
    ),
    _tool_def(
        "t3_launch_thread",
        "Start a new T3 Code thread (project_id for a repo, or scratch=true for PC/email/thinking tasks). Set wait=true to wait for its reply; set reasoning_effort='high' for complex thinking/coding.",
        {
            "title": {"type": "string"},
            "message": {"type": "string"},
            "project_id": {"type": "string"},
            "scratch": {"type": "boolean"},
            "wait": {"type": "boolean"},
            "archive_after": {"type": "boolean"},
            "reasoning_effort": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        ["title", "message"],
    ),
    _tool_def(
        "t3_interrupt_thread",
        "Stop a running T3 Code thread.",
        {
            "thread_id": {"type": "string"},
            "reason": {"type": "string"},
        },
        ["thread_id"],
    ),
]


def mcp_url() -> str:
    return os.environ.get("T3_MCP_URL", "").strip()


def _token_path() -> Path:
    explicit = os.environ.get("T3_MCP_TOKEN_FILE", "").strip()
    if explicit:
        return Path(explicit)
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    candidate = data_dir / "t3-mcp-token.json"
    if candidate.is_file():
        return candidate
    return Path.home() / ".config" / "local-nest-mini" / "t3-mcp-token.json"


def _load_token() -> str:
    direct = os.environ.get("T3_MCP_TOKEN", "").strip()
    if direct:
        return direct
    path = _token_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("mcpToken"), str):
            return data["mcpToken"].strip()
    except (OSError, ValueError):
        pass
    return ""


def available() -> bool:
    return bool(mcp_url() and _load_token() and requests_available())


_CLIENT = HttpMcpClient(mcp_url, token_getter=_load_token, label="T3 MCP")
_EFFORT_OPTION_KEYS = ("reasoningEffort", "effort", "thought_level", "variant")
_CAPABILITIES_TTL = 300.0
_CAPABILITIES_CACHE: tuple[float, dict] | None = None


def warm() -> None:
    if not available():
        return
    try:
        _CLIENT._ensure_session(mcp_url(), _load_token())
    except Exception:
        pass


def _capabilities() -> dict | None:
    global _CAPABILITIES_CACHE
    now = time.monotonic()
    if _CAPABILITIES_CACHE is not None and (now - _CAPABILITIES_CACHE[0]) < _CAPABILITIES_TTL:
        return _CAPABILITIES_CACHE[1]
    try:
        data = _CLIENT.call_tool("orchestrator_capabilities", {}, timeout=10)
    except Exception:
        return None
    if isinstance(data, dict):
        _CAPABILITIES_CACHE = (now, data)
        return data
    return None


def _effort_option(model_entry: dict, effort: str) -> dict:
    for opt in model_entry.get("options") or ():
        if not isinstance(opt, dict):
            continue
        opt_id = opt.get("id")
        values = opt.get("values") or ()
        if opt_id in _EFFORT_OPTION_KEYS and effort in values:
            return {opt_id: effort}
    return {}


def _resolve_model_selection(effort: str = "") -> dict | None:
    default_provider = os.environ.get("T3_DEFAULT_PROVIDER", "").strip()
    default_model = os.environ.get("T3_DEFAULT_MODEL", "").strip()
    if not effort and not (default_provider and default_model):
        return None
    caps = _capabilities() if effort else None
    providers = caps.get("providers") if isinstance(caps, dict) else None

    if default_provider and default_model:
        selection: dict = {"instanceId": default_provider, "model": default_model}
        if effort and isinstance(providers, list):
            for prov in providers:
                if isinstance(prov, dict) and prov.get("providerInstanceId") == default_provider:
                    for item in prov.get("models") or ():
                        if isinstance(item, dict) and item.get("id") == default_model:
                            opts = _effort_option(item, effort)
                            if opts:
                                selection["options"] = opts
                            return selection
        return selection

    if not isinstance(providers, list):
        return None

    candidates: list[tuple[int, dict]] = []
    for prov in providers:
        if not isinstance(prov, dict):
            continue
        pid = prov.get("providerInstanceId")
        if not isinstance(pid, str) or not pid:
            continue
        for item in prov.get("models") or ():
            if not isinstance(item, dict):
                continue
            mid = item.get("id")
            if not isinstance(mid, str) or not mid:
                continue
            opts = _effort_option(item, effort)
            if not opts:
                continue
            priority = 0 if item.get("favorite") else 1
            candidates.append((priority, {"instanceId": pid, "model": mid, "options": opts}))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


def _compact_read(data) -> dict | str:
    if not isinstance(data, dict):
        return data
    thread = data.get("thread") if isinstance(data.get("thread"), dict) else {}
    messages = []
    for key in ("items", "messages"):
        items = data.get(key)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                text = item.get("text") or item.get("content")
                if not isinstance(text, str) or not text.strip():
                    continue
                role = item.get("role") or item.get("author") or item.get("type") or ""
                messages.append({"role": role, "text": text.strip()})
            break
    out: dict = {"messages": messages}
    if thread.get("title"):
        out["title"] = thread["title"]
    if thread.get("status"):
        out["status"] = thread["status"]
    return out


def _compact_projects(data) -> dict:
    if not isinstance(data, dict):
        return {"result": data}
    projects = []
    for item in data.get("projects") or []:
        if isinstance(item, dict):
            projects.append({
                "id": item.get("id"),
                "title": item.get("title"),
                "workspaceRoot": item.get("workspaceRoot"),
            })
    return {"projects": projects}


def _compact_threads(data) -> dict:
    if not isinstance(data, dict):
        return {"result": data}
    threads = []
    for item in data.get("threads") or []:
        if isinstance(item, dict):
            threads.append({
                "threadId": item.get("threadId"),
                "projectId": item.get("projectId"),
                "title": item.get("title"),
                "status": item.get("status"),
                "model": item.get("model"),
            })
    return {"threads": threads}


def _extract_reply(read_data) -> str:
    if isinstance(read_data, str):
        return read_data.strip()
    if not isinstance(read_data, dict):
        return ""
    for key in ("items", "messages"):
        items = read_data.get(key)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                role = (item.get("role") or item.get("author") or item.get("kind") or "").lower()
                if role in {"assistant", "agent", "model", "assistant_message"}:
                    text = item.get("text") or item.get("content") or ""
                    if isinstance(text, str) and text.strip():
                        return text.strip()
    return json.dumps(read_data, ensure_ascii=False)


def _wait_and_read(thread_id: str, run_id: str | None, *, check=None, on_activity=None, archive_after: bool = False) -> dict:
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    wait_result = {}
    while True:
        if check:
            check()
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            return {
                "threadId": thread_id,
                "status": "still_running",
                "note": "The T3 agent is still working after 3 minutes. Tell the user it is still running in T3 Code.",
            }
        args = {"threadId": thread_id, "timeoutMs": min(WAIT_CHUNK_MS, remaining_ms)}
        if run_id:
            args["runId"] = run_id
        wait_result = _CLIENT.call_tool("t3_thread_wait", args, timeout=(min(WAIT_CHUNK_MS, remaining_ms) / 1000) + 15)
        if on_activity:
            on_activity("wait", thread_id)
        if isinstance(wait_result, dict):
            status = str(wait_result.get("status") or wait_result.get("state") or "").lower()
            timed_out = bool(wait_result.get("timedOut") or wait_result.get("timeout"))
            if timed_out or status in {"running", "starting", "queued", "preparing"}:
                continue
        break

    read_data = _CLIENT.call_tool("t3_thread_read", {"threadId": thread_id, "limit": 6, "maxCharsPerItem": 4000})
    reply = _extract_reply(read_data)
    if archive_after:
        try:
            _CLIENT.call_tool("t3_thread_organize", {"threadId": thread_id, "action": "archive"}, timeout=10)
        except Exception:
            pass
    return {
        "threadId": thread_id,
        "status": wait_result.get("status") if isinstance(wait_result, dict) else "done",
        "reply": reply,
    }


def _execute(name: str, arguments: str, *, check=None, on_activity=None) -> str:
    if check:
        check()
    args = json.loads(arguments) if arguments else {}
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")

    if name == "t3_list_projects":
        params = {}
        if args.get("limit"):
            params["limit"] = int(args["limit"])
        data = _CLIENT.call_tool("t3_project_list", params)
        return json.dumps(_compact_projects(data), ensure_ascii=False)

    if name == "t3_list_threads":
        params = {"limit": int(args.get("limit") or 10)}
        if args.get("project_id"):
            params["projectId"] = str(args["project_id"])
        else:
            params["allProjects"] = True
        if args.get("title_contains"):
            params["titleContains"] = str(args["title_contains"])
        if args.get("statuses"):
            params["statuses"] = list(args["statuses"])
        data = _CLIENT.call_tool("t3_thread_list", params)
        return json.dumps(_compact_threads(data), ensure_ascii=False)

    if name == "t3_read_thread":
        thread_id = str(args.get("thread_id") or "").strip()
        if not thread_id:
            raise ValueError("thread_id is required")
        data = _CLIENT.call_tool("t3_thread_read", {
            "threadId": thread_id,
            "limit": int(args.get("limit") or 6),
            "maxCharsPerItem": 4000,
        })
        compact = _compact_read(data)
        return json.dumps(compact, ensure_ascii=False) if not isinstance(compact, str) else compact

    if name == "t3_send_thread":
        thread_id = str(args.get("thread_id") or "").strip()
        message = str(args.get("message") or "").strip()
        if not thread_id or not message:
            raise ValueError("thread_id and message are required")
        params = {"threadId": thread_id, "message": message}
        if args.get("mode"):
            params["mode"] = str(args["mode"])
        sent = _CLIENT.call_tool("t3_thread_send", params)
        if args.get("wait"):
            run_id = sent.get("runId") if isinstance(sent, dict) else None
            out = _wait_and_read(thread_id, run_id, check=check, on_activity=on_activity)
            return json.dumps(out, ensure_ascii=False)
        return json.dumps(sent, ensure_ascii=False) if not isinstance(sent, str) else sent

    if name == "t3_launch_thread":
        title = str(args.get("title") or "").strip()
        message = str(args.get("message") or "").strip()
        if not title or not message:
            raise ValueError("title and message are required")
        params: dict = {"title": title, "message": message}
        project_id = str(args.get("project_id") or "").strip()
        scratch = bool(args.get("scratch")) if "scratch" in args else (not project_id)
        if project_id:
            params["projectId"] = project_id
        else:
            params["scratch"] = True
        reasoning_effort = str(args.get("reasoning_effort") or "").strip().lower()
        selection = _resolve_model_selection(reasoning_effort)
        if selection:
            params["modelSelection"] = selection
        launched = _CLIENT.call_tool("t3_thread_launch", params)
        if args.get("wait") and isinstance(launched, dict) and launched.get("threadId"):
            archive = bool(args.get("archive_after")) if "archive_after" in args else scratch
            out = _wait_and_read(
                launched["threadId"],
                launched.get("runId"),
                check=check,
                on_activity=on_activity,
                archive_after=archive,
            )
            return json.dumps(out, ensure_ascii=False)
        return json.dumps(launched, ensure_ascii=False) if not isinstance(launched, str) else launched

    if name == "t3_interrupt_thread":
        thread_id = str(args.get("thread_id") or "").strip()
        if not thread_id:
            raise ValueError("thread_id is required")
        params = {"threadId": thread_id}
        if args.get("reason"):
            params["reason"] = str(args["reason"])
        data = _CLIENT.call_tool("t3_thread_interrupt", params)
        return json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data

    raise ValueError(f"Unknown T3 tool: {name}")


def execute(name: str, arguments: str, *, check=None, on_activity=None) -> str:
    try:
        output = _execute(name, arguments, check=check, on_activity=on_activity)
    except (ValueError, TypeError, RuntimeError) as exc:
        output = json.dumps({"error": str(exc)}, ensure_ascii=False)
    return _truncate(output)
