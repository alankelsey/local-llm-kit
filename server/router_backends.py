"""Classifier and Ollama streaming backends for local-llm-kit (R3a in docs/ROUTER-SPEC.md)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from router_rules import Label, parse_label

# --- constants ----------------------------------------------------------------

CPU_URL = "http://127.0.0.1:11436"
CPU_MODEL = "chat-cpu"
GPU_URL = "http://127.0.0.1:11434"
GPU_MODEL = "qwen27-shared"

CLASSIFY_TIMEOUT_S = 5.0

CLASSIFY_SYSTEM = (
    "Classify the user's message for a home voice assistant. Reply with one word: easy or hard. "
    "easy = greetings, small talk, simple facts, timers, lights, weather, short answers. "
    "hard = reasoning, explanations, coding, planning, writing, multi-step or expert questions."
)

# --- transport type aliases ----------------------------------------------------

PostJson = Callable[[str, dict[str, Any], float], Any]
StreamJson = Callable[[str, dict[str, Any], float | None], Iterator[dict[str, Any]]]


# --- types ---------------------------------------------------------------------


class BackendError(Exception):
    """Structured error carrying a machine-readable *kind* (no message text)."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


@dataclass(frozen=True)
class OllamaReply:
    """Result of a single (streamed) Ollama chat call."""

    content: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    first_token_s: float | None
    total_s: float
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass
class StreamStats:
    """Filled in by stream_ollama when the stream finishes."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    first_token_s: float | None = None
    total_s: float = 0.0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


# --- classify (with tool-call helpers, R6a) ------------------------------------


def _args_obj(args: Any) -> dict[str, Any]:
    """OpenAI arguments (JSON string) -> object; bad JSON or non-dict -> {}."""
    if isinstance(args, str):
        try:
            result = json.loads(args)
        except ValueError:
            return {}
        return result if isinstance(result, dict) else {}
    if isinstance(args, dict):
        return args
    return {}


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI chat messages -> Ollama /api/chat messages (new dicts; input untouched)."""
    names: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        tool_calls = m.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            converted: list[dict[str, Any]] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                converted.append({"function": {"name": name, "arguments": _args_obj(fn.get("arguments"))}})
                if tc.get("id"):
                    names[tc["id"]] = name
            entry["tool_calls"] = converted
        if m["role"] == "tool" and m.get("tool_call_id") in names:
            entry["tool_name"] = names[m["tool_call_id"]]
        out.append(entry)
    return out


def openai_tool_calls(calls: list[dict[str, Any]], start: int = 0) -> list[dict[str, Any]]:
    """Ollama tool_calls -> OpenAI form with index (start, start+1, ...), id, type, and arguments as a JSON string."""
    result: list[dict[str, Any]] = []
    for i, call in enumerate(calls):
        fn = call.get("function") or {}
        args = fn.get("arguments")
        arguments = args if isinstance(args, str) else json.dumps(args or {})
        id_ = call.get("id") or "call_" + uuid.uuid4().hex[:8]
        result.append({
            "index": start + i,
            "id": id_,
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": arguments},
        })
    return result


def classify(last_user_text: str, post: PostJson) -> Label:
    """Ask the CPU model to label a message as easy or hard; any failure → 'hard'."""
    body: dict[str, Any] = {
        "model": CPU_MODEL,
        "messages": [
            {"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user", "content": last_user_text},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 3},
    }
    try:
        reply = post(f"{CPU_URL}/api/chat", body, CLASSIFY_TIMEOUT_S)
        content: str = reply["message"]["content"]
        return parse_label(content)
    except Exception:
        return "hard"


# --- call_ollama ---------------------------------------------------------------


def stream_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    timeout_first_token_s: float | None,
    stream: StreamJson,
    stats: StreamStats,
    keep_alive: str | int = "60m",
    max_tokens: int = 1024,
    tools: list[dict[str, Any]] | None = None,
) -> Iterator[str]:
    """Generator that yields non-empty text pieces from an Ollama streaming endpoint.

    Records timing and token-count metadata into *stats* as the stream progresses.
    Nothing is sent to the transport until the first ``next()`` call.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": to_ollama_messages(messages),
        "stream": True,
        "think": False,
        "keep_alive": keep_alive,
        "options": {"num_predict": max_tokens},
    }
    if tools:
        body["tools"] = tools

    t0 = time.monotonic()
    first_seen = False
    final: dict[str, Any] | None = None

    try:
        for chunk in stream(f"{base_url}/api/chat", body, timeout_first_token_s):
            if "error" in chunk:
                raise BackendError("ollama-error", str(chunk["error"])[:200])
            text = (chunk.get("message") or {}).get("content") or ""
            if text:
                if not first_seen:
                    stats.first_token_s = time.monotonic() - t0
                    first_seen = True
                yield text
            calls = (chunk.get("message") or {}).get("tool_calls")
            if calls:
                stats.tool_calls.extend(openai_tool_calls(calls, start=len(stats.tool_calls)))
            if chunk.get("done"):
                final = chunk
                break
    except TimeoutError:
        raise BackendError("first-token-timeout" if not first_seen else "stalled") from None
    except BackendError:
        raise
    except (OSError, httpx.HTTPError, ValueError):
        raise BackendError("network") from None

    if final is None:
        raise BackendError("incomplete")

    stats.prompt_tokens = final.get("prompt_eval_count")
    stats.completion_tokens = final.get("eval_count")
    stats.finish_reason = final.get("done_reason")
    stats.total_s = time.monotonic() - t0


def call_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    timeout_first_token_s: float | None,
    stream: StreamJson,
    keep_alive: str | int = "60m",
    max_tokens: int = 1024,
    tools: list[dict[str, Any]] | None = None,
) -> OllamaReply:
    """Stream a chat completion from an Ollama endpoint and aggregate the reply."""
    stats = StreamStats()
    parts = list(stream_ollama(base_url, model, messages, timeout_first_token_s, stream, stats,
                               keep_alive=keep_alive, max_tokens=max_tokens, tools=tools))
    return OllamaReply("".join(parts), stats.prompt_tokens, stats.completion_tokens, stats.finish_reason,
                       stats.first_token_s, stats.total_s, tool_calls=tuple(stats.tool_calls))


# --- httpx transport implementations -------------------------------------------


def httpx_post_json(url: str, body: dict[str, Any], timeout_s: float) -> Any:
    """Non-streaming JSON POST via httpx; maps errors to TimeoutError / OSError."""
    try:
        r = httpx.post(url, json=body, timeout=timeout_s)
        r.raise_for_status()
        return r.json()
    except httpx.TimeoutException:
        raise TimeoutError() from None
    except httpx.HTTPError:
        raise OSError() from None


def httpx_stream_json(
    url: str, body: dict[str, Any], read_timeout_s: float | None
) -> Iterator[dict[str, Any]]:
    """Streaming NDJSON POST via httpx; maps errors to TimeoutError / OSError."""
    timeout = httpx.Timeout(connect=5.0, read=read_timeout_s, write=30.0, pool=5.0)
    try:
        with httpx.stream("POST", url, json=body, timeout=timeout) as r:
            if r.status_code >= 400:
                r.read()
                yield {"error": f"HTTP {r.status_code}"}
                return
            for line in r.iter_lines():
                if line:
                    yield json.loads(line)
    except httpx.TimeoutException:
        raise TimeoutError() from None
    except httpx.HTTPError:
        raise OSError() from None
