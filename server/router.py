#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27"]
# ///
"""Local chat router on 127.0.0.1:11440: picks chat-cpu, the shared 27b or OpenRouter per turn (docs/ROUTER-SPEC.md R4)."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from ledger import Ledger  # noqa: E402
from openrouter import ProviderError, httpx_post  # noqa: E402
from paid import call_paid, ledger_path, paid_config, paid_ready, search_settings  # noqa: E402
from project import _settings  # noqa: E402
from router_backends import (  # noqa: E402
    CPU_MODEL, CPU_URL, GPU_MODEL, GPU_URL, BackendError, OllamaReply,
    StreamStats, call_ollama, classify, httpx_post_json, httpx_stream_json, stream_ollama,
)
from router_rules import Decision, RouteInput, RouterConfig, after_gpu_failure, choose_tier, estimate_tokens, router_config  # noqa: E402

HOST = "127.0.0.1"
PORT = 11440
CPU_FIRST_TOKEN_S = 30.0
MAX_BODY_BYTES = 8 * 1024 * 1024

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
GUARD_MIN_CHARS = 12


def _replay(pieces: list[str], rest: Iterator[str], err: BackendError | None) -> Iterator[str]:
    """Yield pieces already read, then re-raise a pending error or continue the stream."""
    yield from pieces
    if err is not None:
        raise err
    yield from rest


def has_cjk(text: str) -> bool:
    """True when text contains Chinese, Japanese or Korean script."""
    return bool(_CJK.search(text or ""))


# --- validation -----------------------------------------------------------------


def _validate(payload: Any, allow_stream: bool = False) -> str | None:
    """Return an error message if *payload* is invalid, else None."""
    if not isinstance(payload, dict):
        return "payload must be a JSON object"
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or len(msgs) == 0:
        return '"messages" must be a non-empty list'
    for m in msgs:
        if not isinstance(m, dict):
            return 'each message must be an object with a string "role"'
        role = m.get("role")
        if not isinstance(role, str):
            return 'each message must have a string "role"'
        if role == "assistant" and "tool_calls" in m:
            tcs = m["tool_calls"]
            if not isinstance(tcs, list) or len(tcs) == 0 or not all(isinstance(tc, dict) for tc in tcs):
                return '"tool_calls" must be a non-empty list of objects'
            content = m.get("content")
            if content is not None and not isinstance(content, str):
                return 'assistant "content" with tool_calls must be null or a string'
        elif role == "tool":
            if not isinstance(m.get("content"), str):
                return 'tool message "content" must be a string'
        else:
            if not isinstance(m.get("content"), str):
                return 'message "content" must be a string'
    tools = payload.get("tools")
    if tools is not None and not isinstance(tools, list):
        return '"tools" must be a list'
    ws = payload.get("web_search")
    if ws is not None and not isinstance(ws, bool):
        return '"web_search" must be a boolean'
    source = payload.get("source")
    if source is not None and source not in ("chat", "coder"):
        return '"source" must be "chat" or "coder"'
    stream_val = payload.get("stream")
    if allow_stream:
        if stream_val is not None and not isinstance(stream_val, bool):
            return "stream must be a boolean"
    else:
        if stream_val:
            return "stream is not supported yet"
    return None


def _tools(payload: Any) -> list | None:
    """Return the tools list from payload, or None if absent/empty."""
    return payload.get("tools") or None


# --- body helpers -----------------------------------------------------------------


def _openai_body(
    tier: str,
    content: str,
    finish_reason: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat.completion response body."""
    p = prompt_tokens or 0
    c = completion_tokens or 0
    return {
        "id": "router-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": tier,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": p,
            "completion_tokens": c,
            "total_tokens": p + c,
        },
    }


def _completion_body(tier: str, reply: OllamaReply) -> dict[str, Any]:
    """Build the OpenAI-compatible completion body from a non-streaming OllamaReply."""
    tool_calls = getattr(reply, "tool_calls", ())
    if tool_calls:
        p = reply.prompt_tokens or 0
        c = reply.completion_tokens or 0
        return {
            "id": "router-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": tier,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply.content or None, "tool_calls": list(tool_calls)},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
        }
    return _openai_body(tier, reply.content, reply.finish_reason, reply.prompt_tokens, reply.completion_tokens)


def _paid_body(c: Any) -> dict[str, Any]:
    """Build the response body from a paid (OpenRouter) Completion."""
    tool_calls = getattr(c, "tool_calls", ())
    if tool_calls:
        p = c.usage.prompt_tokens or 0
        comp = c.usage.completion_tokens or 0
        return {
            "id": "router-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "openrouter",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": c.content or None, "tool_calls": list(tool_calls)},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": p, "completion_tokens": comp, "total_tokens": p + comp},
        }
    return _openai_body("openrouter", c.content, c.finish_reason, c.usage.prompt_tokens, c.usage.completion_tokens)


# --- Router -----------------------------------------------------------------------


class Router:
    """Routes chat requests to cpu / gpu / openrouter based on rules and availability."""

    def __init__(
        self,
        cfg: RouterConfig,
        classify_fn: Callable[[str], str],
        ollama: Callable[..., OllamaReply],
        paid_ok: Callable[[int], bool],
        paid_call: Callable[..., Any],
        log: Callable[[dict[str, Any]], None] = lambda rec: None,
        ollama_stream: Callable[..., Iterator[str]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.classify = classify_fn
        self.ollama = ollama
        self.paid_ok = paid_ok
        self.paid_call = paid_call
        self.log = log
        self.ollama_stream = ollama_stream
        self._lock = threading.Lock()
        self._gpu = 0

    def gpu_in_flight(self) -> int:
        """Return the number of GPU requests currently in flight."""
        with self._lock:
            return self._gpu

    def _decide(self, payload: Any) -> tuple[RouteInput, list[dict[str, Any]], Decision]:
        """Extract fields, classify, build RouteInput, and choose tier (steps 2-5)."""
        source: str = payload.get("source", "chat")
        messages: list[dict[str, Any]] = payload["messages"]
        tools = _tools(payload)
        est = sum(estimate_tokens(m.get("content") or "") for m in messages)
        if tools is not None:
            est += estimate_tokens(json.dumps(tools))

        label: str | None = None
        if source == "chat":
            last_user_text = ""
            for m in reversed(messages):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    last_user_text = m["content"]
                    break
            label = self.classify(last_user_text)

        inp = RouteInput(
            source=source,
            est_tokens=est,
            label=label,
            gpu_busy=self.gpu_in_flight() > 0,
            paid_ok=self.paid_ok(est),
        )

        d = choose_tier(inp, self.cfg)
        if payload.get("web_search") is True and inp.source == "chat":
            d = Decision("openrouter", "search") if inp.paid_ok else Decision(None, "search-unavailable")
        return (inp, messages, d)

    def handle(self, payload: Any) -> tuple[int, dict[str, str], dict[str, Any]]:
        """Process one chat-completion request; returns (status, headers, body)."""
        t0 = time.monotonic()

        # 1. validate
        err = _validate(payload)
        if err is not None:
            body: dict[str, Any] = {"error": {"message": err, "type": "invalid_request"}}
            self.log({
                "source": None,
                "est_tokens": 0,
                "label": None,
                "tier": None,
                "reason": "invalid",
                "status": 400,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (400, {}, body)

        # 2-5. decide
        inp, messages, d = self._decide(payload)
        if d.tier is None:
            body = {"error": {"message": d.reason, "type": "router_refused"}}
            headers = {"X-Router-Tier": f"none; reason={d.reason}"}
            self.log({
                "source": inp.source,
                "est_tokens": inp.est_tokens,
                "label": inp.label,
                "tier": None,
                "reason": d.reason,
                "status": 503,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (503, headers, body)

        # 6. run the chosen tier
        tools = _tools(payload)
        status, tier, reason, body = self._run(d, inp, messages, tools)

        # 7. headers
        headers = {"X-Router-Tier": f"{tier or 'none'}; reason={reason}"}

        # 8. log (no message text)
        self.log({
            "source": inp.source,
            "est_tokens": inp.est_tokens,
            "label": inp.label,
            "tier": tier,
            "reason": reason,
            "status": status,
            "ms": int((time.monotonic() - t0) * 1000),
        })

        return (status, headers, body)

    def _run(
        self, d: Decision, inp: RouteInput, messages: list[dict[str, Any]], tools: list | None = None
    ) -> tuple[int, str | None, str, dict[str, Any]]:
        """Execute the decision; returns (status, tier, reason, body)."""
        if d.tier == "cpu":
            try:
                kw = {"tools": tools} if tools else {}
                reply = self.ollama("cpu", messages, CPU_FIRST_TOKEN_S, **kw)
                if self._guarded(inp) and has_cjk(reply.content):
                    d2 = self._language_fallback(d, inp)
                    if d2.tier is None:
                        return self._fail(d2.reason)
                    return self._run(d2, inp, messages, tools)
                return (200, "cpu", d.reason, _completion_body("cpu", reply))
            except BackendError:
                return self._fail("cpu-failed")

        if d.tier == "gpu":
            with self._lock:
                self._gpu += 1
            try:
                timeout = self.cfg.chat_first_token_s if inp.source == "chat" else None
                kw = {"tools": tools} if tools else {}
                reply = self.ollama("gpu", messages, timeout, **kw)
                return (200, "gpu", d.reason, _completion_body("gpu", reply))
            except BackendError:
                pass
            finally:
                with self._lock:
                    self._gpu -= 1
            # the gpu is released before the fallback runs
            d2 = after_gpu_failure(inp, self.cfg)
            if d2.tier is None:
                return self._fail(d2.reason)
            return self._run(d2, inp, messages, tools)

        if d.tier == "openrouter":
            try:
                kw = {"tools": tools} if tools else {}
                if d.reason == "search":
                    kw["web_search"] = True
                c = self.paid_call(messages, inp.est_tokens, inp.source, **kw)
                return (200, "openrouter", d.reason, _paid_body(c))
            except ProviderError as e:
                if d.reason == "search":
                    return self._fail(f"search-failed-{e.kind}")
                if inp.source == "chat" and inp.est_tokens + self.cfg.reply_reserve <= self.cfg.cpu_ctx:
                    return self._run(Decision("cpu", "paid-failed-cpu"), inp, messages, tools)
                return self._fail(f"paid-failed-{e.kind}")

        # Unreachable for valid decisions
        return self._fail("unknown-tier")

    def _fail(self, reason: str) -> tuple[int, None, str, dict[str, Any]]:
        """Build a 502 backend-error response."""
        body = {"error": {"message": reason, "type": "backend_error"}}
        return (502, None, reason, body)

    def _language_fallback(self, d: Decision, inp: RouteInput) -> Decision:
        """Where to go after a cpu chat reply came back in CJK script."""
        if d.reason in ("cpu-retry-language", "paid-failed-cpu"):
            return Decision(None, "wrong-language")
        if inp.paid_ok:
            return Decision("openrouter", "cpu-wrong-language")
        return Decision("cpu", "cpu-retry-language")

    def _guarded(self, inp: RouteInput) -> bool:
        """True when the CJK language guard applies to this request."""
        return inp.source == "chat" and self.cfg.cjk_guard

    def handle_stream(self, payload: Any) -> tuple[int, dict[str, str], Iterator[bytes] | dict[str, Any]]:
        """Process a streaming chat-completion request; returns (status, headers, body)."""
        t0 = time.monotonic()

        # 1. validate (allow stream)
        err = _validate(payload, allow_stream=True)
        if err is not None:
            body: dict[str, Any] = {"error": {"message": err, "type": "invalid_request"}}
            self.log({
                "source": None,
                "est_tokens": 0,
                "label": None,
                "tier": None,
                "reason": "invalid",
                "status": 400,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (400, {}, body)

        # 2-5. decide
        inp, messages, d = self._decide(payload)
        if d.tier is None:
            body = {"error": {"message": d.reason, "type": "router_refused"}}
            headers = {"X-Router-Tier": f"none; reason={d.reason}"}
            self.log({
                "source": inp.source,
                "est_tokens": inp.est_tokens,
                "label": inp.label,
                "tier": None,
                "reason": d.reason,
                "status": 503,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (503, headers, body)

        # 6. open stream
        tools = _tools(payload)
        status, tier, reason, result = self._open_stream(d, inp, messages, tools)
        if status != 200:
            headers = {"X-Router-Tier": f"none; reason={reason}"}
            self.log({
                "source": inp.source,
                "est_tokens": inp.est_tokens,
                "label": inp.label,
                "tier": None,
                "reason": reason,
                "status": 502,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (502, headers, result)

        # 7. SSE stream
        first, rest, stats, release = result
        label = inp.label
        return (200, {"X-Router-Tier": f"{tier}; reason={reason}"}, self._sse(tier, reason, inp, label, t0, first, rest, stats, release))

    def _open_stream(
        self, d: Decision, inp: RouteInput, messages: list[dict[str, Any]], tools: list | None = None
    ) -> tuple[int, str | None, str, tuple[Any, Iterator[str], StreamStats, Callable[[], None]]]:
        """Open a stream for the chosen tier; returns (status, tier, reason, result_tuple)."""
        if d.tier == "cpu":
            stats = StreamStats()
            kw = {"tools": tools} if tools else {}
            try:
                it = self.ollama_stream("cpu", messages, CPU_FIRST_TOKEN_S, stats, **kw)
            except BackendError:
                return self._fail("cpu-failed")

            # Read until the guard has enough text to judge (or the answer ends / fails).
            buf: list[str] = []
            err: BackendError | None = None
            try:
                for piece in it:
                    buf.append(piece)
                    if not self._guarded(inp) or sum(len(p) for p in buf) >= GUARD_MIN_CHARS:
                        break
            except BackendError as e:
                err = e
            if not buf and err is not None:
                return self._fail("cpu-failed")

            if self._guarded(inp) and has_cjk("".join(buf)):
                it.close()  # stop the cpu generation; nothing has been sent yet
                d2 = self._language_fallback(d, inp)
                if d2.tier is None:
                    return self._fail(d2.reason)
                return self._open_stream(d2, inp, messages, tools)

            first = buf[0] if buf else None
            it = _replay(buf[1:], it, err)

            def _noop_cpu() -> None:
                pass

            return (200, "cpu", d.reason, (first, it, stats, _noop_cpu))

        if d.tier == "gpu":
            with self._lock:
                self._gpu += 1
            try:
                timeout = self.cfg.chat_first_token_s if inp.source == "chat" else None
                stats = StreamStats()
                kw = {"tools": tools} if tools else {}
                it = self.ollama_stream("gpu", messages, timeout, stats, **kw)
                first = next(it, None)
            except BaseException as e:
                with self._lock:
                    self._gpu -= 1
                if not isinstance(e, BackendError):
                    raise
                d2 = after_gpu_failure(inp, self.cfg)
                if d2.tier is None:
                    return self._fail(d2.reason)
                return self._open_stream(d2, inp, messages, tools)

            done = [False]

            def _release() -> None:
                if not done[0]:
                    done[0] = True
                    with self._lock:
                        self._gpu -= 1

            return (200, "gpu", d.reason, (first, it, stats, _release))

        if d.tier == "openrouter":
            try:
                kw = {"tools": tools} if tools else {}
                if d.reason == "search":
                    kw["web_search"] = True
                c = self.paid_call(messages, inp.est_tokens, inp.source, **kw)
            except ProviderError as e:
                if d.reason == "search":
                    return self._fail(f"search-failed-{e.kind}")
                if inp.source == "chat" and inp.est_tokens + self.cfg.reply_reserve <= self.cfg.cpu_ctx:
                    return self._open_stream(Decision("cpu", "paid-failed-cpu"), inp, messages, tools)
                return self._fail(f"paid-failed-{e.kind}")

            stats = StreamStats(
                prompt_tokens=c.usage.prompt_tokens,
                completion_tokens=c.usage.completion_tokens,
                finish_reason=c.finish_reason,
            )
            stats.tool_calls.extend(getattr(c, "tool_calls", ()))

            def _noop_or() -> None:
                pass

            return (200, "openrouter", d.reason, (c.content, iter(()), stats, _noop_or))

        return self._fail("unknown-tier")

    def _sse(
        self,
        tier: str,
        reason: str,
        inp: RouteInput,
        label: str | None,
        t0: float,
        first: str | None,
        rest: Iterator[str],
        stats: StreamStats,
        release: Callable[[], None],
    ) -> Iterator[bytes]:
        """Yield SSE-encoded chunks for a streaming response."""
        cid = "router-" + uuid.uuid4().hex
        created = int(time.time())

        def event(delta: dict[str, Any], finish: str | None = None, usage: dict[str, Any] | None = None) -> bytes:
            obj: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": tier,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage is not None:
                obj["usage"] = usage
            return f"data: {json.dumps(obj)}\n\n".encode()

        first_ms: int | None = None
        error: str | None = None
        try:
            first_ms = int((time.monotonic() - t0) * 1000)
            yield event({"role": "assistant", "content": first or ""})
            try:
                for piece in rest:
                    yield event({"content": piece})
            except BackendError as e:
                error = e.kind
            if not error and stats.tool_calls:
                yield event({"tool_calls": list(stats.tool_calls)})
                finish = "tool_calls"
            else:
                finish = "error" if error else (stats.finish_reason or "stop")
            p, c = stats.prompt_tokens or 0, stats.completion_tokens or 0
            yield event({}, finish, {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c})
            yield b"data: [DONE]\n\n"
        finally:
            release()
            self.log({
                "source": inp.source,
                "est_tokens": inp.est_tokens,
                "label": label,
                "tier": tier,
                "reason": reason,
                "status": 200,
                "stream": True,
                "first_token_ms": first_ms,
                "error": error,
                "ms": int((time.monotonic() - t0) * 1000),
            })


# --- HTTP server -------------------------------------------------------------------


def make_server(router: Router, host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer that dispatches to *router*."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send(self, status: int, headers: dict[str, str], body_dict: dict[str, Any]) -> None:
            data = json.dumps(body_dict).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: A003
            if self.path == "/health":
                self._send(200, {}, {"ok": True, "gpu_in_flight": router.gpu_in_flight()})
            else:
                self._send(404, {}, {"error": {"message": "not found", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: A003
            if self.path != "/v1/chat/completions":
                self._send(404, {}, {"error": {"message": "not found", "type": "not_found"}})
                return

            try:
                length = int(self.headers.get("Content-Length") or 0)
            except (ValueError, TypeError):
                self.close_connection = True
                self._send(400, {}, {"error": {"message": "invalid Content-Length", "type": "invalid_request"}})
                return

            if length > MAX_BODY_BYTES:
                self.close_connection = True
                self._send(413, {}, {"error": {"message": "body too large", "type": "invalid_request"}})
                return

            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                self._send(400, {}, {"error": {"message": "body is not JSON", "type": "invalid_request"}})
                return

            if isinstance(payload, dict) and payload.get("stream") is True:
                self._stream(payload)
            else:
                try:
                    status, headers, body = router.handle(payload)
                except Exception as e:  # noqa: BLE001 - never drop the connection without a reply
                    print(json.dumps({"status": 500, "error": type(e).__name__}), file=sys.stderr, flush=True)
                    status, headers, body = 500, {}, {"error": {"message": "internal error", "type": "internal"}}
                self._send(status, headers, body)

        def _stream(self, payload: Any) -> None:
            """Handle a streaming SSE response."""
            try:
                status, headers, body = router.handle_stream(payload)
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"status": 500, "error": type(e).__name__}), file=sys.stderr, flush=True)
                self._send(500, {}, {"error": {"message": "internal error", "type": "internal"}})
                return

            if isinstance(body, dict):
                self._send(status, headers, body)
                return

            # SSE stream: no Content-Length, close after done
            self.close_connection = True
            try:
                # start the generator before anything can fail, so close() always runs its cleanup
                first_chunk = next(body)  # type: ignore[arg-type]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(first_chunk)
                self.wfile.flush()
                for chunk in body:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                body.close()  # type: ignore[union-attr]

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


# --- real wiring (not unit-tested) ---------------------------------------------------


def build_router(env=os.environ, home=Path.home()) -> Router:  # noqa: B008
    """Wire up a Router with real backends for production use."""
    root = Path(__file__).resolve().parent.parent
    ledger = Ledger(ledger_path(env, home))

    def ollama(tier: str, messages: list[dict[str, Any]], t: float | None, **kw) -> OllamaReply:
        tools = kw.get("tools")
        if tier == "cpu":
            return call_ollama(CPU_URL, CPU_MODEL, messages, t, httpx_stream_json, keep_alive=-1, tools=tools)
        return call_ollama(GPU_URL, GPU_MODEL, messages, t, httpx_stream_json, keep_alive="60m", tools=tools)

    def paid_ok(est: int) -> bool:
        return paid_ready(paid_config(_settings(root, env, home)), env, ledger, est)

    def paid_call(messages: list[dict[str, Any]], est: int, caller: str, **kw) -> Any:
        cfg = paid_config(_settings(root, env, home))
        if cfg is None:
            raise ProviderError("no-config", "openrouter is not configured")
        ws = None
        if kw.get("web_search"):
            ws = search_settings(_settings(root, env, home))
            if ws is None:
                raise ProviderError("no-search", "web search is off in settings")
        return call_paid(messages, cfg, ledger, env, httpx_post, est, caller, tools=kw.get("tools"), web_search=ws)

    def log(rec: dict[str, Any]) -> None:
        print(json.dumps(rec), file=sys.stderr, flush=True)

    def _classify(text: str) -> str:
        return classify(text, httpx_post_json)

    def ollama_stream(tier: str, messages: list[dict[str, Any]], t: float | None, stats: StreamStats, **kw) -> Iterator[str]:
        tools = kw.get("tools")
        if tier == "cpu":
            return stream_ollama(CPU_URL, CPU_MODEL, messages, t, httpx_stream_json, stats, keep_alive=-1, tools=tools)
        return stream_ollama(GPU_URL, GPU_MODEL, messages, t, httpx_stream_json, stats, keep_alive="60m", tools=tools)

    return Router(router_config(_settings(root, env, home)), _classify, ollama, paid_ok, paid_call, log, ollama_stream=ollama_stream)


def main() -> None:
    """Entry point: start the router HTTP server."""
    port = int(os.environ.get("ROUTER_PORT", PORT))
    srv = make_server(build_router(), HOST, port)
    print(f"router listening on http://{HOST}:{port}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
