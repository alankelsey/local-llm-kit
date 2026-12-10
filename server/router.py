#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27"]
# ///
"""Local chat router on 127.0.0.1:11440: picks chat-cpu, the shared 27b or OpenRouter per turn (docs/ROUTER-SPEC.md R4)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from ledger import Ledger  # noqa: E402
from openrouter import ProviderError, httpx_post  # noqa: E402
from paid import call_paid, ledger_path, paid_config, paid_ready  # noqa: E402
from project import _settings  # noqa: E402
from router_backends import (  # noqa: E402
    CPU_MODEL, CPU_URL, GPU_MODEL, GPU_URL, BackendError, OllamaReply,
    call_ollama, classify, httpx_post_json, httpx_stream_json,
)
from router_rules import Decision, RouteInput, RouterConfig, after_gpu_failure, choose_tier, estimate_tokens  # noqa: E402

HOST = "127.0.0.1"
PORT = 11440
CPU_FIRST_TOKEN_S = 30.0
MAX_BODY_BYTES = 8 * 1024 * 1024


# --- validation -----------------------------------------------------------------


def _validate(payload: Any) -> str | None:
    """Return an error message if *payload* is invalid, else None."""
    if not isinstance(payload, dict):
        return "payload must be a JSON object"
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or len(msgs) == 0:
        return '"messages" must be a non-empty list'
    for m in msgs:
        if not isinstance(m, dict):
            return 'each message must be an object with string "role" and "content"'
        if not isinstance(m.get("role"), str):
            return 'each message must have a string "role"'
        if not isinstance(m.get("content"), str):
            return 'each message must have a string "content"'
    source = payload.get("source")
    if source is not None and source not in ("chat", "coder"):
        return '"source" must be "chat" or "coder"'
    if payload.get("stream"):
        return "stream is not supported yet"
    return None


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
    """Build the response body from an OllamaReply."""
    return _openai_body(tier, reply.content, reply.finish_reason, reply.prompt_tokens, reply.completion_tokens)


def _paid_body(c: Any) -> dict[str, Any]:
    """Build the response body from a paid (OpenRouter) Completion."""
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
    ) -> None:
        self.cfg = cfg
        self.classify = classify_fn
        self.ollama = ollama
        self.paid_ok = paid_ok
        self.paid_call = paid_call
        self.log = log
        self._lock = threading.Lock()
        self._gpu = 0

    def gpu_in_flight(self) -> int:
        """Return the number of GPU requests currently in flight."""
        with self._lock:
            return self._gpu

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

        # 2. extract fields
        source: str = payload.get("source", "chat")
        messages: list[dict[str, Any]] = payload["messages"]
        est = sum(estimate_tokens(m["content"]) for m in messages)

        # 3. classify (chat only)
        label: str | None = None
        if source == "chat":
            last_user_text = ""
            for m in reversed(messages):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    last_user_text = m["content"]
                    break
            label = self.classify(last_user_text)

        # 4. build RouteInput
        inp = RouteInput(
            source=source,
            est_tokens=est,
            label=label,
            gpu_busy=self.gpu_in_flight() > 0,
            paid_ok=self.paid_ok(est),
        )

        # 5. choose tier
        d = choose_tier(inp, self.cfg)
        if d.tier is None:
            body = {"error": {"message": d.reason, "type": "router_refused"}}
            headers = {"X-Router-Tier": f"none; reason={d.reason}"}
            self.log({
                "source": source,
                "est_tokens": est,
                "label": label,
                "tier": None,
                "reason": d.reason,
                "status": 503,
                "ms": int((time.monotonic() - t0) * 1000),
            })
            return (503, headers, body)

        # 6. run the chosen tier
        status, tier, reason, body = self._run(d, inp, messages)

        # 7. headers
        headers = {"X-Router-Tier": f"{tier or 'none'}; reason={reason}"}

        # 8. log (no message text)
        self.log({
            "source": source,
            "est_tokens": est,
            "label": label,
            "tier": tier,
            "reason": reason,
            "status": status,
            "ms": int((time.monotonic() - t0) * 1000),
        })

        return (status, headers, body)

    def _run(
        self, d: Decision, inp: RouteInput, messages: list[dict[str, Any]]
    ) -> tuple[int, str | None, str, dict[str, Any]]:
        """Execute the decision; returns (status, tier, reason, body)."""
        if d.tier == "cpu":
            try:
                reply = self.ollama("cpu", messages, CPU_FIRST_TOKEN_S)
                return (200, "cpu", d.reason, _completion_body("cpu", reply))
            except BackendError:
                return self._fail("cpu-failed")

        if d.tier == "gpu":
            with self._lock:
                self._gpu += 1
            try:
                timeout = self.cfg.chat_first_token_s if inp.source == "chat" else None
                reply = self.ollama("gpu", messages, timeout)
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
            return self._run(d2, inp, messages)

        if d.tier == "openrouter":
            try:
                c = self.paid_call(messages, inp.est_tokens, inp.source)
                return (200, "openrouter", d.reason, _paid_body(c))
            except ProviderError as e:
                if inp.source == "chat" and inp.est_tokens + self.cfg.reply_reserve <= self.cfg.cpu_ctx:
                    return self._run(Decision("cpu", "paid-failed-cpu"), inp, messages)
                return self._fail(f"paid-failed-{e.kind}")

        # Unreachable for valid decisions
        return self._fail("unknown-tier")

    def _fail(self, reason: str) -> tuple[int, None, str, dict[str, Any]]:
        """Build a 502 backend-error response."""
        body = {"error": {"message": reason, "type": "backend_error"}}
        return (502, None, reason, body)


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

            try:
                status, headers, body = router.handle(payload)
            except Exception as e:  # noqa: BLE001 - never drop the connection without a reply
                print(json.dumps({"status": 500, "error": type(e).__name__}), file=sys.stderr, flush=True)
                status, headers, body = 500, {}, {"error": {"message": "internal error", "type": "internal"}}
            self._send(status, headers, body)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


# --- real wiring (not unit-tested) ---------------------------------------------------


def build_router(env=os.environ, home=Path.home()) -> Router:  # noqa: B008
    """Wire up a Router with real backends for production use."""
    root = Path(__file__).resolve().parent.parent
    ledger = Ledger(ledger_path(env, home))

    def ollama(tier: str, messages: list[dict[str, Any]], t: float | None) -> OllamaReply:
        if tier == "cpu":
            return call_ollama(CPU_URL, CPU_MODEL, messages, t, httpx_stream_json, keep_alive=-1)
        return call_ollama(GPU_URL, GPU_MODEL, messages, t, httpx_stream_json, keep_alive="60m")

    def paid_ok(est: int) -> bool:
        return paid_ready(paid_config(_settings(root, env, home)), env, ledger, est)

    def paid_call(messages: list[dict[str, Any]], est: int, caller: str) -> Any:
        cfg = paid_config(_settings(root, env, home))
        if cfg is None:
            raise ProviderError("no-config", "openrouter is not configured")
        return call_paid(messages, cfg, ledger, env, httpx_post, est, caller)

    def log(rec: dict[str, Any]) -> None:
        print(json.dumps(rec), file=sys.stderr, flush=True)

    def _classify(text: str) -> str:
        return classify(text, httpx_post_json)

    return Router(RouterConfig(), _classify, ollama, paid_ok, paid_call, log)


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
