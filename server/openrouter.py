"""OpenRouter chat-completions adapter for local-llm-kit."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_TITLE = "local-llm-kit"

Post = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]

RETRYABLE: frozenset[str] = frozenset({"timeout", "rate-limit", "upstream", "network"})


class ProviderError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None

    @property
    def complete(self) -> bool:
        return (
            self.prompt_tokens is not None
            and self.completion_tokens is not None
            and self.cost_usd is not None
        )


@dataclass(frozen=True)
class Completion:
    id: str
    content: str
    finish_reason: str | None
    usage: Usage
    tool_calls: tuple[dict[str, Any], ...] = ()


def api_key(env: Mapping[str, str]) -> str | None:
    v = env.get("OPENROUTER_API_KEY", "").strip()
    return v if v else None


def build_headers(key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-OpenRouter-Title": APP_TITLE,
    }


def build_body(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    max_price: dict[str, float] | None = None,
    tools: list[dict[str, Any]] | None = None,
    web_search: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "stream": False,
    }
    if max_price is not None:
        body["provider"] = {"max_price": max_price}
    if tools:
        body["tools"] = tools
    if web_search:
        body["plugins"] = [{"id": "web", **web_search}]
    return body


def kind_for_status(status: int) -> str:
    if status == 401:
        return "auth"
    if status == 402:
        return "credits"
    if status == 403:
        return "forbidden"
    if status in (408, 524):
        return "timeout"
    if status == 429:
        return "rate-limit"
    if status >= 500:
        return "upstream"
    return "bad-request"


def _int_or_none(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    return None


def _float_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {"message": str(v)}


def parse_response(status: int, text: str) -> Completion:
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        kind = "invalid-json" if status == 200 else kind_for_status(status)
        raise ProviderError(kind, "response is not JSON", status) from None

    # HTTP error status (non-200)
    if status != 200:
        err = _as_dict(data.get("error") or {})
        msg = str(err.get("message", ""))
        raise ProviderError(kind_for_status(status), msg, status) from None

    # Top-level "error" on 200
    top_err = data.get("error")
    if top_err is not None:
        top_err = _as_dict(top_err)
        code = _int_or_none(top_err.get("code")) or 500
        msg = str(top_err.get("message", ""))
        raise ProviderError(kind_for_status(code), msg, code) from None

    # Choices must be non-empty
    choices = data.get("choices")
    if not choices:
        raise ProviderError("invalid-json", "no choices", status) from None

    choice = choices[0]

    # Choice-level error
    ch_err = choice.get("error")
    if ch_err is not None:
        ch_err = _as_dict(ch_err)
        code = _int_or_none(ch_err.get("code")) or 500
        msg = str(ch_err.get("message", ""))
        raise ProviderError(kind_for_status(code), msg, code) from None

    # Content (null-safe)
    content = (choice.get("message") or {}).get("content") or ""

    # Tool calls
    calls = (choice.get("message") or {}).get("tool_calls") or []
    tool_calls = tuple(
        {**tc, "index": tc.get("index", i)} for i, tc in enumerate(calls) if isinstance(tc, dict)
    )

    # Usage
    u: dict[str, Any] = data.get("usage") or {}
    usage = Usage(
        prompt_tokens=_int_or_none(u.get("prompt_tokens")),
        completion_tokens=_int_or_none(u.get("completion_tokens")),
        cost_usd=_float_or_none(u.get("cost")),
    )

    return Completion(
        id=str(data.get("id", "")),
        content=content,
        finish_reason=choice.get("finish_reason"),
        usage=usage,
        tool_calls=tool_calls,
    )


def _redacted(e: ProviderError, key: str) -> ProviderError:
    full = str(e)  # "kind: message"
    prefix = f"{e.kind}: "
    msg = full[len(prefix):] if full.startswith(prefix) else full
    msg = msg.replace(key, "***")
    return ProviderError(e.kind, msg, e.status)


def chat(
    messages: list[dict[str, Any]],
    model: str,
    env: Mapping[str, str],
    post: Post,
    max_tokens: int = 1024,
    timeout_s: float = 60.0,
    max_price: dict[str, float] | None = None,
    tools: list[dict[str, Any]] | None = None,
    web_search: dict[str, Any] | None = None,
) -> Completion:
    key = api_key(env)
    if key is None:
        raise ProviderError("no-key", "OPENROUTER_API_KEY is not set")

    try:
        status, text = post(
            OPENROUTER_URL,
            build_headers(key),
            build_body(model, messages, max_tokens, max_price, tools=tools, web_search=web_search),
            timeout_s,
        )
    except TimeoutError:
        raise ProviderError("timeout", "request timed out") from None
    except OSError:
        raise ProviderError("network", "connection failed") from None

    try:
        return parse_response(status, text)
    except ProviderError as e:
        raise _redacted(e, key) from None


def httpx_post(
    url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
) -> tuple[int, str]:
    try:
        r = httpx.post(url, headers=headers, json=body, timeout=timeout_s)
        return (r.status_code, r.text)
    except httpx.TimeoutException:
        raise TimeoutError() from None
    except httpx.HTTPError:
        raise OSError() from None
