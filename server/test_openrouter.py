"""Contract tests for openrouter.py (R2a / W05). No network: `post` is always a fake."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from openrouter import (  # noqa: E402
    OPENROUTER_URL,
    Completion,
    ProviderError,
    Usage,
    api_key,
    build_body,
    build_headers,
    chat,
    parse_response,
)

KEY = "sk-or-v1-SECRET123"
MSGS = [{"role": "user", "content": "hi"}]


def ok_body(content="hello", finish="stop", usage=None, rid="gen-1"):
    if usage is None:
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.00042}
    return json.dumps({"id": rid, "choices": [{"message": {"role": "assistant", "content": content},
                                               "finish_reason": finish}], "usage": usage})


class FakePost:
    def __init__(self, status=200, text=None, exc=None):
        self.status, self.text, self.exc = status, ok_body() if text is None else text, exc
        self.calls = []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append((url, headers, body, timeout_s))
        if self.exc:
            raise self.exc
        return self.status, self.text


# --- api_key / headers / body -------------------------------------------------

def test_api_key_from_env_only():
    assert api_key({"OPENROUTER_API_KEY": KEY}) == KEY
    assert api_key({"OPENROUTER_API_KEY": "  "}) is None
    assert api_key({}) is None


def test_headers():
    h = build_headers(KEY)
    assert h["Authorization"] == f"Bearer {KEY}"
    assert h["Content-Type"] == "application/json"
    assert h["X-OpenRouter-Title"] == "local-llm-kit"


def test_body_without_price_cap():
    assert build_body("x/model", MSGS, 300, None) == {
        "model": "x/model", "messages": MSGS, "max_completion_tokens": 300, "stream": False}


def test_body_with_price_cap_forbids_fallback_to_pricier_providers():
    b = build_body("x/model", MSGS, 300, {"prompt": 1.0, "completion": 2.0})
    assert b["provider"] == {"max_price": {"prompt": 1.0, "completion": 2.0}}


# --- parse_response: success --------------------------------------------------

def test_parse_success():
    c = parse_response(200, ok_body())
    assert c == Completion(id="gen-1", content="hello", finish_reason="stop",
                           usage=Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.00042))
    assert c.usage.complete


def test_parse_incomplete_usage_is_kept_not_raised():
    c = parse_response(200, ok_body(usage={"prompt_tokens": 10}))
    assert c.usage == Usage(prompt_tokens=10, completion_tokens=None, cost_usd=None)
    assert not c.usage.complete
    c2 = parse_response(200, json.dumps({"id": "g", "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}))
    assert c2.usage == Usage(None, None, None)


def test_parse_null_content_becomes_empty_string():
    assert parse_response(200, ok_body(content=None, finish="length")).content == ""


# --- parse_response: failures -------------------------------------------------

@pytest.mark.parametrize("status,kind,retryable", [
    (400, "bad-request", False),
    (401, "auth", False),
    (402, "credits", False),
    (403, "forbidden", False),
    (404, "bad-request", False),
    (408, "timeout", True),
    (413, "bad-request", False),
    (429, "rate-limit", True),
    (500, "upstream", True),
    (502, "upstream", True),
    (503, "upstream", True),
    (524, "timeout", True),
    (529, "upstream", True),
])
def test_http_errors_are_classified(status, kind, retryable):
    text = json.dumps({"error": {"code": status, "message": "boom"}})
    with pytest.raises(ProviderError) as ei:
        parse_response(status, text)
    assert (ei.value.kind, ei.value.status, ei.value.retryable) == (kind, status, retryable)
    assert "boom" in str(ei.value)


def test_error_inside_http_200_top_level():
    text = json.dumps({"error": {"code": 502, "message": "provider died"}})
    with pytest.raises(ProviderError) as ei:
        parse_response(200, text)
    assert ei.value.kind == "upstream"


def test_error_inside_http_200_choice():
    text = json.dumps({"id": "g", "choices": [{"message": {"content": "part"}, "finish_reason": "error",
                                               "error": {"code": 500, "message": "mid"}}]})
    with pytest.raises(ProviderError) as ei:
        parse_response(200, text)
    assert ei.value.kind == "upstream"


def test_invalid_json():
    with pytest.raises(ProviderError) as ei:
        parse_response(200, "<html>oops")
    assert ei.value.kind == "invalid-json" and not ei.value.retryable


def test_non_json_error_page_is_classified_by_status():
    with pytest.raises(ProviderError) as ei:
        parse_response(502, "<html>Bad gateway</html>")
    assert (ei.value.kind, ei.value.retryable) == ("upstream", True)


@pytest.mark.parametrize("err", ["plain string", {"code": "weird", "message": "m"}, {"message": "no code"}])
def test_odd_error_objects_on_200_are_upstream(err):
    with pytest.raises(ProviderError) as ei:
        parse_response(200, json.dumps({"error": err}))
    assert ei.value.kind == "upstream"


def test_no_choices():
    with pytest.raises(ProviderError) as ei:
        parse_response(200, json.dumps({"id": "g", "choices": []}))
    assert ei.value.kind == "invalid-json"


# --- chat ---------------------------------------------------------------------

def test_chat_missing_key_never_posts():
    post = FakePost()
    with pytest.raises(ProviderError) as ei:
        chat(MSGS, "x/model", env={}, post=post)
    assert ei.value.kind == "no-key"
    assert post.calls == []


def test_chat_success_passes_everything_to_post():
    post = FakePost()
    c = chat(MSGS, "x/model", env={"OPENROUTER_API_KEY": KEY}, post=post, max_tokens=50, timeout_s=7.5,
             max_price={"prompt": 1.0, "completion": 2.0})
    assert c.content == "hello"
    url, headers, body, timeout_s = post.calls[0]
    assert url == OPENROUTER_URL == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert body["max_completion_tokens"] == 50 and body["provider"]["max_price"]["completion"] == 2.0
    assert timeout_s == 7.5


def test_chat_timeout():
    with pytest.raises(ProviderError) as ei:
        chat(MSGS, "m", env={"OPENROUTER_API_KEY": KEY}, post=FakePost(exc=TimeoutError("slow")))
    assert ei.value.kind == "timeout" and ei.value.retryable


def test_chat_network_error():
    with pytest.raises(ProviderError) as ei:
        chat(MSGS, "m", env={"OPENROUTER_API_KEY": KEY}, post=FakePost(exc=OSError("refused")))
    assert ei.value.kind == "network" and ei.value.retryable


@pytest.mark.parametrize("post", [
    FakePost(status=401, text=json.dumps({"error": {"code": 401, "message": f"bad key {KEY}"}})),
    FakePost(exc=OSError(f"failed with Authorization: Bearer {KEY}")),
    FakePost(exc=TimeoutError(f"slow {KEY}")),
    FakePost(status=200, text=f"not json {KEY}"),
])
def test_key_never_appears_in_errors(post):
    with pytest.raises(ProviderError) as ei:
        chat(MSGS, "m", env={"OPENROUTER_API_KEY": KEY}, post=post)
    assert KEY not in str(ei.value)
    assert KEY not in repr(ei.value)
    assert ei.value.__cause__ is None
    assert ei.value.__context__ is None or ei.value.__suppress_context__


# --- tool calls ---------------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]


def test_body_with_tools_only_when_given():
    assert "tools" not in build_body("m", MSGS, 10, None)
    assert "tools" not in build_body("m", MSGS, 10, None, tools=[])
    assert build_body("m", MSGS, 10, None, tools=TOOLS)["tools"] == TOOLS


def test_parse_tool_calls_adds_missing_index():
    calls = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
             {"index": 5, "id": "c2", "type": "function", "function": {"name": "g", "arguments": "{\"a\":1}"}}]
    text = json.dumps({"id": "g", "choices": [{"message": {"content": None, "tool_calls": calls},
                                               "finish_reason": "tool_calls"}]})
    c = parse_response(200, text)
    assert c.content == "" and c.finish_reason == "tool_calls"
    assert c.tool_calls[0]["index"] == 0 and c.tool_calls[0]["function"]["name"] == "get_weather"
    assert c.tool_calls[1]["index"] == 5


def test_parse_without_tool_calls_is_empty_tuple():
    assert parse_response(200, ok_body()).tool_calls == ()


def test_chat_sends_tools():
    post = FakePost()
    chat(MSGS, "m", env={"OPENROUTER_API_KEY": KEY}, post=post, tools=TOOLS)
    assert post.calls[0][2]["tools"] == TOOLS


# --- web search (plugin form; S0 verified live 2026-12-11) -------------------

def test_body_with_web_search_plugin():
    ws = {"engine": "parallel", "mode": "fast", "max_results": 3}
    b = build_body("m", MSGS, 10, None, web_search=ws)
    assert b["plugins"] == [{"id": "web", "engine": "parallel", "mode": "fast", "max_results": 3}]
    assert "plugins" not in build_body("m", MSGS, 10, None)
    assert "plugins" not in build_body("m", MSGS, 10, None, web_search={})


def test_chat_passes_web_search():
    post = FakePost()
    chat(MSGS, "m", env={"OPENROUTER_API_KEY": KEY}, post=post, web_search={"engine": "parallel"})
    assert post.calls[0][2]["plugins"] == [{"id": "web", "engine": "parallel"}]
