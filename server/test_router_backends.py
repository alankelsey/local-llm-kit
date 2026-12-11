"""Contract tests for router_backends.py (R3a in docs/ROUTER-SPEC.md). No network: transports are fakes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from router_backends import (  # noqa: E402
    CLASSIFY_SYSTEM,
    CPU_MODEL,
    CPU_URL,
    GPU_MODEL,
    GPU_URL,
    BackendError,
    OllamaReply,
    call_ollama,
    classify,
)

MSGS = [{"role": "user", "content": "what is 2+2"}]


class FakePost:
    """Non-streaming JSON transport: (url, body, timeout_s) -> dict."""

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def __call__(self, url, body, timeout_s):
        self.calls.append((url, body, timeout_s))
        if self.exc:
            raise self.exc
        return self.reply


class FakeStream:
    """Streaming transport: (url, body, read_timeout_s) -> iterator of NDJSON dicts."""

    def __init__(self, chunks=(), exc=None, exc_after=None):
        self.chunks, self.exc, self.exc_after, self.calls = list(chunks), exc, exc_after, []

    def __call__(self, url, body, read_timeout_s):
        self.calls.append((url, body, read_timeout_s))
        return self._gen()

    def _gen(self):
        for i, c in enumerate(self.chunks):
            if self.exc_after is not None and i == self.exc_after:
                raise self.exc
            yield c
        if self.exc and (self.exc_after is None or self.exc_after >= len(self.chunks)):
            raise self.exc


def chunks(*parts, prompt=12, evals=3, reason="stop"):
    out = [{"message": {"role": "assistant", "content": p}, "done": False} for p in parts]
    out.append({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason,
                "prompt_eval_count": prompt, "eval_count": evals})
    return out


# --- constants ----------------------------------------------------------------

def test_endpoints_and_models():
    assert (CPU_URL, CPU_MODEL) == ("http://127.0.0.1:11436", "chat-cpu")
    assert (GPU_URL, GPU_MODEL) == ("http://127.0.0.1:11434", "qwen27-shared")
    assert CLASSIFY_SYSTEM.startswith("Classify the user's message for a home voice assistant.")
    assert "one word: easy or hard" in CLASSIFY_SYSTEM


# --- classify -----------------------------------------------------------------

def test_classify_request_shape():
    post = FakePost({"message": {"content": "easy"}})
    assert classify("hi there", post) == "easy"
    url, body, timeout_s = post.calls[0]
    assert url == "http://127.0.0.1:11436/api/chat"
    assert body["model"] == "chat-cpu"
    assert body["messages"] == [{"role": "system", "content": CLASSIFY_SYSTEM}, {"role": "user", "content": "hi there"}]
    assert body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0, "num_predict": 3}
    assert "num_ctx" not in body["options"]
    assert 0 < timeout_s <= 10


@pytest.mark.parametrize("reply,label", [
    ({"message": {"content": "Hard."}}, "hard"),
    ({"message": {"content": "easy or hard"}}, "hard"),
    ({"message": {"content": ""}}, "hard"),
    ({}, "hard"),
    (None, "hard"),
])
def test_classify_parses_or_defaults_to_hard(reply, label):
    assert classify("x", FakePost(reply)) == label


@pytest.mark.parametrize("exc", [TimeoutError(), OSError("refused"), ValueError("bad json"), KeyError("x")])
def test_classify_any_error_is_hard(exc):
    assert classify("x", FakePost(exc=exc)) == "hard"


# --- call_ollama --------------------------------------------------------------

def test_call_ollama_joins_stream_and_reports_counts():
    stream = FakeStream(chunks("Four", ".", prompt=20, evals=2))
    r = call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream, keep_alive="60m")
    assert isinstance(r, OllamaReply)
    assert (r.content, r.prompt_tokens, r.completion_tokens, r.finish_reason) == ("Four.", 20, 2, "stop")
    assert r.first_token_s is not None and r.first_token_s >= 0 and r.total_s >= r.first_token_s


def test_call_ollama_request_shape_has_no_num_ctx():
    stream = FakeStream(chunks("a"))
    call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream, keep_alive="60m", max_tokens=200)
    url, body, read_timeout_s = stream.calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["model"] == "qwen27-shared" and body["messages"] == MSGS
    assert body["stream"] is True and body["think"] is False
    assert body["keep_alive"] == "60m"
    assert body["options"] == {"num_predict": 200}
    assert read_timeout_s == 8.0


def test_call_ollama_keep_alive_forever_for_cpu():
    stream = FakeStream(chunks("a"))
    call_ollama(CPU_URL, CPU_MODEL, MSGS, 30.0, stream, keep_alive=-1)
    assert stream.calls[0][1]["keep_alive"] == -1


def test_call_ollama_no_first_token_timeout_means_none():
    stream = FakeStream(chunks("a"))
    call_ollama(GPU_URL, GPU_MODEL, MSGS, None, stream)
    assert stream.calls[0][2] is None


def test_call_ollama_first_token_timeout():
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(chunks("a"), exc=TimeoutError(), exc_after=0))
    assert ei.value.kind == "first-token-timeout"


def test_call_ollama_timeout_after_first_token_is_a_stall():
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(chunks("a", "b"), exc=TimeoutError(), exc_after=1))
    assert ei.value.kind == "stalled"


def test_call_ollama_network_error():
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(exc=OSError("refused"), exc_after=0))
    assert ei.value.kind == "network"


def test_call_ollama_empty_stream_is_incomplete():
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream([]))
    assert ei.value.kind == "incomplete"


def test_call_ollama_error_line():
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream([{"error": "model not found"}]))
    assert ei.value.kind == "ollama-error" and "model not found" in str(ei.value)


def test_call_ollama_stream_ends_without_done():
    stream = FakeStream([{"message": {"content": "half"}, "done": False}])
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream)
    assert ei.value.kind == "incomplete"


def test_call_ollama_empty_content_chunks_do_not_count_as_first_token():
    # a leading chunk with empty content (e.g. a thinking placeholder) then a timeout: still first-token-timeout
    stream = FakeStream([{"message": {"content": ""}, "done": False}, *chunks("a")], exc=TimeoutError(), exc_after=1)
    with pytest.raises(BackendError) as ei:
        call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream)
    assert ei.value.kind == "first-token-timeout"


def test_call_ollama_errors_never_contain_message_text():
    secret = "my private question"
    msgs = [{"role": "user", "content": secret}]
    for stream in (FakeStream(exc=OSError(secret), exc_after=0), FakeStream(exc=TimeoutError(secret), exc_after=0)):
        with pytest.raises(BackendError) as ei:
            call_ollama(GPU_URL, GPU_MODEL, msgs, 8.0, stream)
        assert secret not in str(ei.value)


# --- stream_ollama (R5a) ------------------------------------------------------

from router_backends import StreamStats, stream_ollama  # noqa: E402


def test_stream_ollama_is_lazy_and_yields_pieces():
    stream = FakeStream(chunks("Hel", "lo", prompt=9, evals=2))
    stats = StreamStats()
    it = stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream, stats, keep_alive="60m", max_tokens=50)
    assert stream.calls == []                      # nothing sent until the first next()
    assert next(it) == "Hel"
    assert stats.finish_reason is None and stats.completion_tokens is None
    assert list(it) == ["lo"]
    assert (stats.prompt_tokens, stats.completion_tokens, stats.finish_reason) == (9, 2, "stop")
    assert stats.first_token_s is not None and stats.total_s >= stats.first_token_s
    url, body, t = stream.calls[0]
    assert body["stream"] is True and body["options"] == {"num_predict": 50} and t == 8.0


def test_stream_ollama_skips_empty_pieces():
    stream = FakeStream([{"message": {"content": ""}, "done": False}, *chunks("a", "", "b")])
    assert list(stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream, StreamStats())) == ["a", "b"]


def test_stream_ollama_first_token_timeout_on_first_next():
    it = stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(exc=TimeoutError(), exc_after=0), StreamStats())
    with pytest.raises(BackendError) as ei:
        next(it)
    assert ei.value.kind == "first-token-timeout"


def test_stream_ollama_stall_after_first_piece():
    it = stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0,
                       FakeStream(chunks("a", "b"), exc=TimeoutError(), exc_after=1), StreamStats())
    assert next(it) == "a"
    with pytest.raises(BackendError) as ei:
        next(it)
    assert ei.value.kind == "stalled"


def test_stream_ollama_incomplete_and_error_line():
    with pytest.raises(BackendError) as ei:
        list(stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream([{"message": {"content": "x"}}]), StreamStats()))
    assert ei.value.kind == "incomplete"
    with pytest.raises(BackendError) as ei:
        list(stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream([{"error": "boom"}]), StreamStats()))
    assert ei.value.kind == "ollama-error"


# --- tool calls (R6a) ---------------------------------------------------------

from router_backends import openai_tool_calls, to_ollama_messages  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}]
OAI_HISTORY = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "weather in Boise?"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
                                          "function": {"name": "get_weather", "arguments": "{\"location\": \"Boise\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 41F"},
]


def test_to_ollama_messages_plain_messages_unchanged():
    assert to_ollama_messages(MSGS) == MSGS
    assert to_ollama_messages([{"role": "assistant", "content": None}]) == [{"role": "assistant", "content": ""}]


def test_to_ollama_messages_converts_tool_history():
    assert to_ollama_messages(OAI_HISTORY) == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "weather in Boise?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"location": "Boise"}}}]},
        {"role": "tool", "content": "Sunny, 41F", "tool_name": "get_weather"},
    ]


def test_to_ollama_messages_bad_arguments_and_unknown_tool_id():
    msgs = [{"role": "assistant", "content": "x", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{oops"}}]},
            {"role": "tool", "tool_call_id": "zzz", "content": "r"}]
    assert to_ollama_messages(msgs) == [
        {"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
        {"role": "tool", "content": "r"},
    ]


def test_to_ollama_messages_does_not_mutate_input():
    import copy
    before = copy.deepcopy(OAI_HISTORY)
    to_ollama_messages(OAI_HISTORY)
    assert OAI_HISTORY == before


def test_openai_tool_calls():
    calls = [{"id": "call_x", "function": {"index": 0, "name": "get_weather", "arguments": {"location": "Boise"}}},
             {"function": {"name": "g", "arguments": "{\"a\": 1}"}}]
    out = openai_tool_calls(calls, start=2)
    assert out[0] == {"index": 2, "id": "call_x", "type": "function",
                      "function": {"name": "get_weather", "arguments": "{\"location\": \"Boise\"}"}}
    assert out[1]["index"] == 3 and out[1]["id"].startswith("call_") and out[1]["function"]["arguments"] == "{\"a\": 1}"


def tool_chunks():
    return [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_9", "function": {"index": 0, "name": "get_weather", "arguments": {"location": "Boise"}}}]},
             "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
             "prompt_eval_count": 50, "eval_count": 12}]


def test_stream_ollama_sends_tools_and_converted_messages():
    stream = FakeStream(tool_chunks())
    stats = StreamStats()
    pieces = list(stream_ollama(GPU_URL, GPU_MODEL, OAI_HISTORY, 8.0, stream, stats, tools=TOOLS))
    body = stream.calls[0][1]
    assert body["tools"] == TOOLS
    assert body["messages"] == to_ollama_messages(OAI_HISTORY)
    assert pieces == []
    assert stats.tool_calls == [{"index": 0, "id": "call_9", "type": "function",
                                 "function": {"name": "get_weather", "arguments": "{\"location\": \"Boise\"}"}}]
    assert (stats.prompt_tokens, stats.completion_tokens) == (50, 12)


def test_stream_ollama_without_tools_sends_no_tools_key():
    stream = FakeStream(chunks("a"))
    list(stream_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, stream, StreamStats()))
    assert "tools" not in stream.calls[0][1]
    assert StreamStats().tool_calls == []


def test_call_ollama_returns_tool_calls():
    r = call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(tool_chunks()), tools=TOOLS)
    assert r.content == "" and r.tool_calls[0]["function"]["name"] == "get_weather"
    assert call_ollama(GPU_URL, GPU_MODEL, MSGS, 8.0, FakeStream(chunks("a"))).tool_calls == ()
