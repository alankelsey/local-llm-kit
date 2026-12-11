"""Contract tests for streaming in router.py (R5b in docs/ROUTER-SPEC.md). Fakes only."""

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from openrouter import Completion, ProviderError, Usage  # noqa: E402
from router import Router, make_server  # noqa: E402
from router_backends import BackendError, OllamaReply  # noqa: E402
from router_rules import RouterConfig  # noqa: E402

CFG = RouterConfig()


def gen(*pieces, prompt=5, evals=2, reason="stop", fail_after=None, fail_kind="stalled", fail_first=None):
    """Build a fake ollama_stream: (tier, messages, first_token_s, stats) -> generator of pieces."""

    def fake(tier, messages, first_token_s, stats):
        if fail_first:
            raise BackendError(fail_first)
        for i, p in enumerate(pieces):
            if fail_after is not None and i == fail_after:
                raise BackendError(fail_kind)
            yield p
        stats.prompt_tokens, stats.completion_tokens, stats.finish_reason = prompt, evals, reason

    return fake


class Fakes:
    def __init__(self, label="hard", paid=False):
        self.label, self.paid = label, paid
        self.calls: list[tuple] = []
        self.logs: list[dict] = []
        self.streams = {"cpu": gen("Hi", " there."), "gpu": gen("Deep", " answer.")}
        self.paid_fn = lambda m, est, caller: Completion("g", "paid answer", "stop", Usage(8, 3, 0.001))

    def classify(self, text):
        return self.label

    def ollama(self, tier, msgs, t):
        raise AssertionError("non-streaming backend must not be used for stream requests")

    def ollama_stream(self, tier, msgs, t, stats):
        self.calls.append((tier, t))
        return self.streams[tier](tier, msgs, t, stats)

    def paid_ok(self, est):
        return self.paid

    def paid_call(self, msgs, est, caller):
        self.calls.append(("openrouter", caller))
        return self.paid_fn(msgs, est, caller)

    def router(self):
        return Router(CFG, self.classify, self.ollama, self.paid_ok, self.paid_call, log=self.logs.append,
                      ollama_stream=self.ollama_stream)


def req(text="hello", source=None):
    body = {"messages": [{"role": "user", "content": text}], "stream": True}
    if source:
        body["source"] = source
    return body


def events(chunks) -> list:
    """Decode SSE bytes into JSON objects; the final [DONE] becomes the string "DONE"."""
    out = []
    for raw in chunks:
        text = raw.decode()
        assert text.startswith("data: ") and text.endswith("\n\n")
        payload = text[len("data: "):-2]
        out.append("DONE" if payload == "[DONE]" else json.loads(payload))
    return out


def content(evs) -> str:
    return "".join(e["choices"][0]["delta"].get("content", "") for e in evs if isinstance(e, dict) and e["choices"])


# --- handle_stream ------------------------------------------------------------

def test_stream_easy_on_cpu():
    f = Fakes(label="easy")
    status, headers, body = f.router().handle_stream(req())
    assert status == 200 and headers["X-Router-Tier"] == "cpu; reason=easy"
    evs = events(body)
    assert evs[-1] == "DONE"
    assert content(evs) == "Hi there."
    first = evs[0]
    assert first["object"] == "chat.completion.chunk" and first["model"] == "cpu"
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": "Hi"}
    assert first["choices"][0]["finish_reason"] is None
    last = evs[-2]
    assert last["choices"][0]["delta"] == {} and last["choices"][0]["finish_reason"] == "stop"
    assert last["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert len({e["id"] for e in evs[:-1]}) == 1


def test_stream_first_piece_is_fetched_before_returning():
    f = Fakes(label="hard")
    f.router().handle_stream(req())
    assert f.calls == [("gpu", CFG.chat_first_token_s)]


def test_stream_gpu_first_token_timeout_falls_back_to_cpu():
    f = Fakes(label="hard")
    f.streams["gpu"] = gen(fail_first="first-token-timeout")
    status, headers, body = f.router().handle_stream(req())
    assert status == 200 and headers["X-Router-Tier"] == "cpu; reason=gpu-failed-cpu"
    assert content(events(body)) == "Hi there."
    assert [c[0] for c in f.calls] == ["gpu", "cpu"]


def test_stream_gpu_failure_before_first_piece_inside_generator_also_falls_back():
    f = Fakes(label="hard")
    f.streams["gpu"] = gen("x", fail_after=0, fail_kind="first-token-timeout")
    _, headers, _ = f.router().handle_stream(req())
    assert headers["X-Router-Tier"] == "cpu; reason=gpu-failed-cpu"


def test_stream_gpu_counter_held_while_streaming_and_released_at_end():
    f = Fakes(label="hard")
    r = f.router()
    status, headers, body = r.handle_stream(req())
    assert r.gpu_in_flight() == 1
    list(body)
    assert r.gpu_in_flight() == 0


def test_stream_gpu_counter_released_when_client_goes_away():
    f = Fakes(label="hard")
    r = f.router()
    _, _, body = r.handle_stream(req())
    next(body)
    body.close()
    assert r.gpu_in_flight() == 0


def test_stream_gpu_counter_released_before_fallback():
    f = Fakes(label="hard")
    r = f.router()
    seen = []
    cpu = f.streams["cpu"]

    def cpu_spy(tier, m, t, stats):
        seen.append(r.gpu_in_flight())
        return cpu(tier, m, t, stats)

    f.streams["gpu"] = gen(fail_first="first-token-timeout")
    f.streams["cpu"] = cpu_spy
    _, _, body = r.handle_stream(req())
    list(body)
    assert seen == [0]


def test_stream_mid_answer_failure_ends_with_error_finish():
    f = Fakes(label="easy")
    f.streams["cpu"] = gen("one", "two", "three", fail_after=2)
    _, _, body = f.router().handle_stream(req())
    evs = events(body)
    assert content(evs) == "onetwo"
    assert evs[-2]["choices"][0]["finish_reason"] == "error"
    assert evs[-1] == "DONE"
    assert [c[0] for c in f.calls] == ["cpu"]          # one answer per turn: no second tier after text was sent
    assert f.logs[-1]["reason"] == "easy" and f.logs[-1]["error"] == "stalled"


def test_stream_empty_answer():
    f = Fakes(label="easy")
    f.streams["cpu"] = gen()
    status, _, body = f.router().handle_stream(req())
    evs = events(body)
    assert status == 200 and content(evs) == "" and evs[-1] == "DONE"
    assert evs[0]["choices"][0]["delta"]["role"] == "assistant"


def test_stream_paid_tier_sends_one_content_chunk():
    f = Fakes(label="hard", paid=True)
    f.streams["gpu"] = gen(fail_first="network")
    status, headers, body = f.router().handle_stream(req())
    assert headers["X-Router-Tier"] == "openrouter; reason=gpu-failed"
    evs = events(body)
    assert content(evs) == "paid answer"
    assert evs[-2]["usage"] == {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}


def test_stream_paid_failure_falls_back_to_cpu():
    f = Fakes(label="hard", paid=True)
    f.streams["gpu"] = gen(fail_first="network")

    def boom(m, est, caller):
        raise ProviderError("upstream", "down", 502)

    f.paid_fn = boom
    _, headers, body = f.router().handle_stream(req())
    assert headers["X-Router-Tier"] == "cpu; reason=paid-failed-cpu"
    assert content(events(body)) == "Hi there."


def test_stream_refusal_and_failure_are_json_errors():
    f = Fakes()
    status, headers, body = f.router().handle_stream(req("x" * 4 * CFG.gpu_ctx))
    assert status == 503 and body["error"]["type"] == "router_refused"
    f2 = Fakes(label="easy")
    f2.streams["cpu"] = gen(fail_first="network")
    status, headers, body = f2.router().handle_stream(req())
    assert status == 502 and headers["X-Router-Tier"] == "none; reason=cpu-failed"
    assert body["error"]["type"] == "backend_error"


def test_stream_invalid_request_is_400():
    status, _, body = Fakes().router().handle_stream({"messages": [], "stream": True})
    assert status == 400 and body["error"]["type"] == "invalid_request"


def test_stream_log_written_once_at_the_end_without_text():
    f = Fakes(label="easy")
    _, _, body = f.router().handle_stream(req("my secret"))
    assert f.logs == []
    list(body)
    assert len(f.logs) == 1
    rec = f.logs[0]
    assert (rec["tier"], rec["reason"], rec["status"], rec["stream"]) == ("cpu", "easy", 200, True)
    assert "first_token_ms" in rec and "secret" not in json.dumps(rec)


# --- HTTP ---------------------------------------------------------------------

@pytest.fixture
def server():
    f = Fakes(label="easy")
    srv = make_server(f.router(), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_http_stream(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(req()), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("Content-Type") == "text/event-stream"
    assert resp.getheader("X-Router-Tier") == "cpu; reason=easy"
    raw = resp.read().decode()
    conn.close()
    blocks = [b + "\n\n" for b in raw.split("\n\n") if b]
    evs = events([b.encode() for b in blocks])
    assert content(evs) == "Hi there." and evs[-1] == "DONE"


def test_http_non_stream_still_json(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    # the fixture's non-streaming ollama raises AssertionError -> 500, proving stream=False takes the JSON path
    assert resp.status == 500 and resp.getheader("Content-Type") == "application/json"
    assert json.loads(data)["error"]["type"] == "internal"


def test_stream_gpu_counter_released_on_unexpected_error():
    f = Fakes(label="hard")

    def crash(tier, m, t, stats):
        raise RuntimeError("bug")
        yield  # pragma: no cover

    f.streams["gpu"] = crash
    r = f.router()
    with pytest.raises(RuntimeError):
        r.handle_stream(req())
    assert r.gpu_in_flight() == 0


# --- tool calls (R6b) ---------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
CALL = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}


class ToolStreamFakes(Fakes):
    def __init__(self, label="easy", pieces=(), calls_back=()):
        super().__init__(label=label)
        self.seen_tools = []
        self.pieces, self.calls_back = pieces, list(calls_back)

    def ollama_stream(self, tier, msgs, t, stats, **kw):
        self.seen_tools.append(kw.get("tools"))
        self.calls.append((tier, t))

        def g():
            yield from self.pieces
            stats.tool_calls.extend(self.calls_back)
            stats.prompt_tokens, stats.completion_tokens, stats.finish_reason = 5, 2, "stop"

        return g()


def test_stream_tool_call_reply():
    f = ToolStreamFakes(calls_back=[CALL])
    status, headers, body = f.router().handle_stream(
        {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "stream": True})
    evs = events(body)
    assert f.seen_tools == [TOOLS]
    assert evs[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    tool_evs = [e for e in evs if isinstance(e, dict) and "tool_calls" in e["choices"][0]["delta"]]
    assert len(tool_evs) == 1 and tool_evs[0]["choices"][0]["delta"]["tool_calls"] == [CALL]
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert evs[-1] == "DONE"


def test_stream_text_then_tool_call():
    f = ToolStreamFakes(pieces=("Let me check.",), calls_back=[CALL])
    _, _, body = f.router().handle_stream({"messages": [{"role": "user", "content": "w?"}], "tools": TOOLS, "stream": True})
    evs = events(body)
    assert content(evs) == "Let me check."
    order = [("tool" if "tool_calls" in e["choices"][0]["delta"] else "text") for e in evs[:-2] if isinstance(e, dict)]
    assert order[-1] == "tool"
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_without_tools_passes_no_tools_kw():
    f = ToolStreamFakes(pieces=("hi",))
    list(f.router().handle_stream(req())[2])
    assert f.seen_tools == [None]


def test_stream_paid_tool_call():
    class F(Fakes):
        def paid_call(self, msgs, est, caller, **kw):
            self.calls.append(("openrouter", kw.get("tools")))
            return Completion("g", "", "tool_calls", Usage(9, 4, 0.001), tool_calls=(CALL,))

        def router(self):
            return Router(RouterConfig(chat_gpu=False), self.classify, self.ollama, self.paid_ok, self.paid_call,
                          log=self.logs.append, ollama_stream=self.ollama_stream)

    f = F(label="hard", paid=True)
    _, headers, body = f.router().handle_stream({"messages": [{"role": "user", "content": "w?"}], "tools": TOOLS, "stream": True})
    evs = events(body)
    assert headers["X-Router-Tier"] == "openrouter; reason=paid"
    assert f.calls == [("openrouter", TOOLS)]
    tool_evs = [e for e in evs if isinstance(e, dict) and "tool_calls" in e["choices"][0]["delta"]]
    assert tool_evs[0]["choices"][0]["delta"]["tool_calls"] == [CALL]
    assert evs[-2]["choices"][0]["finish_reason"] == "tool_calls"


# --- language guard (streaming) ----------------------------------------------------------

class GuardFakes(Fakes):
    """cpu streams come from a list of piece-lists, one per call."""

    def __init__(self, cpu_streams, paid=False, label="easy", cfg=None):
        super().__init__(label=label, paid=paid)
        self.cpu_streams = list(cpu_streams)
        self.cfg = cfg or RouterConfig()
        self.closed = []

        def cpu(tier, m, t, stats):
            pieces = self.cpu_streams.pop(0)

            def g():
                try:
                    yield from pieces
                    stats.prompt_tokens, stats.completion_tokens, stats.finish_reason = 5, 2, "stop"
                finally:
                    self.closed.append(pieces)
            return g()

        self.streams["cpu"] = cpu

    def router(self):
        return Router(self.cfg, self.classify, self.ollama, self.paid_ok, self.paid_call,
                      log=self.logs.append, ollama_stream=self.ollama_stream)


def test_stream_guard_reads_at_least_12_chars_before_checking():
    f = GuardFakes([["You", "'re", " we", "lco", "me ", "不客气"]])
    _, headers, body = f.router().handle_stream(req("thanks"))
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    evs = events(body)
    assert content(evs) == "You're welcome 不客气"     # only the first 12+ characters are judged; not cut off


def test_stream_guard_retries_cpu():
    f = GuardFakes([["不", "客气"], ["You're welcome."]])
    status, headers, body = f.router().handle_stream(req("thanks"))
    assert status == 200 and headers["X-Router-Tier"] == "cpu; reason=cpu-retry-language"
    assert content(events(body)) == "You're welcome."
    assert f.closed[0] == ["不", "客气"]


def test_stream_guard_fails_after_two_cjk_starts():
    f = GuardFakes([["不客气"], ["好的"]])
    status, headers, body = f.router().handle_stream(req("thanks"))
    assert status == 502 and body["error"]["message"] == "wrong-language"


def test_stream_guard_prefers_paid():
    f = GuardFakes([["不客气"]], paid=True, cfg=RouterConfig(chat_gpu=False, cpu_easy_max_tokens=4000))
    _, headers, body = f.router().handle_stream(req("thanks"))
    assert headers["X-Router-Tier"] == "openrouter; reason=cpu-wrong-language"
    assert content(events(body)) == "paid answer"


def test_stream_guard_short_whole_answer():
    f = GuardFakes([["Hi."]])
    _, headers, body = f.router().handle_stream(req("hello"))
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    assert content(events(body)) == "Hi."


def test_stream_guard_off():
    f = GuardFakes([["不客气"]], cfg=RouterConfig(cjk_guard=False))
    _, headers, body = f.router().handle_stream(req("thanks"))
    assert content(events(body)) == "不客气"


def test_stream_guard_error_after_first_piece_ends_with_error_finish():
    def cpu(tier, m, t, stats):
        def g():
            yield "Hello"
            raise BackendError("stalled")
        return g()

    f = GuardFakes([])
    f.streams["cpu"] = cpu
    _, headers, body = f.router().handle_stream(req("hi"))
    evs = events(body)
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    assert content(evs) == "Hello" and evs[-2]["choices"][0]["finish_reason"] == "error"
