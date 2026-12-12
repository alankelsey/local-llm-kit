"""Contract tests for router.py (R4 in docs/ROUTER-SPEC.md). Fakes only: no Ollama, no OpenRouter."""

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from openrouter import Completion, ProviderError, Usage  # noqa: E402
from router import CPU_FIRST_TOKEN_S, MAX_BODY_BYTES, Router, make_server  # noqa: E402
from router_backends import BackendError, OllamaReply  # noqa: E402
from router_rules import RouterConfig  # noqa: E402

CFG = RouterConfig()


def reply(text="ok", p=7, c=3, reason="stop"):
    return OllamaReply(content=text, prompt_tokens=p, completion_tokens=c, finish_reason=reason,
                       first_token_s=0.1, total_s=0.2)


class Fakes:
    """Records every backend call; each behaviour can be swapped per test."""

    def __init__(self, label="hard", paid=False):
        self.label, self.paid = label, paid
        self.calls: list[tuple] = []
        self.logs: list[dict] = []
        self.cpu = lambda msgs, t: reply("from cpu")
        self.gpu = lambda msgs, t: reply("from gpu")
        self.paid_fn = lambda msgs, est, caller: Completion("g", "from paid", "stop", Usage(9, 4, 0.001))

    def classify(self, text):
        self.calls.append(("classify", text))
        return self.label

    def ollama(self, tier, msgs, first_token_s):
        self.calls.append((tier, first_token_s))
        return (self.cpu if tier == "cpu" else self.gpu)(msgs, first_token_s)

    def paid_ok(self, est):
        return self.paid

    def paid_call(self, msgs, est, caller):
        self.calls.append(("openrouter", caller))
        return self.paid_fn(msgs, est, caller)

    def router(self, cfg=CFG):
        return Router(cfg, self.classify, self.ollama, self.paid_ok, self.paid_call, log=self.logs.append)


def req(text="hello", source=None, **extra):
    body = {"model": "anything", "messages": [{"role": "system", "content": "be brief"},
                                              {"role": "user", "content": text}], **extra}
    if source:
        body["source"] = source
    return body


def tiers(f: Fakes) -> list:
    return [c[0] for c in f.calls if c[0] != "classify"]


# --- request validation -------------------------------------------------------

@pytest.mark.parametrize("payload", [
    None, [], "x", {}, {"messages": []}, {"messages": "hi"},
    {"messages": [{"role": "user"}]}, {"messages": [{"role": "user", "content": 5}]},
    {"messages": [{"content": "x"}]}, {"messages": ["x"]},
    {"messages": [{"role": "user", "content": "x"}], "source": "robot"},
])
def test_invalid_requests_are_400(payload):
    f = Fakes()
    status, headers, body = f.router().handle(payload)
    assert status == 400 and body["error"]["type"] == "invalid_request"
    assert f.calls == []


def test_stream_true_is_400_until_r5():
    status, _, body = Fakes().router().handle(req(stream=True))
    assert status == 400 and "stream" in body["error"]["message"]


# --- routing ------------------------------------------------------------------

def test_easy_chat_goes_to_cpu_with_openai_shape():
    f = Fakes(label="easy")
    status, headers, body = f.router().handle(req("hi"))
    assert status == 200
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    assert ("classify", "hi") in f.calls
    assert ("cpu", CPU_FIRST_TOKEN_S) in f.calls
    assert body["object"] == "chat.completion" and body["model"] == "cpu"
    assert body["id"].startswith("router-") and isinstance(body["created"], int)
    assert body["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "from cpu"},
                                "finish_reason": "stop"}]
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def test_classify_gets_the_last_user_message():
    f = Fakes()
    msgs = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": "second"}, {"role": "assistant", "content": "b"}]
    f.router().handle({"messages": msgs})
    assert ("classify", "second") in f.calls


def test_hard_idle_chat_goes_to_gpu_with_first_token_timeout():
    f = Fakes(label="hard")
    status, headers, body = f.router().handle(req())
    assert headers["X-Router-Tier"] == "gpu; reason=hard-idle"
    assert ("gpu", CFG.chat_first_token_s) in f.calls
    assert body["choices"][0]["message"]["content"] == "from gpu" and body["model"] == "gpu"


def test_coder_goes_to_gpu_without_timeout_or_classify():
    f = Fakes()
    status, headers, _ = f.router().handle(req(source="coder"))
    assert headers["X-Router-Tier"] == "gpu; reason=coder"
    assert ("gpu", None) in f.calls
    assert not any(c[0] == "classify" for c in f.calls)


def test_whole_history_is_passed_unchanged():
    seen = []
    f = Fakes(label="easy")
    f.cpu = lambda msgs, t: seen.append(msgs) or reply()
    payload = req("hi")
    f.router().handle(payload)
    assert seen == [payload["messages"]]


def test_finish_reason_and_missing_counts():
    f = Fakes(label="easy")
    f.cpu = lambda m, t: OllamaReply("x", None, None, None, None, 0.1)
    _, _, body = f.router().handle(req())
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_length_finish_reason_is_kept():
    f = Fakes(label="easy")
    f.cpu = lambda m, t: reply(reason="length")
    assert f.router().handle(req())[2]["choices"][0]["finish_reason"] == "length"


# --- gpu busy -----------------------------------------------------------------

def test_gpu_busy_while_a_gpu_request_is_in_flight():
    f = Fakes(label="hard")
    r = f.router()
    inner = {}

    def gpu(msgs, t):
        assert r.gpu_in_flight() == 1
        inner["result"] = r.handle(req("nested hard question"))
        return reply("outer")

    f.gpu = gpu
    status, headers, _ = r.handle(req(source="coder"))
    assert headers["X-Router-Tier"] == "gpu; reason=coder"
    assert inner["result"][1]["X-Router-Tier"] == "cpu; reason=hard-busy-no-paid"
    assert r.gpu_in_flight() == 0


def test_gpu_counter_released_after_failure():
    f = Fakes(label="hard")

    def boom(m, t):
        raise BackendError("network")

    f.gpu = boom
    r = f.router()
    r.handle(req(source="coder"))
    assert r.gpu_in_flight() == 0


def test_gpu_is_released_before_the_fallback_runs():
    f = Fakes(label="hard")
    r = f.router()
    seen = []

    def slow(m, t):
        raise BackendError("first-token-timeout")

    f.gpu = slow
    f.cpu = lambda m, t: seen.append(r.gpu_in_flight()) or reply()
    r.handle(req())
    assert seen == [0]


def test_hard_busy_with_paid_goes_to_openrouter():
    f = Fakes(label="hard", paid=True)
    r = f.router()
    inner = {}

    def gpu(msgs, t):
        inner["r"] = r.handle(req("hard"))
        return reply()

    f.gpu = gpu
    r.handle(req(source="coder"))
    status, headers, body = inner["r"]
    assert headers["X-Router-Tier"] == "openrouter; reason=hard-busy"
    assert ("openrouter", "chat") in f.calls
    assert body["model"] == "openrouter" and body["choices"][0]["message"]["content"] == "from paid"
    assert body["usage"] == {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}


# --- refusals -----------------------------------------------------------------

def test_too_long_without_paid_is_503():
    f = Fakes()
    status, headers, body = f.router().handle(req("x" * 4 * CFG.gpu_ctx))
    assert status == 503
    assert headers["X-Router-Tier"] == "none; reason=too-long-no-paid"
    assert body["error"]["type"] == "router_refused" and body["error"]["message"] == "too-long-no-paid"
    assert tiers(f) == []


def test_too_long_with_paid_goes_to_openrouter_as_coder_caller():
    f = Fakes(paid=True)
    _, headers, _ = f.router().handle(req("x" * 4 * CFG.gpu_ctx, source="coder"))
    assert headers["X-Router-Tier"] == "openrouter; reason=too-long"
    assert ("openrouter", "coder") in f.calls


# --- failures and fallbacks ---------------------------------------------------

def test_gpu_failure_on_chat_falls_back_to_cpu():
    f = Fakes(label="hard")

    def slow(m, t):
        raise BackendError("first-token-timeout")

    f.gpu = slow
    status, headers, body = f.router().handle(req())
    assert status == 200
    assert headers["X-Router-Tier"] == "cpu; reason=gpu-failed-cpu"
    assert tiers(f) == ["gpu", "cpu"]
    assert body["choices"][0]["message"]["content"] == "from cpu"


def test_gpu_failure_on_chat_prefers_paid():
    f = Fakes(label="hard", paid=True)

    def slow(m, t):
        raise BackendError("first-token-timeout")

    f.gpu = slow
    _, headers, _ = f.router().handle(req())
    assert headers["X-Router-Tier"] == "openrouter; reason=gpu-failed"
    assert tiers(f) == ["gpu", "openrouter"]


def test_gpu_failure_on_coder_is_502_without_cpu():
    f = Fakes()

    def boom(m, t):
        raise BackendError("network")

    f.gpu = boom
    status, headers, body = f.router().handle(req(source="coder"))
    assert status == 502
    assert headers["X-Router-Tier"] == "none; reason=gpu-failed-no-paid"
    assert tiers(f) == ["gpu"]


def test_cpu_failure_is_502():
    f = Fakes(label="easy")

    def boom(m, t):
        raise BackendError("network")

    f.cpu = boom
    status, headers, body = f.router().handle(req())
    assert status == 502
    assert headers["X-Router-Tier"] == "none; reason=cpu-failed"
    assert body["error"]["type"] == "backend_error"


def test_paid_failure_on_chat_that_fits_cpu_falls_back_to_cpu():
    f = Fakes(label="hard", paid=True)
    r = f.router()
    inner = {}

    def paid_fail(m, est, caller):
        raise ProviderError("upstream", "down", 502)

    def gpu(m, t):
        inner["r"] = r.handle(req("hard"))
        return reply()

    f.paid_fn, f.gpu = paid_fail, gpu
    r.handle(req(source="coder"))
    assert inner["r"][1]["X-Router-Tier"] == "cpu; reason=paid-failed-cpu"


def test_paid_failure_when_cpu_cannot_take_it_is_502():
    f = Fakes(paid=True)

    def paid_fail(m, est, caller):
        raise ProviderError("budget", "daily cap reached")

    f.paid_fn = paid_fail
    status, headers, _ = f.router().handle(req("x" * 4 * CFG.gpu_ctx))
    assert status == 502
    assert headers["X-Router-Tier"] == "none; reason=paid-failed-budget"


def test_cpu_fallback_failure_after_gpu_failure_is_502():
    f = Fakes(label="hard")

    def boom(m, t):
        raise BackendError("network")

    f.gpu = f.cpu = boom
    status, headers, _ = f.router().handle(req())
    assert status == 502 and headers["X-Router-Tier"] == "none; reason=cpu-failed"


# --- logging ------------------------------------------------------------------

def test_log_has_no_message_text():
    f = Fakes(label="easy")
    f.router().handle(req("my secret question"))
    assert len(f.logs) == 1
    rec = f.logs[0]
    assert {"source", "est_tokens", "label", "tier", "reason", "status", "ms"} <= set(rec)
    assert (rec["tier"], rec["reason"], rec["status"], rec["label"]) == ("cpu", "easy", 200, "easy")
    assert "secret" not in json.dumps(rec)


def test_log_on_refusal_and_bad_request():
    f = Fakes()
    r = f.router()
    r.handle(req("x" * 4 * CFG.gpu_ctx))
    r.handle({})
    assert [(x["tier"], x["status"]) for x in f.logs] == [(None, 503), (None, 400)]


# --- HTTP layer ---------------------------------------------------------------

@pytest.fixture
def server():
    f = Fakes(label="easy")
    srv = make_server(f.router(), "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _request(srv, method, path, body=None, raw=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    conn.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    out = resp.status, dict(resp.getheaders()), resp.read()
    conn.close()
    return out


def test_http_binds_localhost_only(server):
    assert server.server_address[0] == "127.0.0.1"


def test_http_chat_completion(server):
    status, headers, data = _request(server, "POST", "/v1/chat/completions", req("hi"))
    assert status == 200
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    assert headers["Content-Type"] == "application/json"
    assert json.loads(data)["choices"][0]["message"]["content"] == "from cpu"


def test_http_bad_json_is_400(server):
    status, _, data = _request(server, "POST", "/v1/chat/completions", raw=b"{nope")
    assert status == 400 and json.loads(data)["error"]["type"] == "invalid_request"


def test_http_unknown_path_is_404(server):
    assert _request(server, "POST", "/v1/other", req())[0] == 404
    assert _request(server, "GET", "/nope")[0] == 404


def test_http_body_too_large_is_413(server):
    status, _, _ = _request(server, "POST", "/v1/chat/completions", raw=b"x",
                            headers={"Content-Length": str(MAX_BODY_BYTES + 1)})
    assert status == 413


def test_http_unexpected_error_is_500():
    f = Fakes()

    def crash(m, est, caller):
        raise RuntimeError("ledger broke")

    f.paid, f.paid_fn = True, crash
    srv = make_server(f.router(), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, _, data = _request(srv, "POST", "/v1/chat/completions", req("x" * 4 * CFG.gpu_ctx))
        assert status == 500 and json.loads(data)["error"]["type"] == "internal"
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_health(server):
    status, _, data = _request(server, "GET", "/health")
    assert status == 200 and json.loads(data) == {"ok": True, "gpu_in_flight": 0}


# --- tool calls (R6b) ---------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
CALL = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Boise\"}"}}
TOOL_HISTORY = [
    {"role": "user", "content": "weather in Boise?"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
                                          "function": {"name": "get_weather", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
]


class ToolFakes(Fakes):
    """Fakes whose ollama accepts and records the tools keyword."""

    def __init__(self, label="easy", calls_back=()):
        super().__init__(label=label)
        self.seen_tools = []
        self.calls_back = tuple(calls_back)

    def ollama(self, tier, msgs, t, **kw):
        self.seen_tools.append(kw.get("tools"))
        self.calls.append((tier, t))
        return OllamaReply("" if self.calls_back else "text", 5, 2, "stop", 0.1, 0.2, tool_calls=self.calls_back)


def test_tool_history_is_valid():
    f = ToolFakes()
    status, headers, body = f.router().handle({"messages": TOOL_HISTORY, "tools": TOOLS})
    assert status == 200
    assert ("classify", "weather in Boise?") in f.calls


@pytest.mark.parametrize("payload", [
    {"messages": [{"role": "assistant"}]},
    {"messages": [{"role": "assistant", "tool_calls": []}]},
    {"messages": [{"role": "assistant", "tool_calls": "x"}]},
    {"messages": [{"role": "tool", "tool_call_id": "a"}]},
    {"messages": [{"role": "user", "content": None}]},
    {"messages": [{"role": "user", "content": "x"}], "tools": "get_weather"},
])
def test_invalid_tool_shapes_are_400(payload):
    assert ToolFakes().router().handle(payload)[0] == 400


def test_tools_are_passed_to_the_backend_only_when_present():
    f = ToolFakes()
    f.router().handle({"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS})
    f.router().handle({"messages": [{"role": "user", "content": "hi"}]})
    f.router().handle({"messages": [{"role": "user", "content": "hi"}], "tools": []})
    assert f.seen_tools == [TOOLS, None, None]


def test_tools_count_toward_the_estimate():
    f = ToolFakes()
    big = [{"type": "function", "function": {"name": "f", "description": "x" * 4000}}]
    f.router().handle({"messages": [{"role": "user", "content": "hi"}], "tools": big})
    assert f.logs[-1]["est_tokens"] >= 1000


def test_tool_call_reply_json_shape():
    f = ToolFakes(calls_back=[CALL])
    status, _, body = f.router().handle({"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS})
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"] == {"role": "assistant", "content": None, "tool_calls": [CALL]}


# --- tool calls through the paid tier ------------------------------------------

class PaidToolFakes(Fakes):
    def __init__(self, calls_back=()):
        super().__init__(label="hard", paid=True)
        self.seen_kw = []
        self.calls_back = tuple(calls_back)

    def paid_call(self, msgs, est, caller, **kw):
        self.seen_kw.append(kw)
        self.calls.append(("openrouter", caller))
        return Completion("g", "" if self.calls_back else "paid text", "tool_calls" if self.calls_back else "stop",
                          Usage(9, 4, 0.001), tool_calls=self.calls_back)

    def router(self, cfg=RouterConfig(chat_gpu=False)):
        return super().router(cfg)


def test_paid_tier_gets_tools_only_when_present():
    f = PaidToolFakes()
    f.router().handle({"messages": [{"role": "user", "content": "q"}], "tools": TOOLS})
    f.router().handle({"messages": [{"role": "user", "content": "q"}]})
    assert f.seen_kw == [{"tools": TOOLS}, {}]


def test_paid_tool_call_json_reply():
    f = PaidToolFakes(calls_back=[CALL])
    status, headers, body = f.router().handle({"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS})
    assert headers["X-Router-Tier"] == "openrouter; reason=paid"
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"] == {"role": "assistant", "content": None, "tool_calls": [CALL]}


# --- language guard: cpu chat replies in Chinese/Japanese/Korean are discarded -------------

from router import has_cjk  # noqa: E402


@pytest.mark.parametrize("text,expected", [
    ("You're welcome", False), ("", False), ("Café, naïve, 35°F", False),
    ("不客气", True), ("OK 好的", True), ("ありがとう", True), ("감사합니다", True),
])
def test_has_cjk(text, expected):
    assert has_cjk(text) is expected


class SeqFakes(Fakes):
    """cpu replies come from a list, one per call."""

    def __init__(self, cpu_texts, paid=False, label="easy"):
        super().__init__(label=label, paid=paid)
        self.cpu_texts = list(cpu_texts)
        self.cpu = lambda m, t: reply(self.cpu_texts.pop(0))


def test_guard_off_by_setting_keeps_cjk():
    f = SeqFakes(["不客气"])
    _, headers, body = f.router(RouterConfig(cjk_guard=False)).handle(req("thanks"))
    assert body["choices"][0]["message"]["content"] == "不客气"


def test_guard_retries_cpu_once_without_paid():
    f = SeqFakes(["不客气", "You're welcome"])
    status, headers, body = f.router().handle(req("thanks"))
    assert status == 200 and headers["X-Router-Tier"] == "cpu; reason=cpu-retry-language"
    assert body["choices"][0]["message"]["content"] == "You're welcome"
    assert tiers(f) == ["cpu", "cpu"]


def test_guard_fails_after_second_cjk_reply():
    f = SeqFakes(["不客气", "好的"])
    status, headers, body = f.router().handle(req("thanks"))
    assert status == 502 and headers["X-Router-Tier"] == "none; reason=wrong-language"
    assert tiers(f) == ["cpu", "cpu"]


def test_guard_prefers_paid():
    f = SeqFakes(["不客气"], paid=True)
    _, headers, body = f.router(RouterConfig(chat_gpu=False, cpu_easy_max_tokens=4000)).handle(req("thanks"))
    assert headers["X-Router-Tier"] == "openrouter; reason=cpu-wrong-language"
    assert body["choices"][0]["message"]["content"] == "from paid"
    assert tiers(f) == ["cpu", "openrouter"]


def test_guard_ignores_coder_and_english():
    f = SeqFakes(["Fine, thanks"])
    _, headers, _ = f.router().handle(req("thanks"))
    assert headers["X-Router-Tier"] == "cpu; reason=easy"
    assert tiers(f) == ["cpu"]


# --- web search turns (S2) ------------------------------------------------------------

class SearchFakes(Fakes):
    def __init__(self, paid=True, paid_error=None):
        super().__init__(label="easy", paid=paid)
        self.seen_kw, self.paid_error = [], paid_error

    def paid_call(self, msgs, est, caller, **kw):
        self.seen_kw.append(kw)
        self.calls.append(("openrouter", caller))
        if self.paid_error:
            raise self.paid_error
        return Completion("g", "The Seahawks won.", "stop", Usage(2500, 20, 0.0014))


def search_req(text="who won the super bowl", **extra):
    return {"messages": [{"role": "user", "content": text}], "web_search": True, **extra}


def test_search_turn_goes_to_paid_with_search_on():
    f = SearchFakes()
    status, headers, body = f.router().handle(search_req())
    assert status == 200 and headers["X-Router-Tier"] == "openrouter; reason=search"
    assert f.seen_kw == [{"web_search": True}]
    assert body["choices"][0]["message"]["content"] == "The Seahawks won."
    assert not any(c[0] in ("cpu", "gpu") for c in f.calls)


def test_search_without_paid_is_503():
    f = SearchFakes(paid=False)
    status, headers, body = f.router().handle(search_req())
    assert status == 503 and headers["X-Router-Tier"] == "none; reason=search-unavailable"
    assert not any(c[0] in ("cpu", "gpu", "openrouter") for c in f.calls)


def test_search_paid_failure_never_falls_back_to_cpu():
    f = SearchFakes(paid_error=ProviderError("upstream", "down", 502))
    status, headers, _ = f.router().handle(search_req())
    assert status == 502 and headers["X-Router-Tier"] == "none; reason=search-failed-upstream"
    assert not any(c[0] == "cpu" for c in f.calls)


def test_search_flag_must_be_bool():
    assert SearchFakes().router().handle(search_req(web_search="yes"))[0] == 400


def test_non_search_paid_turns_send_no_search_flag():
    f = SearchFakes()
    f.router(RouterConfig(chat_gpu=False, cpu_easy_max_tokens=1)).handle({"messages": [{"role": "user", "content": "explain tides"}]})
    assert f.seen_kw == [{}]


def test_search_turn_streams():
    f = SearchFakes()
    f.ollama_stream = None
    r = Router(CFG, f.classify, f.ollama, f.paid_ok, f.paid_call, log=f.logs.append)
    status, headers, body = r.handle_stream(search_req(stream=True))
    assert status == 200 and headers["X-Router-Tier"] == "openrouter; reason=search"
    text = b"".join(body).decode()
    assert "The Seahawks won." in text and text.rstrip().endswith("data: [DONE]")
