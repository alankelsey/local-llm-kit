"""Contract tests for paid.py (R3b): OpenRouter calls wrapped in the spending ledger. No network."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ledger import Ledger  # noqa: E402
from openrouter import ProviderError  # noqa: E402
from paid import (  # noqa: E402
    MIN_RESERVE_USD,
    PaidConfig,
    call_paid,
    ledger_path,
    paid_config,
    paid_ready,
    reserve_amount,
)

KEY_ENV = {"OPENROUTER_API_KEY": "sk-or-test"}
MSGS = [{"role": "user", "content": "explain tides"}]
NOON = datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)
CFG = PaidConfig(model="x/model", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=1000, timeout_s=30.0)


def led(tmp_path, cap=5.0):
    return Ledger(tmp_path / "ledger.sqlite", cap_usd=cap, now=lambda: NOON)


def ok_text(cost=0.0004):
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    if cost is not None:
        usage["cost"] = cost
    return json.dumps({"id": "g", "choices": [{"message": {"content": "tides!"}, "finish_reason": "stop"}],
                       "usage": usage})


class FakePost:
    def __init__(self, status=200, text=None, exc=None):
        self.status, self.text, self.exc, self.calls = status, ok_text() if text is None else text, exc, []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append((url, headers, body, timeout_s))
        if self.exc:
            raise self.exc
        return self.status, self.text


# --- paid_config --------------------------------------------------------------

def test_paid_config_unset_or_incomplete_is_none():
    assert paid_config({}) is None
    assert paid_config({"openrouter": {}}) is None
    assert paid_config({"openrouter": {"model": "", "prompt_per_m": 1, "completion_per_m": 2}}) is None
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": 1}}) is None
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": "1", "completion_per_m": 2}}) is None
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": -1, "completion_per_m": 2}}) is None
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": True, "completion_per_m": 2}}) is None
    assert paid_config({"openrouter": "x/model"}) is None


def test_paid_config_full_and_defaults():
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": 1, "completion_per_m": 2.5}}) == \
        PaidConfig(model="m", prompt_per_m=1.0, completion_per_m=2.5, max_tokens=1024, timeout_s=60.0)
    assert paid_config({"openrouter": {"model": "m", "prompt_per_m": 0, "completion_per_m": 0,
                                       "max_tokens": 200, "timeout_s": 15}}) == \
        PaidConfig(model="m", prompt_per_m=0.0, completion_per_m=0.0, max_tokens=200, timeout_s=15.0)


def test_paid_config_ignores_bad_optional_values():
    c = paid_config({"openrouter": {"model": "m", "prompt_per_m": 1, "completion_per_m": 2,
                                    "max_tokens": 0, "timeout_s": "x"}})
    assert (c.max_tokens, c.timeout_s) == (1024, 60.0)


# --- ledger_path --------------------------------------------------------------

def test_ledger_path(tmp_path):
    assert ledger_path({}, tmp_path) == tmp_path / ".local" / "share" / "local-llm" / "ledger.sqlite"
    assert ledger_path({"XDG_DATA_HOME": "/d"}, tmp_path) == Path("/d/local-llm/ledger.sqlite")
    assert ledger_path({"LOCAL_LLM_LEDGER": "/x/l.sqlite", "XDG_DATA_HOME": "/d"}, tmp_path) == Path("/x/l.sqlite")


# --- reserve_amount -----------------------------------------------------------

def test_reserve_amount_pads_prompt_estimate_by_half():
    # 1000 est tokens * 1.5 = 1500 prompt tokens at $1/M + 1000 max tokens at $2/M
    assert reserve_amount(CFG, 1000) == pytest.approx(0.0015 + 0.002)


def test_reserve_amount_has_a_floor_for_free_models():
    free = PaidConfig(model="m", prompt_per_m=0.0, completion_per_m=0.0)
    assert reserve_amount(free, 1000) == MIN_RESERVE_USD > 0


# --- paid_ready ---------------------------------------------------------------

def test_paid_ready(tmp_path):
    assert paid_ready(CFG, KEY_ENV, led(tmp_path), 1000)
    assert not paid_ready(None, KEY_ENV, led(tmp_path), 1000)
    assert not paid_ready(CFG, {}, led(tmp_path), 1000)
    tiny = led(tmp_path / "t", cap=0.001)
    assert not paid_ready(CFG, KEY_ENV, tiny, 1000)


def test_paid_ready_does_not_reserve(tmp_path):
    ledger = led(tmp_path)
    paid_ready(CFG, KEY_ENV, ledger, 1000)
    assert ledger.spent_today() == 0.0


# --- call_paid ----------------------------------------------------------------

def test_call_paid_success_settles_actual_cost(tmp_path):
    ledger, post = led(tmp_path), FakePost()
    c = call_paid(MSGS, CFG, ledger, KEY_ENV, post, est_tokens=1000, caller="chat")
    assert c.content == "tides!"
    assert ledger.spent_today() == pytest.approx(0.0004)
    _, _, body, timeout_s = post.calls[0]
    assert body["model"] == "x/model" and body["max_completion_tokens"] == 1000
    assert body["provider"] == {"max_price": {"prompt": 1.0, "completion": 2.0}}
    assert timeout_s == 30.0


def test_call_paid_unknown_cost_keeps_reservation(tmp_path):
    ledger = led(tmp_path)
    call_paid(MSGS, CFG, ledger, KEY_ENV, FakePost(text=ok_text(cost=None)), est_tokens=1000, caller="chat")
    assert ledger.spent_today() == pytest.approx(reserve_amount(CFG, 1000))


def test_call_paid_over_budget_never_posts(tmp_path):
    ledger, post = led(tmp_path, cap=0.001), FakePost()
    with pytest.raises(ProviderError) as ei:
        call_paid(MSGS, CFG, ledger, KEY_ENV, post, est_tokens=1000, caller="chat")
    assert ei.value.kind == "budget" and not ei.value.retryable
    assert post.calls == []


@pytest.mark.parametrize("status", [400, 401, 402, 403, 429])
def test_call_paid_rejected_before_inference_costs_nothing(tmp_path, status):
    ledger = led(tmp_path)
    post = FakePost(status=status, text=json.dumps({"error": {"code": status, "message": "no"}}))
    with pytest.raises(ProviderError):
        call_paid(MSGS, CFG, ledger, KEY_ENV, post, est_tokens=1000, caller="chat")
    assert ledger.spent_today() == 0.0


@pytest.mark.parametrize("post", [
    FakePost(exc=TimeoutError()),
    FakePost(exc=OSError()),
    FakePost(status=502, text="<html>"),
    FakePost(status=200, text="not json"),
])
def test_call_paid_uncertain_failure_keeps_reservation(tmp_path, post):
    ledger = led(tmp_path)
    with pytest.raises(ProviderError):
        call_paid(MSGS, CFG, ledger, KEY_ENV, post, est_tokens=1000, caller="chat")
    assert ledger.spent_today() == pytest.approx(reserve_amount(CFG, 1000))


def test_call_paid_missing_key_costs_nothing(tmp_path):
    ledger = led(tmp_path)
    with pytest.raises(ProviderError) as ei:
        call_paid(MSGS, CFG, ledger, {}, FakePost(), est_tokens=1000, caller="chat")
    assert ei.value.kind == "no-key"
    assert ledger.spent_today() == 0.0


def test_call_paid_unexpected_exception_keeps_reservation(tmp_path):
    ledger = led(tmp_path)
    with pytest.raises(RuntimeError):
        call_paid(MSGS, CFG, ledger, KEY_ENV, FakePost(exc=RuntimeError("bug")), est_tokens=1000, caller="chat")
    assert ledger.spent_today() == pytest.approx(reserve_amount(CFG, 1000))


def test_call_paid_passes_tools(tmp_path):
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    post = FakePost()
    call_paid(MSGS, CFG, led(tmp_path), KEY_ENV, post, est_tokens=10, caller="chat", tools=tools)
    assert post.calls[0][2]["tools"] == tools
    post2 = FakePost()
    call_paid(MSGS, CFG, led(tmp_path / "b"), KEY_ENV, post2, est_tokens=10, caller="chat")
    assert "tools" not in post2.calls[0][2]


# --- web search ---------------------------------------------------------------

from paid import DEFAULT_WEB_SEARCH, SEARCH_PROMPT_TOKENS, search_settings  # noqa: E402


def test_search_settings_defaults_and_overrides():
    assert DEFAULT_WEB_SEARCH == {"engine": "parallel", "mode": "fast", "max_results": 3, "fee_usd": 0.002}
    assert search_settings({}) == DEFAULT_WEB_SEARCH
    assert search_settings({"openrouter": {"web_search": False}}) is None
    s = search_settings({"openrouter": {"web_search": {"engine": "exa", "mode": "instant", "max_results": 5, "fee_usd": 0.008}}})
    assert s == {"engine": "exa", "mode": "instant", "max_results": 5, "fee_usd": 0.008}
    # bad values fall back to the defaults field by field
    s = search_settings({"openrouter": {"web_search": {"engine": "", "max_results": 99, "fee_usd": -1, "mode": 3}}})
    assert s == DEFAULT_WEB_SEARCH


def test_call_paid_with_search_sends_plugin_and_reserves_the_fee(tmp_path):
    ledger, post = led(tmp_path), FakePost(text=ok_text(cost=0.0014))
    reserved = []
    real_reserve = ledger.reserve
    ledger.reserve = lambda amount, caller: reserved.append(amount) or real_reserve(amount, caller)
    ws = dict(DEFAULT_WEB_SEARCH)
    call_paid(MSGS, CFG, ledger, KEY_ENV, post, est_tokens=100, caller="chat", web_search=ws)
    body = post.calls[0][2]
    assert body["plugins"] == [{"id": "web", "engine": "parallel", "mode": "fast", "max_results": 3}]   # no fee_usd sent
    assert reserved[0] == pytest.approx(reserve_amount(CFG, 100 + SEARCH_PROMPT_TOKENS) + 0.002)
    assert ledger.spent_today() == pytest.approx(0.0014)        # settled on usage.cost, which includes the search


def test_call_paid_without_search_sends_no_plugin(tmp_path):
    post = FakePost()
    call_paid(MSGS, CFG, led(tmp_path), KEY_ENV, post, est_tokens=100, caller="chat")
    assert "plugins" not in post.calls[0][2]
