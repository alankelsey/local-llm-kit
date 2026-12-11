"""Contract tests for coder_paid.py (W07a): the OpenRouter coding fallback, as a pure module. No network."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from coder_paid import (  # noqa: E402
    PAID_PREFIX,
    coder_paid_config,
    is_paid_model,
    paid_chat,
    paid_eligible,
    paid_model_name,
)
from ledger import Ledger  # noqa: E402
from openrouter import ProviderError  # noqa: E402
from paid import PaidConfig  # noqa: E402

NOON = datetime(2026, 12, 11, 19, 0, tzinfo=timezone.utc)
ENV = {"OPENROUTER_API_KEY": "sk-or-test"}
CFG = PaidConfig(model="x/coder", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=32768, timeout_s=300.0)


def led(tmp_path, cap=5.0):
    return Ledger(tmp_path / "l.sqlite", cap_usd=cap, now=lambda: NOON)


class FakePost:
    def __init__(self, content="<edit path=\"a.py\">...</edit>", finish="stop", cost=0.0123, status=200):
        self.content, self.finish, self.cost, self.status, self.calls = content, finish, cost, status, []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append(body)
        if self.status != 200:
            return self.status, json.dumps({"error": {"code": self.status, "message": "nope"}})
        return 200, json.dumps({"id": "g", "choices": [{"message": {"content": self.content}, "finish_reason": self.finish}],
                                "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "cost": self.cost}})


# --- config and names -----------------------------------------------------------

def test_coder_paid_config_reads_its_own_block():
    assert coder_paid_config({}) is None
    assert coder_paid_config({"openrouter": {"model": "voice", "prompt_per_m": 1, "completion_per_m": 1}}) is None
    c = coder_paid_config({"coder_paid": {"model": "x/coder", "prompt_per_m": 1, "completion_per_m": 2}})
    assert c == PaidConfig(model="x/coder", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=32768, timeout_s=600.0)
    c2 = coder_paid_config({"coder_paid": {"model": "x", "prompt_per_m": 1, "completion_per_m": 2, "max_tokens": 4000, "timeout_s": 90}})
    assert (c2.max_tokens, c2.timeout_s) == (4000, 90.0)
    assert coder_paid_config({"coder_paid": {"model": "x/coder", "prompt_per_m": "1", "completion_per_m": 2}}) is None


def test_paid_model_names():
    assert PAID_PREFIX == "openrouter:"
    assert paid_model_name(CFG) == "openrouter:x/coder"
    assert is_paid_model("openrouter:x/coder") and not is_paid_model("qwen3.8:27b") and not is_paid_model(None)


# --- eligibility ----------------------------------------------------------------

def test_paid_eligible(tmp_path):
    assert paid_eligible(CFG, ENV, led(tmp_path), 10_000) == (True, "")
    assert paid_eligible(None, ENV, led(tmp_path), 10_000) == (False, "not configured")
    assert paid_eligible(CFG, {}, led(tmp_path), 10_000) == (False, "no OPENROUTER_API_KEY")
    ok, why = paid_eligible(CFG, ENV, led(tmp_path / "b", cap=0.01), 10_000)
    assert not ok and why.startswith("budget: ")


# --- paid_chat ------------------------------------------------------------------

def test_paid_chat_returns_an_ollama_shaped_reply_and_settles(tmp_path):
    ledger, post = led(tmp_path), FakePost()
    data = paid_chat("system text", "user text", CFG, ledger, ENV, post, num_predict=8000)
    assert data["model"] == "openrouter:x/coder"
    assert data["message"] == {"role": "assistant", "content": '<edit path="a.py">...</edit>'}
    assert (data["prompt_eval_count"], data["eval_count"], data["done_reason"]) == (1200, 300, "stop")
    assert data["_cost_usd"] == pytest.approx(0.0123)
    assert data["_wall_s"] >= 0 and data["eval_duration"] > 0
    assert ledger.spent_today() == pytest.approx(0.0123)
    body = post.calls[0]
    assert body["model"] == "x/coder"
    assert body["messages"] == [{"role": "system", "content": "system text"}, {"role": "user", "content": "user text"}]
    assert body["max_completion_tokens"] == 8000          # min(cfg.max_tokens, num_predict)
    assert body["provider"] == {"max_price": {"prompt": 1.0, "completion": 2.0}}


def test_paid_chat_caller_is_coder(tmp_path):
    import sqlite3
    ledger = led(tmp_path)
    paid_chat("s", "u", CFG, ledger, ENV, FakePost(), num_predict=100)
    with sqlite3.connect(tmp_path / "l.sqlite") as db:
        assert db.execute("select caller from reservations").fetchall() == [("coder",)]


def test_paid_chat_length_maps_to_truncated(tmp_path):
    data = paid_chat("s", "u", CFG, led(tmp_path), ENV, FakePost(finish="length"), num_predict=100)
    assert data["done_reason"] == "length"


def test_paid_chat_errors_propagate_as_provider_errors(tmp_path):
    with pytest.raises(ProviderError) as ei:
        paid_chat("s", "u", CFG, led(tmp_path), ENV, FakePost(status=401), num_predict=100)
    assert ei.value.kind == "auth"
