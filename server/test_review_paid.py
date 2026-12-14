"""Contract tests for review_paid.py (W07b): the paid OpenRouter reviewer for local_review, as a pure module. No network."""

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ledger import Ledger  # noqa: E402
from openrouter import ProviderError  # noqa: E402
from paid import PaidConfig  # noqa: E402
from review_paid import (  # noqa: E402
    REVIEW_CALLER,
    REVIEW_MAX_TOKENS,
    REVIEW_TIMEOUT_S,
    extract_json,
    json_system,
    paid_review_chat,
    review_paid_config,
)

NOON = datetime(2026, 12, 12, 19, 0, tzinfo=timezone.utc)
ENV = {"OPENROUTER_API_KEY": "sk-or-test"}
CFG = PaidConfig(model="x/reviewer", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=8192, timeout_s=300.0)
SCHEMA = {"type": "object", "properties": {"findings": {"type": "array"}}, "required": ["findings"]}


def led(tmp_path, cap=5.0):
    return Ledger(tmp_path / "l.sqlite", cap_usd=cap, now=lambda: NOON)


class FakePost:
    def __init__(self, content='{"findings": []}', status=200):
        self.content, self.status, self.calls = content, status, []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append(body)
        if self.status != 200:
            return self.status, json.dumps({"error": {"code": self.status, "message": "nope"}})
        return 200, json.dumps({"id": "g", "choices": [{"message": {"content": self.content}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 900, "completion_tokens": 100, "cost": 0.004}})


# --- config -------------------------------------------------------------------------

def test_constants():
    assert (REVIEW_CALLER, REVIEW_MAX_TOKENS, REVIEW_TIMEOUT_S) == ("review", 8192, 300.0)


def test_review_paid_config_reads_its_own_block():
    assert review_paid_config({}) is None
    assert review_paid_config({"coder_paid": {"model": "x/coder", "prompt_per_m": 1, "completion_per_m": 1}}) is None
    c = review_paid_config({"review_paid": {"model": "x/reviewer", "prompt_per_m": 1, "completion_per_m": 2}})
    assert c == CFG
    c2 = review_paid_config({"review_paid": {"model": "x", "prompt_per_m": 1, "completion_per_m": 2, "max_tokens": 3000, "timeout_s": 60}})
    assert (c2.max_tokens, c2.timeout_s) == (3000, 60.0)
    assert review_paid_config({"review_paid": {"model": "", "prompt_per_m": 1, "completion_per_m": 2}}) is None
    assert review_paid_config({"review_paid": "x/reviewer"}) is None


# --- prompt and parsing -----------------------------------------------------------

def test_json_system_appends_the_schema():
    out = json_system("Review this.", SCHEMA)
    assert out.startswith("Review this.\n\n")
    assert "JSON" in out
    assert json.dumps(SCHEMA, separators=(",", ":")) in out


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"findings": []}', '{"findings": []}'),
        ('  {"a": 1}\n', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('Here is the review:\n{"a": {"b": 2}}\nDone.', '{"a": {"b": 2}}'),
        ("no json here", "no json here"),
        ("", ""),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


# --- the call ------------------------------------------------------------------------

def test_paid_review_chat_sends_schema_and_returns_clean_json(tmp_path):
    post = FakePost(content='```json\n{"findings": [{"file": "a.py"}]}\n```')
    data = paid_review_chat("Review.", "<diff>", SCHEMA, CFG, led(tmp_path), ENV, post)
    assert json.loads(data["message"]["content"]) == {"findings": [{"file": "a.py"}]}
    assert data["model"] == "openrouter:x/reviewer"
    assert data["_cost_usd"] == pytest.approx(0.004)
    body = post.calls[0]
    assert body["model"] == "x/reviewer"
    assert body["messages"][0]["content"] == json_system("Review.", SCHEMA)
    assert body["messages"][1]["content"] == "<diff>"
    assert body["max_completion_tokens"] == 8192


def test_paid_review_chat_books_under_review(tmp_path):
    paid_review_chat("s", "u", SCHEMA, CFG, led(tmp_path), ENV, FakePost())
    with sqlite3.connect(tmp_path / "l.sqlite") as db:
        assert db.execute("select caller from reservations").fetchall() == [("review",)]


def test_paid_review_chat_errors_propagate(tmp_path):
    with pytest.raises(ProviderError):
        paid_review_chat("s", "u", SCHEMA, CFG, led(tmp_path), ENV, FakePost(status=402))
