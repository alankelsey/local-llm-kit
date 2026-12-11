"""Contract tests for router_rules.py (R1 in docs/ROUTER-SPEC.md)."""

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from router_rules import (  # noqa: E402
    Decision,
    RouteInput,
    RouterConfig,
    after_gpu_failure,
    choose_tier,
    estimate_tokens,
    parse_label,
)

CFG = RouterConfig()
CPU_MAX = CFG.cpu_ctx - CFG.reply_reserve   # 7168: largest est_tokens that fits the cpu
GPU_MAX = CFG.gpu_ctx - CFG.reply_reserve   # 261120: largest est_tokens that fits the gpu


def chat(est: int = 100, label: str | None = "hard", busy: bool = False, paid: bool = False) -> RouteInput:
    return RouteInput(source="chat", est_tokens=est, label=label, gpu_busy=busy, paid_ok=paid)


def coder(est: int = 100, busy: bool = False, paid: bool = False) -> RouteInput:
    return RouteInput(source="coder", est_tokens=est, label=None, gpu_busy=busy, paid_ok=paid)


def route(inp: RouteInput) -> tuple[str | None, str]:
    d = choose_tier(inp, CFG)
    assert isinstance(d, Decision)
    return d.tier, d.reason


# --- defaults and shapes ------------------------------------------------------

def test_config_defaults():
    assert (CFG.cpu_ctx, CFG.gpu_ctx, CFG.reply_reserve, CFG.chat_first_token_s) == (8192, 262144, 1024, 8.0)


def test_dataclasses_are_frozen():
    with pytest.raises(FrozenInstanceError):
        CFG.cpu_ctx = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        chat().gpu_busy = True  # type: ignore[misc]


# --- estimate_tokens ----------------------------------------------------------

@pytest.mark.parametrize("text,expected", [("", 0), ("a", 1), ("abcd", 1), ("abcde", 2), ("x" * 8, 2), ("x" * 9, 3)])
def test_estimate_tokens_is_ceil_of_len_over_4(text, expected):
    assert estimate_tokens(text) == expected


# --- parse_label --------------------------------------------------------------

@pytest.mark.parametrize("reply,expected", [
    ("Easy.", "easy"),
    ("easy", "easy"),
    ("HARD", "hard"),
    ("easy or hard", "hard"),
    ("", "hard"),
    ("maybe", "hard"),
])
def test_parse_label(reply, expected):
    assert parse_label(reply) == expected


# --- choose_tier: rows 1 and 2 (too long for the gpu) -------------------------

def test_row1_too_long_with_paid_goes_to_openrouter():
    assert route(chat(est=GPU_MAX + 1, paid=True)) == ("openrouter", "too-long")
    assert route(coder(est=GPU_MAX + 1, paid=True)) == ("openrouter", "too-long")


def test_row2_too_long_without_paid_is_refused():
    assert route(chat(est=GPU_MAX + 1)) == (None, "too-long-no-paid")
    assert route(coder(est=GPU_MAX + 1)) == (None, "too-long-no-paid")


def test_exactly_gpu_limit_is_not_too_long():
    assert route(coder(est=GPU_MAX, paid=True)) == ("gpu", "coder")
    assert route(chat(est=GPU_MAX, paid=False)) == ("gpu", "hard-idle")


# --- row 3: coder -------------------------------------------------------------

def test_row3_coder_always_waits_for_gpu():
    assert route(coder()) == ("gpu", "coder")
    assert route(coder(busy=True, paid=True)) == ("gpu", "coder")
    assert route(coder(est=10, busy=True)) == ("gpu", "coder")


# --- row 4: easy chat on the cpu ----------------------------------------------

def test_row4_easy_that_fits_goes_to_cpu():
    assert route(chat(label="easy")) == ("cpu", "easy")
    assert route(chat(est=0, label="easy")) == ("cpu", "easy")
    assert route(chat(est=CPU_MAX, label="easy", busy=True, paid=True)) == ("cpu", "easy")


def test_row4_easy_one_over_cpu_limit_falls_through():
    assert route(chat(est=CPU_MAX + 1, label="easy")) == ("gpu", "hard-idle")
    assert route(chat(est=CPU_MAX + 1, label="easy", busy=True, paid=True)) == ("openrouter", "hard-busy")


# --- rows 5-8: hard chat ------------------------------------------------------

def test_row5_hard_idle_goes_to_gpu():
    assert route(chat()) == ("gpu", "hard-idle")
    assert route(chat(paid=True)) == ("gpu", "hard-idle")


def test_row6_hard_busy_with_paid_goes_to_openrouter():
    assert route(chat(busy=True, paid=True)) == ("openrouter", "hard-busy")
    assert route(chat(est=CPU_MAX + 1, busy=True, paid=True)) == ("openrouter", "hard-busy")


def test_row7_hard_busy_no_paid_fits_cpu():
    assert route(chat(busy=True)) == ("cpu", "hard-busy-no-paid")
    assert route(chat(est=CPU_MAX, busy=True)) == ("cpu", "hard-busy-no-paid")


def test_row8_hard_busy_no_paid_too_big_for_cpu_is_refused():
    assert route(chat(est=CPU_MAX + 1, busy=True)) == (None, "busy-no-paid")


def test_label_none_on_chat_is_treated_as_hard():
    assert route(chat(label=None)) == ("gpu", "hard-idle")


def test_custom_config_is_used():
    cfg = RouterConfig(cpu_ctx=100, gpu_ctx=200, reply_reserve=10)
    assert choose_tier(chat(est=90, label="easy"), cfg) == Decision("cpu", "easy")
    assert choose_tier(chat(est=91, label="easy"), cfg) == Decision("gpu", "hard-idle")
    assert choose_tier(chat(est=191), cfg) == Decision(None, "too-long-no-paid")


# --- after_gpu_failure --------------------------------------------------------

def test_after_gpu_failure_prefers_paid():
    assert after_gpu_failure(chat(paid=True), CFG) == Decision("openrouter", "gpu-failed")
    assert after_gpu_failure(chat(est=CPU_MAX + 1, paid=True), CFG) == Decision("openrouter", "gpu-failed")


def test_after_gpu_failure_falls_back_to_cpu_when_it_fits():
    assert after_gpu_failure(chat(), CFG) == Decision("cpu", "gpu-failed-cpu")
    assert after_gpu_failure(chat(est=CPU_MAX), CFG) == Decision("cpu", "gpu-failed-cpu")


def test_after_gpu_failure_refuses_when_nothing_fits():
    assert after_gpu_failure(chat(est=CPU_MAX + 1), CFG) == Decision(None, "gpu-failed-no-paid")


def test_after_gpu_failure_never_sends_coder_to_cpu():
    assert after_gpu_failure(coder(), CFG) == Decision(None, "gpu-failed-no-paid")
    assert after_gpu_failure(coder(paid=True), CFG) == Decision("openrouter", "gpu-failed")


# --- easy but long prompt (voice: system prompt + tools) ---------------------

LONG = CFG.cpu_easy_max_tokens + 1


def test_cpu_easy_max_tokens_default():
    assert CFG.cpu_easy_max_tokens == 512


def test_easy_short_prompt_stays_on_cpu():
    assert route(chat(est=CFG.cpu_easy_max_tokens, label="easy")) == ("cpu", "easy")


def test_easy_long_prompt_goes_to_idle_gpu():
    assert route(chat(est=LONG, label="easy")) == ("gpu", "easy-long")
    assert route(chat(est=LONG, label="easy", paid=True)) == ("gpu", "easy-long")


def test_easy_long_prompt_uses_cpu_while_gpu_busy():
    assert route(chat(est=LONG, label="easy", busy=True)) == ("cpu", "easy")
    assert route(chat(est=LONG, label="easy", busy=True, paid=True)) == ("cpu", "easy")


def test_easy_too_big_for_cpu_still_falls_through():
    assert route(chat(est=CPU_MAX + 1, label="easy")) == ("gpu", "hard-idle")


# --- chat without the gpu (owner: voice uses cpu + OpenRouter, never the coder's 27b) ----

from router_rules import router_config  # noqa: E402

NOGPU = RouterConfig(chat_gpu=False, cpu_easy_max_tokens=1500)


def nogpu(inp):
    d = choose_tier(inp, NOGPU)
    return d.tier, d.reason


def test_chat_gpu_default_true():
    assert CFG.chat_gpu is True


def test_nogpu_easy_short_goes_to_cpu():
    assert nogpu(chat(est=1500, label="easy", paid=True)) == ("cpu", "easy")


def test_nogpu_easy_long_goes_to_paid():
    assert nogpu(chat(est=1501, label="easy", paid=True)) == ("openrouter", "paid")


def test_nogpu_easy_long_without_paid_stays_on_cpu():
    assert nogpu(chat(est=1501, label="easy")) == ("cpu", "easy")


def test_nogpu_hard_goes_to_paid_even_when_gpu_idle():
    assert nogpu(chat(label="hard", paid=True)) == ("openrouter", "paid")
    assert nogpu(chat(label=None, paid=True)) == ("openrouter", "paid")


def test_nogpu_hard_without_paid_goes_to_cpu():
    assert nogpu(chat(label="hard")) == ("cpu", "no-paid")
    assert nogpu(chat(est=CPU_MAX, label="hard")) == ("cpu", "no-paid")


def test_nogpu_too_big_for_cpu_without_paid_is_refused():
    assert nogpu(chat(est=CPU_MAX + 1, label="hard")) == (None, "no-paid-too-long")
    assert nogpu(chat(est=CPU_MAX + 1, label="easy")) == (None, "no-paid-too-long")


def test_nogpu_does_not_change_coder_or_too_long_rules():
    assert nogpu(coder()) == ("gpu", "coder")
    assert nogpu(chat(est=GPU_MAX + 1, paid=True)) == ("openrouter", "too-long")
    assert nogpu(chat(est=GPU_MAX + 1)) == (None, "too-long-no-paid")


def test_router_config_from_settings():
    assert router_config({}) == RouterConfig()
    assert router_config({"router": "x"}) == RouterConfig()
    assert router_config({"router": {"chat_gpu": False, "cpu_easy_max_tokens": 1500}}) == NOGPU
    assert router_config({"router": {"chat_first_token_s": 5, "reply_reserve": 300}}) == \
        RouterConfig(chat_first_token_s=5.0, reply_reserve=300)


def test_router_config_ignores_bad_values_and_unknown_keys():
    s = {"router": {"chat_gpu": "no", "cpu_easy_max_tokens": True, "cpu_ctx": -1, "gpu_ctx": 1.5,
                    "chat_first_token_s": "8", "bogus": 1}}
    assert router_config(s) == RouterConfig()


def test_cjk_guard_setting():
    assert CFG.cjk_guard is True
    assert router_config({"router": {"cjk_guard": False}}) == RouterConfig(cjk_guard=False)
    assert router_config({"router": {"cjk_guard": "off"}}) == RouterConfig()
