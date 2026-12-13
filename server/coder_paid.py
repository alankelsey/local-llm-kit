"""Paid coding fallback: OpenRouter calls for the coder loop, as a pure module."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ledger import Ledger
from openrouter import Post
from paid import PaidConfig, call_paid, paid_config, paid_ready, reserve_amount
from router_rules import estimate_tokens

PAID_PREFIX = "openrouter:"
CODER_MAX_TOKENS = 32768
CODER_TIMEOUT_S = 600.0


def coder_paid_config(settings: Mapping[str, Any]) -> PaidConfig | None:
    """Build a PaidConfig from the coder's own settings block."""
    block = settings.get("coder_paid")
    cfg = paid_config({"openrouter": block})
    if cfg is None:
        return None
    # Code needs far more output and time than a voice reply; use coding defaults unless the block sets them.
    if "max_tokens" not in block:
        cfg = replace(cfg, max_tokens=CODER_MAX_TOKENS)
    if "timeout_s" not in block:
        cfg = replace(cfg, timeout_s=CODER_TIMEOUT_S)
    return cfg


def paid_model_name(cfg: PaidConfig) -> str:
    """Return the prefixed model name used in Ollama-shaped responses."""
    return PAID_PREFIX + cfg.model


def is_paid_model(model: str | None) -> bool:
    """True when *model* is a string starting with PAID_PREFIX."""
    return isinstance(model, str) and model.startswith(PAID_PREFIX)


def paid_eligible(
    cfg: PaidConfig | None,
    env: Mapping[str, str],
    ledger: Ledger,
    est_tokens: int,
) -> tuple[bool, str]:
    """Check whether a paid coding call can proceed; return (ok, reason)."""
    if cfg is None:
        return False, "not configured"
    if not env.get("OPENROUTER_API_KEY", "").strip():
        return False, "no OPENROUTER_API_KEY"
    if not paid_ready(cfg, env, ledger, est_tokens):
        return (
            False,
            f"budget: ${ledger.remaining():.2f} left today, "
            f"needs ${reserve_amount(cfg, est_tokens):.2f}",
        )
    return True, ""


def paid_chat(
    system: str,
    user: str,
    cfg: PaidConfig,
    ledger: Ledger,
    env: Mapping[str, str],
    post: Post,
    num_predict: int,
    caller: str = "coder",
) -> dict[str, Any]:
    """Execute one ledger-backed OpenRouter call and return an Ollama-shaped dict."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    run_cfg = replace(cfg, max_tokens=min(cfg.max_tokens, num_predict))
    t0 = time.monotonic()
    c = call_paid(messages, run_cfg, ledger, env, post, estimate_tokens(system + user), caller)
    wall = time.monotonic() - t0
    return {
        "model": paid_model_name(cfg),
        "message": {"role": "assistant", "content": c.content},
        "prompt_eval_count": c.usage.prompt_tokens or 0,
        "eval_count": c.usage.completion_tokens or 0,
        "done_reason": "length" if c.finish_reason == "length" else "stop",
        "eval_duration": max(1, int(wall * 1e9)),
        "_wall_s": round(wall, 1),
        "_cost_usd": c.usage.cost_usd,
    }
