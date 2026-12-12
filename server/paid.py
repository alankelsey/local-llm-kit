"""Paid route: OpenRouter calls wrapped in the spending ledger (R3b)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ledger import Ledger, estimate_cost_usd
from openrouter import Completion, Post, ProviderError, api_key, chat

MIN_RESERVE_USD = 0.0001  # floor so free models still reserve a non-zero amount
PROMPT_PAD = 1.5
NO_CHARGE: frozenset[str] = frozenset(
    {"no-key", "auth", "credits", "forbidden", "bad-request", "rate-limit"}
)

DEFAULT_WEB_SEARCH: dict[str, Any] = {"engine": "parallel", "mode": "fast", "max_results": 3, "fee_usd": 0.002}
SEARCH_PROMPT_TOKENS = 3000   # search results added to the prompt, for the reservation


@dataclass(frozen=True)
class PaidConfig:
    model: str
    prompt_per_m: float  # USD per million prompt tokens; also sent as provider.max_price
    completion_per_m: float
    max_tokens: int = 1024
    timeout_s: float = 60.0


def _num(v: Any) -> float | None:
    """Return float(v) if v is a non-bool int/float >= 0, else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        if f >= 0:
            return f
    return None


def paid_config(settings: Mapping[str, Any]) -> PaidConfig | None:
    """Build a PaidConfig from the settings mapping, or return None if incomplete."""
    o = settings.get("openrouter")
    if not isinstance(o, dict):
        return None
    model = o.get("model")
    if not isinstance(model, str) or not model:
        return None
    prompt_per_m = _num(o.get("prompt_per_m"))
    completion_per_m = _num(o.get("completion_per_m"))
    if prompt_per_m is None or completion_per_m is None:
        return None
    max_tokens_raw = o.get("max_tokens")
    if isinstance(max_tokens_raw, int) and not isinstance(max_tokens_raw, bool) and max_tokens_raw > 0:
        max_tokens = max_tokens_raw
    else:
        max_tokens = 1024
    timeout_s = _num(o.get("timeout_s"))
    if timeout_s is None or timeout_s <= 0:
        timeout_s = 60.0
    return PaidConfig(
        model=model,
        prompt_per_m=prompt_per_m,
        completion_per_m=completion_per_m,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )


def ledger_path(env: Mapping[str, str], home: Path) -> Path:
    """Resolve the SQLite ledger path from env vars and a fallback home directory."""
    local = env.get("LOCAL_LLM_LEDGER", "").strip()
    if local:
        return Path(local)
    xdg = env.get("XDG_DATA_HOME", "").strip()
    if xdg:
        return Path(xdg) / "local-llm" / "ledger.sqlite"
    return home / ".local" / "share" / "local-llm" / "ledger.sqlite"


def search_settings(settings: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the web-search plugin settings, or None if explicitly disabled."""
    o = settings.get("openrouter")
    if isinstance(o, dict) and o.get("web_search") is False:
        return None
    result = dict(DEFAULT_WEB_SEARCH)
    if isinstance(o, dict):
        ws = o.get("web_search")
        if isinstance(ws, dict):
            engine = ws.get("engine")
            if isinstance(engine, str) and engine:
                result["engine"] = engine
            mode = ws.get("mode")
            if isinstance(mode, str) and mode:
                result["mode"] = mode
            max_results = ws.get("max_results")
            if (
                isinstance(max_results, int)
                and not isinstance(max_results, bool)
                and 1 <= max_results <= 10
            ):
                result["max_results"] = max_results
            fee_usd = _num(ws.get("fee_usd"))
            if fee_usd is not None:
                result["fee_usd"] = fee_usd
    return result


def reserve_amount(cfg: PaidConfig, est_tokens: int) -> float:
    """Compute the USD amount to reserve for a call with *est_tokens* estimated prompt tokens."""
    padded = int(est_tokens * PROMPT_PAD)
    cost = estimate_cost_usd(padded, cfg.max_tokens, cfg.prompt_per_m, cfg.completion_per_m)
    return max(MIN_RESERVE_USD, cost)


def paid_ready(
    cfg: PaidConfig | None,
    env: Mapping[str, str],
    ledger: Ledger,
    est_tokens: int,
) -> bool:
    """Return True if a paid call can proceed (config present, key set, budget available)."""
    if cfg is None:
        return False
    if api_key(env) is None:
        return False
    return ledger.remaining() >= reserve_amount(cfg, est_tokens)


def call_paid(
    messages: list[dict[str, Any]],
    cfg: PaidConfig,
    ledger: Ledger,
    env: Mapping[str, str],
    post: Post,
    est_tokens: int,
    caller: str,
    tools: list[dict[str, Any]] | None = None,
    web_search: dict[str, Any] | None = None,
) -> Completion:
    """Execute a paid OpenRouter call with ledger reservation and settlement."""
    plugin: dict[str, Any] | None = None
    if web_search:
        fee = float(web_search.get("fee_usd", 0.0))
        plugin = {k: v for k, v in web_search.items() if k != "fee_usd"}
        amount = reserve_amount(cfg, est_tokens + SEARCH_PROMPT_TOKENS) + fee
    else:
        amount = reserve_amount(cfg, est_tokens)
    rid = ledger.reserve(amount, caller)
    if rid is None:
        raise ProviderError("budget", "daily cap reached")
    try:
        c = chat(
            messages,
            cfg.model,
            env,
            post,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
            max_price={"prompt": cfg.prompt_per_m, "completion": cfg.completion_per_m},
            tools=tools,
            web_search=plugin,
        )
    except ProviderError as e:
        ledger.settle(rid, 0.0 if e.kind in NO_CHARGE else None)
        raise
    except Exception:
        ledger.settle(rid, None)
        raise
    ledger.settle(rid, c.usage.cost_usd)
    return c
