"""Paid review: OpenRouter calls for local_review (W07b), as a pure module."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from coder_paid import paid_chat
from ledger import Ledger
from openrouter import Post
from paid import PaidConfig, paid_config

REVIEW_CALLER = "review"
REVIEW_MAX_TOKENS = 8192
REVIEW_TIMEOUT_S = 300.0


def review_paid_config(settings: Mapping[str, Any]) -> PaidConfig | None:
    """Build a PaidConfig from the review's own settings block."""
    block = settings.get("review_paid")
    if not isinstance(block, dict):
        return None
    cfg = paid_config({"openrouter": block})
    if cfg is None:
        return None
    if "max_tokens" not in block:
        cfg = replace(cfg, max_tokens=REVIEW_MAX_TOKENS)
    if "timeout_s" not in block:
        cfg = replace(cfg, timeout_s=REVIEW_TIMEOUT_S)
    return cfg


def json_system(system: str, schema: Mapping[str, Any]) -> str:
    """Append a JSON-schema instruction to the system prompt."""
    return (
        system
        + "\n\nReply with only one JSON object that matches this JSON Schema, "
          "with no prose and no code fences:\n"
        + json.dumps(schema, separators=(",", ":"))
    )


def extract_json(text: str) -> str:
    """Strip code fences and surrounding prose to isolate a JSON object."""
    t = text.strip()
    if t.startswith("```"):
        nl = t.find("\n")
        remainder = t[nl + 1:] if nl != -1 else ""
        rstripped = remainder.strip()
        if rstripped.endswith("```"):
            remainder = rstripped[:-3]
        t = remainder.strip()
    if not t.startswith("{") and "{" in t and "}" in t:
        first_open = t.index("{")
        last_close = t.rindex("}")
        if first_open < last_close:
            t = t[first_open : last_close + 1]
    return t


def paid_review_chat(
    system: str,
    user: str,
    schema: Mapping[str, Any],
    cfg: PaidConfig,
    ledger: Ledger,
    env: Mapping[str, str],
    post: Post,
) -> dict[str, Any]:
    """Execute a paid review call and return the response with clean JSON content."""
    data = paid_chat(
        json_system(system, schema),
        user,
        cfg,
        ledger,
        env,
        post,
        cfg.max_tokens,
        caller=REVIEW_CALLER,
    )
    content = data["message"]["content"]
    return {**data, "message": {**data["message"], "content": extract_json(content)}}
