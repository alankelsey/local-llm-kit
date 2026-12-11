"""Pure routing-decision helpers for local-llm-kit (R1 in docs/ROUTER-SPEC.md)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

Tier = Literal["cpu", "gpu", "openrouter"]
Label = Literal["easy", "hard"]


@dataclass(frozen=True)
class RouterConfig:
    """Tunable thresholds for tier selection."""

    cpu_ctx: int = 8192
    gpu_ctx: int = 262144
    reply_reserve: int = 1024        # tokens kept free for the answer
    chat_first_token_s: float = 8.0  # gpu chat: no first token by then -> give up on gpu
    cpu_easy_max_tokens: int = 512   # easy turns longer than this go to the gpu when it is idle
    chat_gpu: bool = True            # False: chat never uses the gpu (paid, then cpu)
    cjk_guard: bool = True           # cpu chat replies in CJK script are discarded


@dataclass(frozen=True)
class RouteInput:
    """Snapshot of a single request used to pick a tier."""

    source: Literal["chat", "coder"]
    est_tokens: int
    label: Label | None   # None for coder
    gpu_busy: bool
    paid_ok: bool


@dataclass(frozen=True)
class Decision:
    """Result of a routing decision; tier=None means refuse."""

    tier: Tier | None
    reason: str


def estimate_tokens(text: str) -> int:
    """Rough token count: ceil(len / 4); empty string yields 0."""
    if not text:
        return 0
    return math.ceil(len(text) / 4)


def parse_label(reply: str) -> Label:
    """Extract a difficulty label from a model reply; defaults to 'hard'."""
    low = reply.lower()
    if "hard" in low:
        return "hard"
    elif "easy" in low:
        return "easy"
    else:
        return "hard"


def _fits_cpu(inp: RouteInput, cfg: RouterConfig) -> bool:
    """True when the request plus reply reserve fits within the CPU context window."""
    return inp.est_tokens + cfg.reply_reserve <= cfg.cpu_ctx


def _fits_gpu(inp: RouteInput, cfg: RouterConfig) -> bool:
    """True when the request plus reply reserve fits within the GPU context window."""
    return inp.est_tokens + cfg.reply_reserve <= cfg.gpu_ctx


def choose_tier(inp: RouteInput, cfg: RouterConfig) -> Decision:
    """Pick a tier for *inp* using the first matching rule in priority order."""
    if not _fits_gpu(inp, cfg):
        if inp.paid_ok:
            return Decision("openrouter", "too-long")
        return Decision(None, "too-long-no-paid")

    if inp.source == "coder":
        return Decision("gpu", "coder")

    if not cfg.chat_gpu:
        if inp.label == "easy" and _fits_cpu(inp, cfg) and (inp.est_tokens <= cfg.cpu_easy_max_tokens or not inp.paid_ok):
            return Decision("cpu", "easy")
        if inp.paid_ok:
            return Decision("openrouter", "paid")
        if _fits_cpu(inp, cfg):
            return Decision("cpu", "no-paid")
        return Decision(None, "no-paid-too-long")

    if inp.label == "easy" and _fits_cpu(inp, cfg):
        if inp.est_tokens <= cfg.cpu_easy_max_tokens or inp.gpu_busy:
            return Decision("cpu", "easy")
        else:
            return Decision("gpu", "easy-long")

    if not inp.gpu_busy:
        return Decision("gpu", "hard-idle")

    if inp.paid_ok:
        return Decision("openrouter", "hard-busy")

    if _fits_cpu(inp, cfg):
        return Decision("cpu", "hard-busy-no-paid")

    return Decision(None, "busy-no-paid")


def after_gpu_failure(inp: RouteInput, cfg: RouterConfig) -> Decision:
    """Fallback decision when a GPU attempt fails (timeout / error)."""
    if inp.paid_ok:
        return Decision("openrouter", "gpu-failed")

    if inp.source == "chat" and _fits_cpu(inp, cfg):
        return Decision("cpu", "gpu-failed-cpu")

    return Decision(None, "gpu-failed-no-paid")


def router_config(settings: Mapping[str, Any]) -> RouterConfig:
    """RouterConfig from settings["router"]; unknown keys and values of the wrong type are ignored."""
    r = settings.get("router")
    if not isinstance(r, dict):
        return RouterConfig()

    kwargs: dict[str, Any] = {}

    for key in ("cpu_ctx", "gpu_ctx", "reply_reserve", "cpu_easy_max_tokens"):
        v = r.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            kwargs[key] = v

    v = r.get("chat_first_token_s")
    if (isinstance(v, int) or isinstance(v, float)) and not isinstance(v, bool) and v > 0:
        kwargs["chat_first_token_s"] = float(v)

    v = r.get("chat_gpu")
    if isinstance(v, bool):
        kwargs["chat_gpu"] = v

    # cjk_guard: discard cpu chat replies in CJK script (PR19)
    v = r.get("cjk_guard")
    if isinstance(v, bool):
        kwargs["cjk_guard"] = v

    return RouterConfig(**kwargs)
