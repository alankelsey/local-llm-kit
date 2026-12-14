"""OpenRouter Images API (W14): run-capped image generation and the PNG + sidecar writer."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ledger import Ledger
from openrouter import Post, ProviderError, api_key, build_headers, kind_for_status

IMAGES_URL = "https://openrouter.ai/api/v1/images"
IMAGE_CALLER = "image"
DEFAULT_RESERVE_USD = 0.25
DEFAULT_RUN_CAP_USD = 10.0
DEFAULT_RESOLUTION = "1K"
DEFAULT_TIMEOUT_S = 300.0
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MEDIA: dict[str, str] = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


@dataclass(frozen=True)
class ImageConfig:
    model: str
    reserve_usd: float = DEFAULT_RESERVE_USD
    run_cap_usd: float = DEFAULT_RUN_CAP_USD
    resolution: str = DEFAULT_RESOLUTION
    timeout_s: float = DEFAULT_TIMEOUT_S


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    references: tuple[str, ...] = ()  # data URLs or http(s) URLs
    aspect_ratio: str | None = None
    background: str | None = None  # auto | transparent | opaque
    markup: str | None = None  # data URL or http(s) URL


@dataclass(frozen=True)
class ImageResult:
    id: str
    data: bytes
    media_type: str | None
    cost_usd: float | None


def _positive(v: Any) -> float | None:
    """Return float(v) if v is a non-bool int/float > 0, else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    return None


def image_config(settings: Mapping[str, Any]) -> ImageConfig | None:
    """Build an ImageConfig from a settings mapping, or None if invalid."""
    ip = settings.get("image_paid")
    if not isinstance(ip, dict):
        return None
    model = ip.get("model")
    if not isinstance(model, str) or not model:
        return None
    reserve_usd = _positive(ip.get("reserve_usd")) or DEFAULT_RESERVE_USD
    run_cap_usd = _positive(ip.get("run_cap_usd")) or DEFAULT_RUN_CAP_USD
    timeout_s = _positive(ip.get("timeout_s")) or DEFAULT_TIMEOUT_S
    resolution = ip.get("resolution")
    if not isinstance(resolution, str) or not resolution:
        resolution = DEFAULT_RESOLUTION
    return ImageConfig(
        model=model,
        reserve_usd=reserve_usd,
        run_cap_usd=run_cap_usd,
        resolution=resolution,
        timeout_s=timeout_s,
    )


def data_url(path: Path) -> str:
    """Encode a local file as a base64 data URL using its suffix for the media type."""
    media = _MEDIA.get(path.suffix.lower())
    if media is None:
        raise ValueError(f"unsupported image extension: {path.suffix!r}")
    return f"data:{media};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _part(url: str) -> dict[str, Any]:
    """Wrap a URL as an image_url part."""
    return {"type": "image_url", "image_url": {"url": url}}


def build_image_body(model: str, req: ImageRequest, resolution: str) -> dict[str, Any]:
    """Build the JSON body for the OpenRouter Images API call."""
    body: dict[str, Any] = {
        "model": model,
        "prompt": req.prompt,
        "n": 1,
        "resolution": resolution,
        "output_format": "png",
        "response_format": "b64_json",
    }
    if req.aspect_ratio is not None:
        body["aspect_ratio"] = req.aspect_ratio
    if req.background is not None:
        body["background"] = req.background
    if req.references:
        body["input_references"] = [_part(u) for u in req.references]
    if req.markup is not None:
        body["markup"] = _part(req.markup)
    return body


def parse_image_response(status: int, text: str) -> ImageResult:
    """Parse the OpenRouter Images API response into an ImageResult."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        data = None

    if not isinstance(data, dict):
        kind = "invalid-json" if status == 200 else kind_for_status(status)
        raise ProviderError(kind, "response is not JSON", status) from None

    # HTTP error status (non-200)
    if status != 200:
        err = data.get("error")
        msg = ""
        if isinstance(err, dict):
            msg = str(err.get("message", ""))
        elif err is not None:
            msg = str(err)
        raise ProviderError(kind_for_status(status), msg, status) from None

    # Top-level "error" on 200
    top_err = data.get("error")
    if top_err is not None:
        if isinstance(top_err, dict):
            code_raw = top_err.get("code")
            code = code_raw if (isinstance(code_raw, int) and not isinstance(code_raw, bool)) else 500
            msg = str(top_err.get("message", ""))
        else:
            code = 500
            msg = str(top_err)
        raise ProviderError(kind_for_status(code), msg, code) from None

    # data must be a non-empty list with first item having b64_json
    items = data.get("data")
    if not isinstance(items, list) or len(items) == 0:
        raise ProviderError("invalid-json", "no image", status) from None
    item = items[0]
    if not isinstance(item, dict):
        raise ProviderError("invalid-json", "no image", status) from None
    b64_str = item.get("b64_json")
    if not isinstance(b64_str, str):
        raise ProviderError("invalid-json", "no image", status) from None

    try:
        img_bytes = base64.b64decode(b64_str, validate=True)
    except (binascii.Error, ValueError):
        raise ProviderError("invalid-json", "bad image data", status) from None

    media_type = item.get("media_type")
    if not isinstance(media_type, str):
        media_type = None

    cost_usd: float | None = None
    usage = data.get("usage")
    if isinstance(usage, dict):
        c = usage.get("cost")
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            cost_usd = float(c)

    return ImageResult(
        id=str(data.get("id", "")),
        data=img_bytes,
        media_type=media_type,
        cost_usd=cost_usd,
    )


def generate_image(
    req: ImageRequest,
    cfg: ImageConfig,
    ledger: Ledger,
    env: Mapping[str, str],
    post: Post,
    run: str,
) -> ImageResult:
    """Generate an image via OpenRouter with run-capped reservation."""
    key = api_key(env)
    if key is None:
        raise ProviderError("no-key", "OPENROUTER_API_KEY is not set")

    rid = ledger.reserve(cfg.reserve_usd, IMAGE_CALLER, run=run, run_cap_usd=cfg.run_cap_usd)
    if rid is None:
        raise ProviderError("budget", "run cap reached")

    try:
        status, text = post(
            IMAGES_URL,
            build_headers(key),
            build_image_body(cfg.model, req, cfg.resolution),
            cfg.timeout_s,
        )
        result = parse_image_response(status, text)
    except TimeoutError:
        ledger.settle(rid, 0.0)
        raise ProviderError("timeout", "request timed out") from None
    except OSError:
        ledger.settle(rid, 0.0)
        raise ProviderError("network", "connection failed") from None
    except ProviderError as e:
        ledger.settle(rid, 0.0)
        msg = str(e)[len(e.kind) + 2 :].replace(key, "***")
        raise ProviderError(e.kind, msg, e.status) from None
    except Exception:
        ledger.settle(rid, None)
        raise

    # Success — settle with actual cost (or keep the reservation if unknown).
    ledger.settle(rid, result.cost_usd if result.cost_usd is not None else cfg.reserve_usd)
    return result


def write_image(out: Path, result: ImageResult, meta: Mapping[str, Any]) -> Path:
    """Write the PNG bytes and a JSON sidecar; returns the sidecar path."""
    if not result.data.startswith(PNG_SIGNATURE):
        raise ValueError("data does not start with PNG signature")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(result.data)
    sidecar = out.with_name(out.name + ".json")
    payload: dict[str, Any] = {**meta, "id": result.id, "cost_usd": result.cost_usd, "media_type": result.media_type}
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return sidecar


def image_status(cfg: ImageConfig | None, run_spent_usd: float, total_usd: float) -> str:
    """One-line status for the local_status tool."""
    if cfg is None:
        return "images: off (no image_paid in settings)"
    return f"images: {cfg.model} | this run ${run_spent_usd:.2f} of ${cfg.run_cap_usd:.2f} | to date ${total_usd:.2f}"
