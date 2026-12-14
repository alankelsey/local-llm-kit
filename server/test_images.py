"""Contract tests for images.py (W14): the OpenRouter Images API, its run-capped reservations and the PNG + sidecar writer. No network."""

import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from images import (  # noqa: E402
    DEFAULT_RESERVE_USD,
    DEFAULT_RUN_CAP_USD,
    IMAGE_CALLER,
    IMAGES_URL,
    PNG_SIGNATURE,
    ImageConfig,
    ImageRequest,
    ImageResult,
    build_image_body,
    data_url,
    generate_image,
    image_config,
    parse_image_response,
    write_image,
)
from ledger import Ledger  # noqa: E402
from openrouter import ProviderError  # noqa: E402

KEY = "sk-or-test-secret"
KEY_ENV = {"OPENROUTER_API_KEY": KEY}
NOON = datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)
PNG = PNG_SIGNATURE + b"fake-png-body"
CFG = ImageConfig(model="google/gemini-nano-banana-3", reserve_usd=0.25, run_cap_usd=0.5, resolution="1K", timeout_s=30.0)


def led(tmp_path) -> Ledger:
    return Ledger(tmp_path / "ledger.sqlite", cap_usd=5.0, now=lambda: NOON)


def ok_text(data: bytes = PNG, cost: float | None = 0.04) -> str:
    body: dict = {"id": "gen-1", "data": [{"b64_json": base64.b64encode(data).decode(), "media_type": "image/png"}]}
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 1300}
    if cost is not None:
        usage["cost"] = cost
    body["usage"] = usage
    return json.dumps(body)


class FakePost:
    def __init__(self, status: int = 200, text: str | None = None, exc: Exception | None = None):
        self.status, self.text, self.exc = status, ok_text() if text is None else text, exc
        self.calls: list[tuple] = []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append((url, headers, body, timeout_s))
        if self.exc is not None:
            raise self.exc
        return self.status, self.text


# --- config -------------------------------------------------------------------

def test_image_config_reads_image_paid_with_defaults():
    cfg = image_config({"image_paid": {"model": "a/b"}})
    assert cfg == ImageConfig(model="a/b")
    assert cfg.reserve_usd == DEFAULT_RESERVE_USD == 0.25
    assert cfg.run_cap_usd == DEFAULT_RUN_CAP_USD == 10.0
    assert cfg.resolution == "1K"


def test_image_config_takes_valid_values_and_ignores_bad_ones():
    cfg = image_config({"image_paid": {"model": "a/b", "reserve_usd": 0.1, "run_cap_usd": 3, "resolution": "2K",
                                       "timeout_s": 90}})
    assert (cfg.reserve_usd, cfg.run_cap_usd, cfg.resolution, cfg.timeout_s) == (0.1, 3.0, "2K", 90.0)
    bad = image_config({"image_paid": {"model": "a/b", "reserve_usd": -1, "run_cap_usd": True, "resolution": "",
                                       "timeout_s": "x"}})
    assert bad == ImageConfig(model="a/b")


@pytest.mark.parametrize("settings", [{}, {"image_paid": "x"}, {"image_paid": {}}, {"image_paid": {"model": ""}}])
def test_image_config_is_none_without_a_model(settings):
    assert image_config(settings) is None


# --- request body -------------------------------------------------------------

def test_body_for_a_plain_prompt():
    body = build_image_body("m/x", ImageRequest(prompt="a hat"), "1K")
    assert body == {"model": "m/x", "prompt": "a hat", "n": 1, "resolution": "1K", "output_format": "png",
                    "response_format": "b64_json"}


def test_body_with_references_ratio_background_and_markup():
    req = ImageRequest(prompt="dress", references=("data:image/png;base64,AAA", "https://e.x/b.png"),
                       aspect_ratio="9:16", background="transparent", markup="data:image/png;base64,MMM")
    body = build_image_body("m/x", req, "2K")
    assert body["aspect_ratio"] == "9:16"
    assert body["background"] == "transparent"
    assert body["resolution"] == "2K"
    assert body["input_references"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
        {"type": "image_url", "image_url": {"url": "https://e.x/b.png"}},
    ]
    assert body["markup"] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,MMM"}}


def test_data_url_encodes_by_suffix(tmp_path):
    p = tmp_path / "ref.png"
    p.write_bytes(PNG)
    assert data_url(p) == "data:image/png;base64," + base64.b64encode(PNG).decode()
    j = tmp_path / "ref.JPG"
    j.write_bytes(b"jpg")
    assert data_url(j).startswith("data:image/jpeg;base64,")
    w = tmp_path / "ref.webp"
    w.write_bytes(b"w")
    assert data_url(w).startswith("data:image/webp;base64,")
    g = tmp_path / "ref.gif"
    g.write_bytes(b"g")
    with pytest.raises(ValueError):
        data_url(g)


# --- response -----------------------------------------------------------------

def test_parse_ok_response():
    r = parse_image_response(200, ok_text())
    assert r == ImageResult(id="gen-1", data=PNG, media_type="image/png", cost_usd=0.04)


def test_parse_missing_cost_is_none():
    assert parse_image_response(200, ok_text(cost=None)).cost_usd is None


@pytest.mark.parametrize("status,kind", [(401, "auth"), (402, "credits"), (429, "rate-limit"), (502, "upstream"),
                                         (400, "bad-request")])
def test_parse_http_errors(status, kind):
    with pytest.raises(ProviderError) as e:
        parse_image_response(status, json.dumps({"error": {"message": "nope"}}))
    assert e.value.kind == kind


@pytest.mark.parametrize("text", ["not json", json.dumps({"data": []}), json.dumps({"data": [{"url": "https://x"}]}),
                                  json.dumps({"data": [{"b64_json": "!!!not base64!!!"}]})])
def test_parse_without_inline_image_is_invalid(text):
    with pytest.raises(ProviderError) as e:
        parse_image_response(200, text)
    assert e.value.kind == "invalid-json"


def test_parse_error_on_200():
    with pytest.raises(ProviderError) as e:
        parse_image_response(200, json.dumps({"error": {"code": 429, "message": "slow down"}}))
    assert e.value.kind == "rate-limit"


# --- generate_image -----------------------------------------------------------

def test_generate_posts_to_the_images_endpoint_and_settles_the_actual_cost(tmp_path):
    ledger, post = led(tmp_path), FakePost()
    r = generate_image(ImageRequest(prompt="a hat"), CFG, ledger, KEY_ENV, post, run="r1")
    assert r.data == PNG
    url, headers, body, timeout = post.calls[0]
    assert url == IMAGES_URL == "https://openrouter.ai/api/v1/images"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert body["model"] == CFG.model and body["prompt"] == "a hat"
    assert timeout == 30.0
    assert ledger.run_total("r1") == pytest.approx(0.04)
    assert ledger.pool_total("image") == pytest.approx(0.04)
    assert ledger.spent_today() == 0.0  # the text pool is untouched
    assert IMAGE_CALLER == "image"


def test_generate_without_a_reported_cost_keeps_the_reservation(tmp_path):
    ledger = led(tmp_path)
    generate_image(ImageRequest(prompt="x"), CFG, ledger, KEY_ENV, FakePost(text=ok_text(cost=None)), run="r1")
    assert ledger.run_total("r1") == pytest.approx(0.25)


def test_generate_without_a_key_makes_no_call_and_no_reservation(tmp_path):
    ledger, post = led(tmp_path), FakePost()
    with pytest.raises(ProviderError) as e:
        generate_image(ImageRequest(prompt="x"), CFG, ledger, {}, post, run="r1")
    assert e.value.kind == "no-key"
    assert post.calls == []
    assert ledger.pool_total("image") == 0.0


def test_generate_stops_at_the_run_cap_without_calling(tmp_path):
    ledger, post = led(tmp_path), FakePost(text=ok_text(cost=None))  # each call keeps its $0.25
    generate_image(ImageRequest(prompt="1"), CFG, ledger, KEY_ENV, post, run="r1")
    generate_image(ImageRequest(prompt="2"), CFG, ledger, KEY_ENV, post, run="r1")
    with pytest.raises(ProviderError) as e:
        generate_image(ImageRequest(prompt="3"), CFG, ledger, KEY_ENV, post, run="r1")
    assert e.value.kind == "budget"
    assert len(post.calls) == 2


@pytest.mark.parametrize("post", [FakePost(status=502, text=json.dumps({"error": {"message": "down"}})),
                                  FakePost(exc=TimeoutError()), FakePost(exc=OSError())])
def test_a_failed_call_settles_at_zero(tmp_path, post):
    ledger = led(tmp_path)
    with pytest.raises(ProviderError):
        generate_image(ImageRequest(prompt="x"), CFG, ledger, KEY_ENV, post, run="r1")
    assert ledger.run_total("r1") == 0.0


def test_errors_never_carry_the_key(tmp_path):
    post = FakePost(status=401, text=json.dumps({"error": {"message": f"bad key {KEY}"}}))
    with pytest.raises(ProviderError) as e:
        generate_image(ImageRequest(prompt="x"), CFG, led(tmp_path), KEY_ENV, post, run="r1")
    assert KEY not in str(e.value)


# --- write_image --------------------------------------------------------------

def test_write_image_writes_the_png_and_a_sidecar(tmp_path):
    out = tmp_path / "a" / "b" / "hat.png"
    side = write_image(out, ImageResult(id="gen-1", data=PNG, media_type="image/png", cost_usd=0.04),
                       {"model": "m/x", "prompt": "a hat"})
    assert out.read_bytes() == PNG
    assert side == tmp_path / "a" / "b" / "hat.png.json"
    meta = json.loads(side.read_text())
    assert meta == {"model": "m/x", "prompt": "a hat", "id": "gen-1", "cost_usd": 0.04, "media_type": "image/png"}


def test_write_image_refuses_non_png_bytes(tmp_path):
    out = tmp_path / "x.png"
    with pytest.raises(ValueError):
        write_image(out, ImageResult(id="g", data=b"GIF89a", media_type="image/gif", cost_usd=None), {})
    assert not out.exists()
