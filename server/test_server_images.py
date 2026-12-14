"""Contract tests for the image wiring in server.py (W14c): image_generate, image_run (the CLI batch) and the status line. No network."""

import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import server  # noqa: E402
from image_jobs import BatchReport, batch_summary  # noqa: E402
from images import PNG_SIGNATURE, ImageConfig, image_status  # noqa: E402
from ledger import Ledger  # noqa: E402

PNG = PNG_SIGNATURE + b"body"
NOON = datetime(2026, 12, 14, 19, 0, tzinfo=timezone.utc)
CFG = ImageConfig(model="m/x", reserve_usd=0.25, run_cap_usd=10.0)


def ok_text(cost):
    usage = {} if cost is None else {"cost": cost}
    return json.dumps({"id": "gen-1", "data": [{"b64_json": base64.b64encode(PNG).decode(), "media_type": "image/png"}],
                       "usage": usage})


class FakePost:
    def __init__(self, cost=0.04):
        self.cost = cost
        self.calls = []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append(body)
        return 200, ok_text(self.cost)


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """ROOT is tmp_path/repo, a fresh ledger, a fake key and a fake HTTP post; returns (root, ledger, post)."""
    root = tmp_path / "repo"
    root.mkdir()
    ledger = Ledger(tmp_path / "ledger.sqlite", now=lambda: NOON)
    post = FakePost()
    monkeypatch.setattr(server, "ROOT", root)
    monkeypatch.setattr(server, "_paid_images", lambda: (CFG, ledger))
    monkeypatch.setattr(server, "_paid_env", lambda: {"OPENROUTER_API_KEY": "k"})
    monkeypatch.setattr(server, "httpx_post", post)
    monkeypatch.setattr(server, "_IMAGE_RUN", "run-test")
    return root, ledger, post


# --- image_generate (MCP tool) ------------------------------------------------

def test_image_generate_is_off_without_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server, "_paid_images", lambda: (None, object()))
    out = server.image_generate("a hat", "hat.png")
    assert out.startswith("image_generate: off")
    assert not (tmp_path / "hat.png").exists()


def test_image_generate_writes_inside_the_root_and_reports_the_cost(wired):
    root, ledger, post = wired
    (root / "refs").mkdir()
    (root / "refs" / "base.png").write_bytes(PNG)
    out = server.image_generate("a hat", "art/hat.png", references=["refs/base.png"], aspect_ratio="9:16",
                                background="transparent")
    assert (root / "art" / "hat.png").read_bytes() == PNG
    assert (root / "art" / "hat.png.json").exists()
    assert "wrote art/hat.png" in out
    assert "$0.04" in out
    assert post.calls[0]["aspect_ratio"] == "9:16" and post.calls[0]["background"] == "transparent"
    assert len(post.calls[0]["input_references"]) == 1
    assert ledger.run_total("run-test") == pytest.approx(0.04)
    assert ledger.spent_today() == 0.0


def test_image_generate_refuses_a_path_outside_the_root(wired):
    root, _, post = wired
    out = server.image_generate("x", "../escape.png")
    assert "failed" in out and post.calls == []


# --- image_run (CLI batch) ----------------------------------------------------

def write_jobs(root: Path, n: int) -> Path:
    p = root / "jobs" / "set.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"out": f"out/{i}.png", "prompt": f"p{i}"}) + "\n" for i in range(n)))
    return p


def test_image_run_writes_relative_to_the_jobs_file_and_resumes(wired):
    root, _, post = wired
    jobs = write_jobs(root, 3)
    (root / "jobs" / "out").mkdir()
    (root / "jobs" / "out" / "0.png").write_bytes(PNG)  # already done
    text = server.image_run(jobs)
    assert len(post.calls) == 2
    assert (root / "jobs" / "out" / "2.png").exists()
    assert "done 2" in text and "left 0" in text


def test_image_run_max_usd_overrides_the_run_cap(wired):
    root, ledger, post = wired
    post.cost = None  # each call keeps its $0.25 reservation
    jobs = write_jobs(root, 4)
    text = server.image_run(jobs, max_usd=0.5)
    assert len(post.calls) == 2
    assert "stopped: budget" in text and "left 2" in text
    assert ledger.pool_total("image") == pytest.approx(0.5)


def test_each_image_run_is_a_new_run(wired, monkeypatch):
    root, ledger, post = wired
    post.cost = None
    times = iter([datetime(2026, 12, 14, 19, 0, s, tzinfo=timezone.utc) for s in (1, 2)])
    monkeypatch.setattr(server, "_utcnow", lambda: next(times))
    server.image_run(write_jobs(root, 2), max_usd=0.25)
    assert len(post.calls) == 1
    server.image_run(root / "jobs" / "set.jsonl", max_usd=0.25)  # resumes with a fresh cap
    assert len(post.calls) == 2
    assert ledger.run_total("run-20261214T190001Z") == pytest.approx(0.25)
    assert ledger.run_total("run-20261214T190002Z") == pytest.approx(0.25)


def test_image_run_manual_writes_the_page_and_calls_nothing(wired):
    root, _, post = wired
    jobs = write_jobs(root, 2)
    text = server.image_run(jobs, manual=True)
    page = root / "jobs" / "set.jsonl.md"
    assert page.exists() and "## 1. out/0.png" in page.read_text()
    assert str(page) in text
    assert post.calls == []


def test_image_run_manual_works_without_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_paid_images", lambda: (None, object()))
    jobs = write_jobs(tmp_path, 1)
    server.image_run(jobs, manual=True)
    assert (tmp_path / "jobs" / "set.jsonl.md").exists()


def test_image_run_is_off_without_settings_unless_manual(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_paid_images", lambda: (None, object()))
    assert server.image_run(write_jobs(tmp_path, 1)).startswith("image run: off")


# --- pure text helpers --------------------------------------------------------

def test_image_status_line():
    assert image_status(None, 0.0, 0.0) == "images: off (no image_paid in settings)"
    assert image_status(CFG, 0.5, 3.25) == "images: m/x | this run $0.50 of $10.00 | to date $3.25"


def test_batch_summary_lists_the_outcome():
    rep = BatchReport(done=["a.png"], failed=[("b.png", "upstream: down")], stopped="budget: run cap reached",
                      spent_usd=0.04, left=2)
    text = batch_summary(rep, 0.29, 0.5)
    assert text.splitlines()[0] == "done 1, failed 1, left 2; this run $0.29 of $0.50"
    assert "stopped: budget: run cap reached" in text
    assert "failed b.png: upstream: down" in text
    assert "wrote a.png" in text
