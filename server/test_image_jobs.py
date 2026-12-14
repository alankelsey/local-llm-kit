"""Contract tests for image_jobs.py (W14b): batch image runs from a JSONL file, the run cap, resuming, and the manual page."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from image_jobs import Job, load_jobs, manual_page, pending, resolve_inside, run_batch, run_id  # noqa: E402
from images import PNG_SIGNATURE, ImageConfig, ImageRequest, ImageResult  # noqa: E402
from openrouter import ProviderError  # noqa: E402

PNG = PNG_SIGNATURE + b"body"
NOON = datetime(2026, 12, 14, 19, 5, 9, tzinfo=timezone.utc)
CFG = ImageConfig(model="m/x", reserve_usd=0.25, run_cap_usd=1.0)


def jobs_file(tmp_path, *lines) -> Path:
    p = tmp_path / "jobs.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p


class FakeGen:
    """Stands in for generate_image: returns results or raises the queued errors in order."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests: list[ImageRequest] = []

    def __call__(self, req: ImageRequest) -> ImageResult:
        self.requests.append(req)
        o = self.outcomes.pop(0) if self.outcomes else 0.04
        if isinstance(o, Exception):
            raise o
        return ImageResult(id=f"gen-{len(self.requests)}", data=PNG, media_type="image/png", cost_usd=o)


# --- loading ------------------------------------------------------------------

def test_load_jobs_reads_each_line_and_skips_blanks_and_comments(tmp_path):
    p = jobs_file(
        tmp_path,
        '{"out": "a/hat.png", "prompt": "a hat"}',
        "",
        "# a comment",
        '{"out": "b.png", "prompt": "pants", "references": ["refs/base.png"], "aspect_ratio": "9:16",'
        ' "background": "transparent", "markup": "refs/mask.png"}',
    )
    assert load_jobs(p) == [
        Job(out="a/hat.png", prompt="a hat"),
        Job(out="b.png", prompt="pants", references=("refs/base.png",), aspect_ratio="9:16",
            background="transparent", markup="refs/mask.png"),
    ]


@pytest.mark.parametrize("line", ["not json", '{"prompt": "no out"}', '{"out": "a.png"}', '{"out": "", "prompt": "x"}',
                                  '{"out": "a.png", "prompt": "x", "references": "one.png"}', "[1, 2]"])
def test_load_jobs_names_the_bad_line(tmp_path, line):
    p = jobs_file(tmp_path, '{"out": "ok.png", "prompt": "x"}', line)
    with pytest.raises(ValueError, match="line 2"):
        load_jobs(p)


def test_resolve_inside_refuses_paths_outside_the_root(tmp_path):
    assert resolve_inside(tmp_path, "a/b.png") == (tmp_path / "a" / "b.png").resolve()
    for bad in ("../x.png", "/etc/x.png", "a/../../x.png"):
        with pytest.raises(ValueError):
            resolve_inside(tmp_path, bad)


def test_pending_skips_jobs_whose_output_exists(tmp_path):
    (tmp_path / "done.png").write_bytes(PNG)
    jobs = [Job(out="done.png", prompt="x"), Job(out="todo.png", prompt="y")]
    assert pending(jobs, tmp_path) == [Job(out="todo.png", prompt="y")]


def test_run_id_is_a_utc_timestamp():
    assert run_id(NOON) == "run-20261214T190509Z"


# --- run_batch ----------------------------------------------------------------

def test_run_batch_writes_each_image_with_a_sidecar_and_sums_the_cost(tmp_path):
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "base.png").write_bytes(PNG)
    jobs = [Job(out="out/a.png", prompt="a", references=("refs/base.png",), aspect_ratio="9:16"),
            Job(out="out/b.png", prompt="b", background="transparent")]
    gen = FakeGen(0.04, 0.05)
    rep = run_batch(jobs, tmp_path, gen, CFG)
    assert rep.done == ["out/a.png", "out/b.png"]
    assert rep.failed == [] and rep.stopped is None and rep.left == 0
    assert rep.spent_usd == pytest.approx(0.09)
    assert (tmp_path / "out" / "a.png").read_bytes() == PNG
    meta = json.loads((tmp_path / "out" / "a.png.json").read_text())
    assert meta["model"] == "m/x" and meta["prompt"] == "a" and meta["references"] == ["refs/base.png"]
    assert meta["cost_usd"] == 0.04 and meta["id"] == "gen-1"
    assert gen.requests[0].references[0].startswith("data:image/png;base64,")
    assert gen.requests[0].aspect_ratio == "9:16"
    assert gen.requests[1].background == "transparent"


def test_run_batch_counts_an_unknown_cost_at_the_reservation(tmp_path):
    rep = run_batch([Job(out="a.png", prompt="a")], tmp_path, FakeGen(None), CFG)
    assert rep.spent_usd == pytest.approx(0.25)


def test_run_batch_stops_at_the_run_cap_and_leaves_the_rest(tmp_path):
    jobs = [Job(out=f"{i}.png", prompt=str(i)) for i in range(4)]
    gen = FakeGen(0.04, ProviderError("budget", "run cap reached"))
    rep = run_batch(jobs, tmp_path, gen, CFG)
    assert rep.done == ["0.png"]
    assert rep.stopped == "budget: run cap reached"
    assert rep.left == 3
    assert len(gen.requests) == 2


@pytest.mark.parametrize("kind", ["no-key", "auth", "credits", "forbidden"])
def test_run_batch_stops_on_account_errors(tmp_path, kind):
    jobs = [Job(out=f"{i}.png", prompt=str(i)) for i in range(3)]
    rep = run_batch(jobs, tmp_path, FakeGen(ProviderError(kind, "x")), CFG)
    assert rep.done == [] and rep.left == 3 and rep.stopped.startswith(kind)


def test_run_batch_records_other_failures_and_goes_on(tmp_path):
    jobs = [Job(out="a.png", prompt="a"), Job(out="b.png", prompt="b")]
    rep = run_batch(jobs, tmp_path, FakeGen(ProviderError("upstream", "down"), 0.04), CFG)
    assert rep.failed == [("a.png", "upstream: down")]
    assert rep.done == ["b.png"] and rep.stopped is None
    assert rep.left == 1  # the failed job is still to do
    assert not (tmp_path / "a.png").exists()


def test_run_batch_refuses_an_output_outside_the_root_without_calling(tmp_path):
    gen = FakeGen()
    rep = run_batch([Job(out="../escape.png", prompt="x")], tmp_path, gen, CFG)
    assert gen.requests == []
    assert rep.failed and rep.failed[0][0] == "../escape.png"


def test_run_batch_reports_a_missing_reference_as_a_failure(tmp_path):
    gen = FakeGen()
    rep = run_batch([Job(out="a.png", prompt="x", references=("refs/missing.png",))], tmp_path, gen, CFG)
    assert gen.requests == [] and rep.failed[0][0] == "a.png"


# --- manual page --------------------------------------------------------------

def test_manual_page_lists_each_pending_job_with_its_prompt_and_references(tmp_path):
    (tmp_path / "done.png").write_bytes(PNG)
    jobs = [Job(out="done.png", prompt="old"),
            Job(out="avatar/bro/south/body.png", prompt="Redraw the man\nas a base body", references=("assets/a.png",),
                aspect_ratio="9:16", background="transparent")]
    page = manual_page(pending(jobs, tmp_path))
    assert "done.png" not in page
    assert "## 1. avatar/bro/south/body.png" in page
    assert "assets/a.png" in page
    assert "Redraw the man\nas a base body" in page
    assert "9:16" in page and "transparent" in page
