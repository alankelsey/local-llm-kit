"""Batch image runs (W14b): JSONL jobs, outputs inside a root, the run cap, resuming and the manual page."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from images import ImageConfig, ImageRequest, ImageResult, data_url, write_image
from openrouter import ProviderError

STOP_KINDS = frozenset({"budget", "no-key", "auth", "credits", "forbidden"})


@dataclass(frozen=True)
class Job:
    out: str
    prompt: str
    references: tuple[str, ...] = ()
    aspect_ratio: str | None = None
    background: str | None = None
    markup: str | None = None


@dataclass
class BatchReport:
    done: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    stopped: str | None = None
    spent_usd: float = 0.0
    left: int = 0


def load_jobs(path: Path) -> list[Job]:
    """Parse a JSONL file into a list of Job objects, skipping blanks and comments."""
    jobs: list[Job] = []
    for n, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError) as e:
            raise ValueError(f"line {n}: bad JSON: {e}") from None
        if not isinstance(obj, dict):
            raise ValueError(f"line {n}: expected a JSON object")
        out = obj.get("out")
        if not isinstance(out, str) or not out:
            raise ValueError(f"line {n}: missing or empty 'out'")
        prompt = obj.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"line {n}: missing or empty 'prompt'")
        references_raw = obj.get("references", [])
        if not isinstance(references_raw, list) or not all(isinstance(r, str) for r in references_raw):
            raise ValueError(f"line {n}: 'references' must be a list of strings")
        aspect_ratio = obj.get("aspect_ratio")
        if aspect_ratio is not None and not isinstance(aspect_ratio, str):
            raise ValueError(f"line {n}: 'aspect_ratio' must be a string")
        background = obj.get("background")
        if background is not None and not isinstance(background, str):
            raise ValueError(f"line {n}: 'background' must be a string")
        markup = obj.get("markup")
        if markup is not None and not isinstance(markup, str):
            raise ValueError(f"line {n}: 'markup' must be a string")
        jobs.append(
            Job(
                out=out,
                prompt=prompt,
                references=tuple(references_raw),
                aspect_ratio=aspect_ratio,
                background=background,
                markup=markup,
            )
        )
    return jobs


def resolve_inside(root: Path, rel: str) -> Path:
    """Resolve *rel* against *root*, refusing paths that escape the root."""
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"outside the root: {rel}")
    return p


def pending(jobs: list[Job], root: Path) -> list[Job]:
    """Return jobs whose output file does not yet exist (order preserved)."""
    return [j for j in jobs if not (root / j.out).exists()]


def run_id(now: datetime) -> str:
    """Format a UTC datetime as a run identifier string."""
    return "run-" + now.strftime("%Y%m%dT%H%M%SZ")


def run_batch(
    jobs: list[Job],
    root: Path,
    gen: Callable[[ImageRequest], ImageResult],
    cfg: ImageConfig,
) -> BatchReport:
    """Execute image jobs in order, stopping on account-level errors."""
    report = BatchReport()
    for job in jobs:
        # Step 1: resolve paths and build the request.
        try:
            out = resolve_inside(root, job.out)
            refs = tuple(data_url(resolve_inside(root, r)) for r in job.references)
            markup = data_url(resolve_inside(root, job.markup)) if job.markup else None
            req = ImageRequest(
                prompt=job.prompt,
                references=refs,
                aspect_ratio=job.aspect_ratio,
                background=job.background,
                markup=markup,
            )
        except (ValueError, OSError) as e:
            report.failed.append((job.out, str(e)))
            continue

        # Step 2: call the generator.
        try:
            result = gen(req)
        except ProviderError as e:
            if e.kind in STOP_KINDS:
                report.stopped = str(e)
                break
            report.failed.append((job.out, str(e)))
            continue

        # Step 3: write image + sidecar (the image is paid for even if writing fails).
        report.spent_usd += result.cost_usd if result.cost_usd is not None else cfg.reserve_usd
        try:
            meta = {
                "model": cfg.model,
                "prompt": job.prompt,
                "references": list(job.references),
                "aspect_ratio": job.aspect_ratio,
                "background": job.background,
                "markup": job.markup,
                "resolution": cfg.resolution,
            }
            write_image(out, result, meta)
        except ValueError as e:
            report.failed.append((job.out, str(e)))
            continue

        report.done.append(job.out)

    report.left = len(jobs) - len(report.done)
    return report


def manual_page(jobs: list[Job]) -> str:
    """Render a Markdown page listing each job for manual image generation."""
    parts: list[str] = [f"# Image jobs ({len(jobs)})\n\nSave each result under its path.\n\n"]
    for i, job in enumerate(jobs, start=1):
        parts.append(f"## {i}. {job.out}\n\n")
        if job.references:
            parts.append(f"- references: {', '.join(job.references)}\n")
        if job.aspect_ratio is not None:
            parts.append(f"- aspect ratio: {job.aspect_ratio}\n")
        if job.background is not None:
            parts.append(f"- background: {job.background}\n")
        if job.markup is not None:
            parts.append(f"- markup: {job.markup}\n")
        parts.append("\n")
        parts.append("```text\n" + job.prompt + "\n```\n\n")
    return "".join(parts)


def batch_summary(report: BatchReport, run_spent_usd: float, cap_usd: float) -> str:
    """Human-readable summary of a batch run."""
    lines = [
        f"done {len(report.done)}, failed {len(report.failed)}, left {report.left}; this run ${run_spent_usd:.2f} of ${cap_usd:.2f}"
    ]
    if report.stopped is not None:
        lines.append(f"stopped: {report.stopped}")
    for out, err in report.failed:
        lines.append(f"failed {out}: {err}")
    for out in report.done:
        lines.append(f"wrote {out}")
    return "\n".join(lines)
