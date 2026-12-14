"""Contract tests for the ledger's spending pools (W14): image spend has its own run caps, apart from the text day cap."""

import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ledger import Ledger, pool_for  # noqa: E402

NOON = datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)

OLD_SCHEMA = (
    "CREATE TABLE reservations ("
    " id TEXT PRIMARY KEY, day TEXT NOT NULL, caller TEXT NOT NULL, reserved REAL NOT NULL,"
    " actual REAL, settled INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL)"
)


def make(tmp_path, cap=5.0) -> Ledger:
    return Ledger(tmp_path / "ledger.sqlite", cap_usd=cap, now=lambda: NOON)


def test_pool_for_maps_only_the_image_caller_to_the_image_pool():
    assert pool_for("image") == "image"
    for caller in ("coder", "review", "chat", "anything"):
        assert pool_for(caller) == "text"


def test_image_spend_does_not_count_against_the_text_day_cap(tmp_path):
    led = make(tmp_path, cap=1.0)
    for _ in range(8):
        assert led.reserve(0.25, "image", run="r1") is not None  # $2 of images, over the $1 text cap
    assert led.spent_today() == pytest.approx(0.0)
    assert led.remaining() == pytest.approx(1.0)
    assert led.reserve(1.0, "coder") is not None


def test_a_full_text_day_does_not_block_images(tmp_path):
    led = make(tmp_path, cap=1.0)
    assert led.reserve(1.0, "chat") is not None
    assert led.reserve(0.01, "coder") is None
    assert led.reserve(0.25, "image", run="r1") is not None


def test_image_reservations_stop_at_the_run_cap(tmp_path):
    led = make(tmp_path)
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=0.5) is not None
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=0.5) is not None  # exactly at the cap
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=0.5) is None
    assert led.run_total("r1") == pytest.approx(0.5)


def test_a_new_run_gets_a_fresh_cap(tmp_path):
    led = make(tmp_path)
    assert led.reserve(0.5, "image", run="r1", run_cap_usd=0.5) is not None
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=0.5) is None
    assert led.reserve(0.25, "image", run="r2", run_cap_usd=0.5) is not None
    assert led.run_total("r2") == pytest.approx(0.25)


def test_the_run_total_uses_settled_actual_costs(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(0.25, "image", run="r1", run_cap_usd=0.3)
    led.settle(rid, 0.04)
    assert led.run_total("r1") == pytest.approx(0.04)
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=0.3) is not None  # 0.04 + 0.25 <= 0.30


def test_image_reservations_have_no_day_cap_without_a_run_cap(tmp_path):
    led = make(tmp_path, cap=0.1)
    for _ in range(40):
        assert led.reserve(0.25, "image", run="r1") is not None
    assert led.pool_total("image") == pytest.approx(10.0)


def test_a_run_cap_needs_a_run_id(tmp_path):
    led = make(tmp_path)
    with pytest.raises(ValueError):
        led.reserve(0.25, "image", run_cap_usd=1.0)


def test_pool_total_is_all_time_per_pool(tmp_path):
    led = make(tmp_path)
    led.settle(led.reserve(0.25, "image", run="r1"), 0.05)
    led.reserve(0.10, "image", run="r2")  # open: counts the reservation
    led.settle(led.reserve(0.30, "chat"), 0.02)
    assert led.pool_total("image") == pytest.approx(0.15)
    assert led.pool_total("text") == pytest.approx(0.02)
    assert led.run_total("missing") == 0.0


def test_rows_record_pool_and_run(tmp_path):
    led = make(tmp_path)
    led.reserve(0.25, "image", run="r9")
    led.reserve(0.01, "review")
    with sqlite3.connect(tmp_path / "ledger.sqlite") as db:
        rows = sorted(db.execute("SELECT caller, pool, run FROM reservations").fetchall())
    assert rows == [("image", "image", "r9"), ("review", "text", None)]


def test_an_old_ledger_file_is_migrated_and_keeps_its_rows_as_text(tmp_path):
    path = tmp_path / "ledger.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(OLD_SCHEMA)
        db.execute(
            "INSERT INTO reservations VALUES ('old', '2026-12-10', 'coder', 0.5, 0.4, 1, '2026-12-10T19:00:00+00:00')"
        )
    led = Ledger(path, cap_usd=5.0, now=lambda: NOON)
    assert led.spent_today() == pytest.approx(0.4)
    assert led.pool_total("text") == pytest.approx(0.4)
    assert led.reserve(0.25, "image", run="r1", run_cap_usd=1.0) is not None
    assert led.pool_total("image") == pytest.approx(0.25)
    assert led.spent_today() == pytest.approx(0.4)
