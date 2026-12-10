"""Contract tests for ledger.py (R2b / W06): the shared OpenRouter spending ledger."""

import sqlite3
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ledger import DAY_TZ, Ledger, estimate_cost_usd  # noqa: E402

# 2026-12-10 12:00 in Boise (MST, UTC-7) = 19:00 UTC
NOON = datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t: datetime = NOON):
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def make(tmp_path, cap=5.0, clock=None) -> Ledger:
    return Ledger(tmp_path / "ledger.sqlite", cap_usd=cap, now=clock or Clock())


# --- estimate_cost_usd --------------------------------------------------------

def test_estimate_cost_uses_per_million_prices():
    assert estimate_cost_usd(1_000_000, 0, 1.0, 2.0) == pytest.approx(1.0)
    assert estimate_cost_usd(1000, 500, 1.0, 2.0) == pytest.approx(0.001 + 0.001)
    assert estimate_cost_usd(0, 0, 1.0, 2.0) == 0.0


def test_day_timezone_is_boise():
    assert DAY_TZ == "America/Boise"


# --- reserve / settle ---------------------------------------------------------

def test_reserve_within_cap_returns_id_and_counts_immediately(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(2.0, "chat")
    assert isinstance(rid, str) and rid
    assert led.spent_today() == pytest.approx(2.0)
    assert led.remaining() == pytest.approx(3.0)


def test_reserve_exactly_to_cap_ok_and_one_cent_over_refused(tmp_path):
    led = make(tmp_path)
    assert led.reserve(5.0, "chat") is not None
    assert led.reserve(0.01, "chat") is None
    led2 = make(tmp_path / "b")
    assert led2.reserve(5.01, "chat") is None
    assert led2.spent_today() == 0.0


def test_zero_or_negative_reservation_is_rejected(tmp_path):
    led = make(tmp_path)
    with pytest.raises(ValueError):
        led.reserve(0.0, "chat")
    with pytest.raises(ValueError):
        led.reserve(-1.0, "chat")


def test_settle_with_actual_cost_replaces_reservation(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(2.0, "chat")
    led.settle(rid, 0.25)
    assert led.spent_today() == pytest.approx(0.25)
    assert led.reserve(4.75, "chat") is not None


def test_settle_unknown_cost_keeps_the_reservation(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(2.0, "chat")
    led.settle(rid, None)
    assert led.spent_today() == pytest.approx(2.0)


def test_settle_above_reservation_counts_the_actual(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(1.0, "chat")
    led.settle(rid, 1.5)
    assert led.spent_today() == pytest.approx(1.5)


def test_settle_twice_does_not_change_anything(tmp_path):
    led = make(tmp_path)
    rid = led.reserve(2.0, "chat")
    led.settle(rid, 0.5)
    led.settle(rid, 0.1)
    led.settle(rid, None)
    assert led.spent_today() == pytest.approx(0.5)


def test_settle_unknown_id_raises(tmp_path):
    with pytest.raises(KeyError):
        make(tmp_path).settle("nope", 1.0)


# --- durability ---------------------------------------------------------------

def test_open_reservation_survives_restart(tmp_path):
    led = make(tmp_path)
    led.reserve(3.0, "chat")            # process "crashes" before settle
    led2 = make(tmp_path)
    assert led2.spent_today() == pytest.approx(3.0)
    assert led2.reserve(2.5, "coder") is None


def test_settle_from_another_instance(tmp_path):
    rid = make(tmp_path).reserve(3.0, "chat")
    make(tmp_path).settle(rid, 1.0)
    assert make(tmp_path).spent_today() == pytest.approx(1.0)


def test_file_is_created_with_parent_dirs(tmp_path):
    led = Ledger(tmp_path / "a" / "b" / "ledger.sqlite", now=Clock())
    led.reserve(1.0, "chat")
    assert (tmp_path / "a" / "b" / "ledger.sqlite").exists()


def test_default_cap_is_five_dollars(tmp_path):
    led = Ledger(tmp_path / "l.sqlite", now=Clock())
    assert led.remaining() == pytest.approx(5.0)


# --- daily rollover -----------------------------------------------------------

def test_rollover_at_boise_midnight_not_utc_midnight(tmp_path):
    clock = Clock(datetime(2026, 12, 10, 23, 30, tzinfo=timezone.utc))   # 16:30 Boise, Dec 10
    led = make(tmp_path, clock=clock)
    led.reserve(5.0, "chat")
    clock.t = datetime(2026, 12, 11, 6, 59, tzinfo=timezone.utc)          # 23:59 Boise, still Dec 10
    assert led.reserve(0.01, "chat") is None
    clock.t = datetime(2026, 12, 11, 7, 0, tzinfo=timezone.utc)           # 00:00 Boise, Dec 11
    assert led.spent_today() == 0.0
    assert led.reserve(5.0, "chat") is not None


def test_settle_after_midnight_counts_on_reservation_day(tmp_path):
    clock = Clock(datetime(2026, 12, 11, 6, 59, tzinfo=timezone.utc))     # Dec 10 Boise
    led = make(tmp_path, clock=clock)
    rid = led.reserve(4.0, "chat")
    clock.t = datetime(2026, 12, 11, 7, 1, tzinfo=timezone.utc)           # Dec 11 Boise
    led.settle(rid, 1.0)
    assert led.spent_today() == 0.0


# --- concurrency --------------------------------------------------------------

def test_concurrent_reservations_never_exceed_cap(tmp_path):
    path = tmp_path / "ledger.sqlite"
    Ledger(path, now=Clock()).remaining()     # create schema first
    results: list[str | None] = []
    lock = threading.Lock()

    def worker():
        led = Ledger(path, cap_usd=5.0, now=Clock())
        for _ in range(10):
            rid = led.reserve(0.3, "chat")
            with lock:
                results.append(rid)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    granted = [r for r in results if r]
    assert len(granted) == 16                # 16 * 0.3 = 4.8 <= 5 < 17 * 0.3
    assert Ledger(path, now=Clock()).spent_today() == pytest.approx(4.8)


def test_rows_record_caller(tmp_path):
    led = make(tmp_path)
    led.reserve(1.0, "esp32")
    with sqlite3.connect(tmp_path / "ledger.sqlite") as db:
        assert db.execute("select caller from reservations").fetchall() == [("esp32",)]
