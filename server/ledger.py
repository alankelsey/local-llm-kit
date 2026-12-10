"""Shared spending ledger backed by a single SQLite file (R2b / W06)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

DAY_TZ = "America/Boise"
DEFAULT_CAP_USD = 5.0
_EPS = 1e-9

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS reservations ("
    " id TEXT PRIMARY KEY,"
    " day TEXT NOT NULL,"
    " caller TEXT NOT NULL,"
    " reserved REAL NOT NULL,"
    " actual REAL,"
    " settled INTEGER NOT NULL DEFAULT 0,"
    " created TEXT NOT NULL)"
)


def estimate_cost_usd(
    prompt_tokens: int, max_tokens: int, prompt_per_m: float, completion_per_m: float
) -> float:
    """Return the estimated cost in USD for a single API call."""
    return (prompt_tokens * prompt_per_m + max_tokens * completion_per_m) / 1_000_000


def day_key(now: datetime) -> str:
    """Return the ISO date string for *now* in the Boise timezone."""
    return now.astimezone(ZoneInfo(DAY_TZ)).date().isoformat()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _day_total(db: sqlite3.Connection, day: str) -> float:
    """Sum of effective costs (actual if settled with known cost, else reserved)."""
    row = db.execute(
        "SELECT COALESCE(SUM(CASE WHEN settled = 1 AND actual IS NOT NULL"
        " THEN actual ELSE reserved END), 0)"
        " FROM reservations WHERE day = ?",
        (day,),
    ).fetchone()
    return float(row[0]) if row else 0.0


class Ledger:
    """A per-day spending cap enforced via a shared SQLite file."""

    def __init__(
        self,
        path: Path,
        cap_usd: float = DEFAULT_CAP_USD,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.path = path
        self.cap_usd = cap_usd
        self.now = now

    # -- internals ------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute(_SCHEMA)
        return db

    # -- public API -----------------------------------------------------------

    def reserve(self, amount_usd: float, caller: str) -> str | None:
        """Reserve *amount_usd* against today's cap.  Returns a reservation id or None."""
        if amount_usd <= 0:
            raise ValueError(f"amount_usd must be positive, got {amount_usd!r}")
        with closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                day = day_key(self.now())
                total = _day_total(db, day)
                if total + amount_usd > self.cap_usd + _EPS:
                    db.execute("ROLLBACK")
                    return None
                rid = uuid.uuid4().hex
                db.execute(
                    "INSERT INTO reservations"
                    " (id, day, caller, reserved, actual, settled, created)"
                    " VALUES (?, ?, ?, ?, NULL, 0, ?)",
                    (rid, day, caller, amount_usd, self.now().isoformat()),
                )
                db.execute("COMMIT")
                return rid
            except Exception:
                try:
                    db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def settle(self, rid: str, actual_usd: float | None) -> None:
        """Mark reservation *rid* as settled with the given actual cost (or unknown)."""
        with closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT settled FROM reservations WHERE id = ?", (rid,)
                ).fetchone()
                if row is None:
                    db.execute("ROLLBACK")
                    raise KeyError(rid)
                if row[0] == 1:
                    # Already settled — idempotent no-op.
                    db.execute("ROLLBACK")
                    return
                db.execute(
                    "UPDATE reservations SET actual = ?, settled = 1 WHERE id = ?",
                    (actual_usd, rid),
                )
                db.execute("COMMIT")
            except Exception:
                try:
                    db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def spent_today(self) -> float:
        """Total effective spend for the current Boise day."""
        with closing(self._connect()) as db:
            return _day_total(db, day_key(self.now()))

    def remaining(self) -> float:
        """How much of today's cap is still available (never negative)."""
        return max(0.0, self.cap_usd - self.spent_today())
