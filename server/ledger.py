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


def pool_for(caller: str) -> str:
    """Return the spending pool name for a caller."""
    return "image" if caller == "image" else "text"


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS reservations ("
    " id TEXT PRIMARY KEY,"
    " day TEXT NOT NULL,"
    " caller TEXT NOT NULL,"
    " reserved REAL NOT NULL,"
    " actual REAL,"
    " settled INTEGER NOT NULL DEFAULT 0,"
    " created TEXT NOT NULL,"
    " pool TEXT NOT NULL DEFAULT 'text',"
    " run TEXT)"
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
    """Sum of effective costs for the text pool on a given day."""
    row = db.execute(
        "SELECT COALESCE(SUM(CASE WHEN settled = 1 AND actual IS NOT NULL"
        " THEN actual ELSE reserved END), 0)"
        " FROM reservations WHERE day = ? AND pool = 'text'",
        (day,),
    ).fetchone()
    return float(row[0]) if row else 0.0


def _effective_sum(db: sqlite3.Connection, where: str, args: tuple) -> float:
    """Effective sum of rows matching *where* with the given *args*."""
    row = db.execute(
        "SELECT COALESCE(SUM(CASE WHEN settled = 1 AND actual IS NOT NULL"
        " THEN actual ELSE reserved END), 0)"
        f" FROM reservations WHERE {where}",
        args,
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
        cols = {r[1] for r in db.execute("PRAGMA table_info(reservations)")}
        for name, ddl in (("pool", "pool TEXT NOT NULL DEFAULT 'text'"), ("run", "run TEXT")):
            if name not in cols:
                try:
                    db.execute(f"ALTER TABLE reservations ADD COLUMN {ddl}")
                except sqlite3.OperationalError as e:  # another process added it first
                    if "duplicate column" not in str(e):
                        raise
        return db

    # -- public API -----------------------------------------------------------

    def reserve(
        self,
        amount_usd: float,
        caller: str,
        run: str | None = None,
        run_cap_usd: float | None = None,
    ) -> str | None:
        """Reserve *amount_usd* against the appropriate pool.  Returns a reservation id or None."""
        if amount_usd <= 0:
            raise ValueError(f"amount_usd must be positive, got {amount_usd!r}")
        if run_cap_usd is not None and not run:
            raise ValueError("run_cap_usd requires a run id")
        with closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                pool = pool_for(caller)
                day = day_key(self.now())
                if pool == "text":
                    total = _day_total(db, day)
                    if total + amount_usd > self.cap_usd + _EPS:
                        db.execute("ROLLBACK")
                        return None
                else:
                    if run_cap_usd is not None:
                        rt = _effective_sum(db, "run = ?", (run,))
                        if rt + amount_usd > run_cap_usd + _EPS:
                            db.execute("ROLLBACK")
                            return None
                rid = uuid.uuid4().hex
                db.execute(
                    "INSERT INTO reservations"
                    " (id, day, caller, reserved, actual, settled, created, pool, run)"
                    " VALUES (?, ?, ?, ?, NULL, 0, ?, ?, ?)",
                    (rid, day, caller, amount_usd, self.now().isoformat(), pool, run),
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

    def run_total(self, run: str) -> float:
        """Effective sum of all reservations belonging to *run*."""
        with closing(self._connect()) as db:
            return _effective_sum(db, "run = ?", (run,))

    def pool_total(self, pool: str) -> float:
        """All-time effective sum of all reservations in *pool*."""
        with closing(self._connect()) as db:
            return _effective_sum(db, "pool = ?", (pool,))
