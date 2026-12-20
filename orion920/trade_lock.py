"""Persistent single-active-trade lock for ORION-920 research/paper tracking.

No broker orders are placed. A confirmed research candidate is tracked as a
virtual trade using the model's suggested ask as its assumed entry.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .storage import connect


def init_trade_state() -> None:
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS trade_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                instrument_key TEXT NOT NULL,
                side TEXT NOT NULL,
                strike REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_price REAL NOT NULL,
                target1 REAL NOT NULL,
                target2 REAL NOT NULL,
                target3 REAL NOT NULL,
                opened_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                exit_price REAL,
                exit_reason TEXT,
                closed_at TEXT
            )
        """)
        con.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_orion_trade
            ON trade_state(status) WHERE status = 'ACTIVE'
        """)


def get_active_trade() -> dict[str, Any] | None:
    init_trade_state()
    with connect() as con:
        con.row_factory = __import__("sqlite3").Row
        row = con.execute(
            "SELECT * FROM trade_state WHERE status='ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def open_trade(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """Open only when no active trade exists; return active row either way."""
    init_trade_state()
    required = (
        "instrument_key", "side", "strike", "entry", "stop",
        "target1", "target2", "target3",
    )
    if any(candidate.get(key) is None for key in required):
        return get_active_trade()
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        active = con.execute(
            "SELECT id FROM trade_state WHERE status='ACTIVE' LIMIT 1"
        ).fetchone()
        if active is None:
            con.execute("""
                INSERT INTO trade_state (
                    instrument_key, side, strike, entry_price, stop_price,
                    target1, target2, target3, opened_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE')
            """, (
                str(candidate["instrument_key"]), str(candidate["side"]),
                float(candidate["strike"]), float(candidate["entry"]),
                float(candidate["stop"]), float(candidate["target1"]),
                float(candidate["target2"]), float(candidate["target3"]),
                datetime.now(timezone.utc).isoformat(),
            ))
    return get_active_trade()


def evaluate_exit(trade: dict[str, Any], bid_price: float | None,
                  quote_age_seconds: float | None) -> str | None:
    """Use a fresh bid (sell-side executable reference) to test SL or first target."""
    if bid_price is None or quote_age_seconds is None:
        return None
    if quote_age_seconds < 0 or quote_age_seconds > 15:
        return None
    bid = float(bid_price)
    if bid <= 0:
        return None
    # Conservative priority if a gap makes both levels appear crossed.
    if bid <= float(trade["stop_price"]):
        return "STOP_LOSS"
    if bid >= float(trade["target1"]):
        return "TARGET_1"
    return None


def close_trade(trade_id: int, exit_price: float, exit_reason: str) -> None:
    if exit_reason not in {"STOP_LOSS", "TARGET_1"}:
        raise ValueError("Unsupported trade exit reason")
    with connect() as con:
        con.execute("""
            UPDATE trade_state
            SET status='CLOSED', exit_price=?, exit_reason=?, closed_at=?
            WHERE id=? AND status='ACTIVE'
        """, (float(exit_price), exit_reason, datetime.now(timezone.utc).isoformat(),
              int(trade_id)))
