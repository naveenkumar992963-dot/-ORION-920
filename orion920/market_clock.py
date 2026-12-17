"""NSE regular and special trading-session clock."""
from __future__ import annotations

from datetime import date, datetime, time
from typing import Any

import pandas as pd

IST = "Asia/Kolkata"


def is_nse_market_open(now: Any, holidays: list[dict] | None = None) -> bool:
    """Return whether NSE is in its published session at the supplied instant.

    Uses the Upstox current-year holiday calendar, including special sessions.
    Normal sessions are weekdays 09:15–15:30 IST.
    """
    ts = pd.Timestamp(now)
    if ts.tzinfo is None:
        ts = ts.tz_localize(IST)
    else:
        ts = ts.tz_convert(IST)

    day = ts.date()
    day_rows = [row for row in (holidays or []) if str(row.get("date", "")) == day.isoformat()]
    if day_rows:
        row = day_rows[0]
        open_exchanges = row.get("open_exchanges") or []
        nse_open = next(
            (item for item in open_exchanges if str(item.get("exchange", "")).upper() == "NSE"),
            None,
        )
        if nse_open:
            try:
                start = pd.to_datetime(int(nse_open["start_time"]), unit="ms", utc=True).tz_convert(IST)
                end = pd.to_datetime(int(nse_open["end_time"]), unit="ms", utc=True).tz_convert(IST)
                return bool(start <= ts < end)
            except (KeyError, TypeError, ValueError, OverflowError):
                return False
        closed = {str(x).upper() for x in (row.get("closed_exchanges") or [])}
        if "NSE" in closed or str(row.get("holiday_type", "")).upper() == "TRADING_HOLIDAY":
            return False

    if ts.weekday() >= 5:
        return False
    return time(9, 15) <= ts.time().replace(tzinfo=None) < time(15, 30)
