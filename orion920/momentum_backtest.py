"""Leak-aware historical event study for ORION-920 momentum alerts.

Alerts use only completed bars at or before their timestamp. Future bars are used
only to label outcomes. Only fully contiguous one-minute windows within one
regular trading session are eligible. This is a NIFTY spot study, not option P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Asia/Kolkata"


def _contiguous_one_minute(frame: pd.DataFrame) -> bool:
    if len(frame) < 2:
        return True
    delta = frame["timestamp"].diff().dropna()
    return bool((delta == pd.Timedelta(minutes=1)).all())


def run_momentum_event_study(data: pd.DataFrame, horizon_minutes: int = 10,
                             big_move_points: float = 30.0) -> dict:
    result = {"status": "INSUFFICIENT_DATA", "bars": 0, "alerts": 0,
              "big_moves": 0, "captured_moves": 0, "missed_moves": 0,
              "alert_precision_pct": None, "move_capture_pct": None,
              "events": pd.DataFrame(), "message": "Need more historical candles."}
    required = {"timestamp", "high", "low", "close"}
    if (data is None or data.empty or not required.issubset(data.columns)
            or not isinstance(horizon_minutes, int) or horizon_minutes < 1
            or big_move_points <= 0):
        return result

    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize(TZ)
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert(TZ)
    for col in ("high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = (d.dropna(subset=["timestamp", "high", "low", "close"])
           .sort_values("timestamp").drop_duplicates("timestamp")
           .reset_index(drop=True))
    if len(d) < max(40, 21 + horizon_minutes):
        return result

    d["session"] = d["timestamp"].dt.date
    rows = []
    for i in range(20, len(d) - horizon_minutes):
        row = d.iloc[i]
        history = d.iloc[i - 20:i + 1]
        future = d.iloc[i + 1:i + 1 + horizon_minutes]
        # No signal or outcome may bridge missing minutes or an overnight boundary.
        complete_window = d.iloc[i - 20:i + 1 + horizon_minutes]
        local_time = row["timestamp"].tz_convert(TZ)
        minute_of_day = local_time.hour * 60 + local_time.minute
        # Restrict analysis to the NSE regular session and require every
        # minute across the history-to-outcome boundary to be present.
        if (len(future) != horizon_minutes
                or not (history["session"] == row["session"]).all()
                or not (future["session"] == row["session"]).all()
                or not (minute_of_day >= 9 * 60 + 15 and minute_of_day < 15 * 60 + 30)
                or not _contiguous_one_minute(complete_window)):
            continue

        prior = d.iloc[i - 20:i]
        base_close = float(d.iloc[i - 3]["close"])
        close = float(row["close"])
        if base_close <= 0 or close <= 0:
            continue
        move_pct = close / base_close - 1.0
        closes = history["close"].astype(float)
        returns = np.log(closes / closes.shift(1)).dropna()
        sigma = float(returns.std()) if len(returns) >= 10 else 0.0
        threshold = max(0.0010, 1.5 * sigma * np.sqrt(3.0))
        up = close > float(prior["high"].max()) or move_pct >= threshold
        down = close < float(prior["low"].min()) or move_pct <= -threshold
        side = "UP" if up and not down else "DOWN" if down and not up else None

        excursion_up = float(future["high"].max() - close)
        excursion_down = float(close - future["low"].min())
        outcome = ("UP" if excursion_up >= big_move_points and excursion_up >= excursion_down
                   else "DOWN" if excursion_down >= big_move_points and excursion_down > excursion_up
                   else None)
        rows.append({"timestamp": row["timestamp"], "alert_side": side,
                     "future_up_points": excursion_up,
                     "future_down_points": excursion_down,
                     "big_move_side": outcome,
                     "alert_hit": bool(side is not None and side == outcome)})

    frame = pd.DataFrame(rows)
    if frame.empty:
        return result

    # Merge overlapping forward-label windows by their actual timestamps.
    # A cluster is one market move, regardless of how many adjacent bars label it.
    candidates = frame[frame["big_move_side"].notna()].sort_values("timestamp")
    events = []
    for _, candidate in candidates.iterrows():
        start = candidate["timestamp"]
        if not events or start > events[-1]["window_end"]:
            events.append({"timestamp": start, "big_move_side": candidate["big_move_side"],
                           "window_end": start + pd.Timedelta(minutes=horizon_minutes)})
        else:
            # Keep the first event anchor; do not let repeated labels inflate count.
            if candidate["big_move_side"] != events[-1]["big_move_side"]:
                events[-1]["conflicting_labels"] = True

    captured = 0
    missed = []
    for event in events:
        start = event["timestamp"]
        prior_alerts = frame[(frame["timestamp"] >= start - pd.Timedelta(minutes=horizon_minutes))
                             & (frame["timestamp"] <= start)]
        found = prior_alerts[prior_alerts["alert_side"] == event["big_move_side"]]
        if len(found):
            captured += 1
        else:
            missed.append(event)

    alert_rows = frame[frame["alert_side"].notna()]
    hits = int(alert_rows["alert_hit"].sum())
    precision = hits / len(alert_rows) * 100 if len(alert_rows) else None
    capture = captured / len(events) * 100 if events else None
    result.update({
        "status": "COMPLETE", "bars": int(len(frame)),
        "alerts": int(len(alert_rows)), "big_moves": len(events),
        "captured_moves": int(captured), "missed_moves": len(events) - captured,
        "alert_precision_pct": precision, "move_capture_pct": capture,
        "events": pd.DataFrame(missed).tail(25),
        "message": (f"Contiguous one-minute spot event study: future {horizon_minutes}-minute "
                    f"excursion of at least {big_move_points:.0f} NIFTY points. "
                    "Overlapping labels are merged by timestamp. Not an options P&L backtest.")
    })
    return result
