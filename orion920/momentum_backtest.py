"""Historical event study for the ORION-920 early momentum watch.

This evaluates alerts using only information available at each completed 1-minute
bar. Future candles are used only to label outcomes, never to create the alert.
It measures NIFTY spot movement capture, not option P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Asia/Kolkata"


def run_momentum_event_study(data: pd.DataFrame, horizon_minutes: int = 10,
                             big_move_points: float = 30.0) -> dict:
    result = {"status": "INSUFFICIENT_DATA", "bars": 0, "alerts": 0,
              "big_moves": 0, "captured_moves": 0, "missed_moves": 0,
              "alert_precision_pct": None, "move_capture_pct": None,
              "events": pd.DataFrame(), "message": "Need more historical candles."}
    required = {"timestamp", "high", "low", "close"}
    if data is None or data.empty or not required.issubset(data.columns):
        return result
    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize(TZ)
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert(TZ)
    for c in ("high", "low", "close"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = (d.dropna(subset=["timestamp", "high", "low", "close"])
           .sort_values("timestamp").drop_duplicates("timestamp")
           .reset_index(drop=True))
    if len(d) < 40:
        return result
    d["session"] = d["timestamp"].dt.date
    alerts = []
    big_move_labels = []
    for i in range(25, len(d) - horizon_minutes):
        row = d.iloc[i]
        future = d.iloc[i + 1:i + 1 + horizon_minutes]
        if len(future) < horizon_minutes or not (future["timestamp"].dt.date == row["session"]).all():
            continue
        prior = d.iloc[i - 20:i]
        # Three completed one-minute intervals ending at this bar.
        base_close = float(d.iloc[i - 3]["close"])
        close = float(row["close"])
        if base_close <= 0 or close <= 0:
            continue
        move_pct = close / base_close - 1.0
        returns = np.log(d["close"].iloc[i - 20:i + 1] / d["close"].iloc[i - 20:i + 1].shift(1)).dropna()
        sigma = float(returns.std()) if len(returns) >= 10 else 0.0
        threshold = max(0.0010, 1.5 * sigma * np.sqrt(3.0))
        up = close > float(prior["high"].max()) or move_pct >= threshold
        down = close < float(prior["low"].min()) or move_pct <= -threshold
        alert_side = "UP" if up and not down else "DOWN" if down and not up else None

        future_up = float(future["high"].max() - close)
        future_down = float(close - future["low"].min())
        future_close_points = float(future.iloc[-1]["close"] - close)
        big_side = "UP" if future_up >= big_move_points and future_up >= future_down else (
            "DOWN" if future_down >= big_move_points and future_down > future_up else None
        )
        alerts.append({"timestamp": row["timestamp"], "alert_side": alert_side,
                       "move_3m_points": round(close - base_close, 2),
                       "future_up_points": round(future_up, 2),
                       "future_down_points": round(future_down, 2),
                       "future_close_points": round(future_close_points, 2),
                       "big_move_side": big_side,
                       "alert_hit": bool(alert_side and big_side == alert_side)})
    frame = pd.DataFrame(alerts)
    if frame.empty:
        return result
    # Count non-overlapping future big-move windows; repeated adjacent alerts
    # cannot inflate the denominator or the capture count.
    big_indices = frame.index[frame["big_move_side"].notna()].tolist()
    grouped = []
    last_end = -1
    for idx in big_indices:
        if idx > last_end:
            grouped.append(idx)
            last_end = idx + horizon_minutes - 1
    big_events = frame.loc[grouped].copy() if grouped else frame.iloc[0:0].copy()
    captured = 0
    missed_rows = []
    for _, event in big_events.iterrows():
        candidates = frame[(frame["timestamp"] <= event["timestamp"]) &
                           (frame["timestamp"] >= event["timestamp"] - pd.Timedelta(minutes=horizon_minutes))]
        found = candidates[candidates["alert_side"] == event["big_move_side"]]
        if not found.empty:
            captured += 1
        else:
            missed_rows.append(event)
    alert_rows = frame[frame["alert_side"].notna()]
    hits = int(alert_rows["alert_hit"].sum())
    precision = hits / len(alert_rows) * 100 if len(alert_rows) else None
    capture = captured / len(big_events) * 100 if len(big_events) else None
    result.update({
        "status": "COMPLETE", "bars": int(len(frame)),
        "alerts": int(len(alert_rows)), "big_moves": int(len(big_events)),
        "captured_moves": int(captured), "missed_moves": int(len(big_events) - captured),
        "alert_precision_pct": precision, "move_capture_pct": capture,
        "events": pd.DataFrame(missed_rows).tail(25),
        "message": (f"Historical spot event study: future {horizon_minutes}-minute excursion "
                    f"of at least {big_move_points:.0f} NIFTY points. Not an options P&L backtest.")
    })
    return result
