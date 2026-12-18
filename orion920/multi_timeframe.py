"""Multi-timeframe confirmation for ORION-920.

Uses only completed 1-minute bars to build 3-minute and 5-minute candles.
No order execution and no probability claims.
"""
from __future__ import annotations

import pandas as pd

from .quant_strategy import evaluate_quant_strategy

TZ = "Asia/Kolkata"


def _completed_bars(data: pd.DataFrame, minutes: int) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    if data is None or data.empty or not required.issubset(data.columns):
        return pd.DataFrame()
    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize(TZ)
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert(TZ)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in d:
            d[col] = 0.0 if col == "volume" else pd.NA
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["timestamp", "open", "high", "low", "close"])
    d = d.sort_values("timestamp").drop_duplicates("timestamp")
    # Never use the still-forming 1-minute candle as a completed 3m/5m bar.
    now = pd.Timestamp.now(tz=TZ)
    d = d.loc[d["timestamp"] + pd.Timedelta(minutes=1) <= now].copy()
    frames = []
    for _, day in d.groupby(d["timestamp"].dt.date, sort=True):
        day = day.set_index("timestamp")
        rule = f"{minutes}min"
        agg = day.resample(rule, origin="start_day", offset="15min",
                           label="left", closed="left").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        })
        counts = day["close"].resample(
            rule, origin="start_day", offset="15min",
            label="left", closed="left"
        ).count()
        agg = agg.loc[counts == minutes].dropna(
            subset=["open", "high", "low", "close"]
        )
        if not agg.empty:
            frames.append(agg.reset_index())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(
        "timestamp"
    ).reset_index(drop=True)


def evaluate_multi_timeframe(data: pd.DataFrame) -> dict:
    """Require independently validated 1m/3m/5m directional agreement."""
    one = evaluate_quant_strategy(data)
    three_data = _completed_bars(data, 3)
    five_data = _completed_bars(data, 5)
    three = evaluate_quant_strategy(three_data)
    five = evaluate_quant_strategy(five_data)
    results = {"1M": one, "3M": three, "5M": five}
    sides = {name: value.get("side") for name, value in results.items()}
    passed = {name: value.get("status") == "RESEARCH_CANDIDATE"
              for name, value in results.items()}
    one_side = sides["1M"]
    higher_agreement = [
        name for name in ("3M", "5M")
        if passed[name] and sides[name] == one_side and one_side in {"CE", "PE"}
    ]
    aligned = passed["1M"] and bool(higher_agreement)
    return {
        "status": "CONFIRMED" if aligned else "NO_TRADE",
        "side": one_side if aligned else None,
        "confirming_timeframes": higher_agreement,
        "reason": (
            f"1M + {'/'.join(higher_agreement)} agree on {one_side}."
            if aligned else
            "NO TRADE: 1M must pass and at least one completed higher timeframe (3M or 5M) must agree."
        ),
        "timeframes": results,
    }
