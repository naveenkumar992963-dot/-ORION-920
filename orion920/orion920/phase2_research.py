
import numpy as np
import pandas as pd


def add_features(candles):
    x = candles.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"])
    x = x.sort_values("timestamp").reset_index(drop=True)

    x["return_1m"] = x["close"].pct_change()
    x["return_3m"] = x["close"].pct_change(3)
    x["return_5m"] = x["close"].pct_change(5)

    x["range"] = x["high"] - x["low"]
    x["body"] = x["close"] - x["open"]

    x["close_location"] = np.where(
        x["range"] > 0,
        (x["close"] - x["low"]) / x["range"],
        np.nan
    )

    x["realized_vol_5"] = (
        x["return_1m"].rolling(5).std()
    )
    x["realized_vol_15"] = (
        x["return_1m"].rolling(15).std()
    )

    x["volume_z20"] = (
        (x["volume"] - x["volume"].rolling(20).mean())
        / x["volume"].rolling(20).std().replace(0, np.nan)
    )

    typical = (x["high"] + x["low"] + x["close"]) / 3
    session = x["timestamp"].dt.date

    pv = typical * x["volume"].fillna(0)
    cumulative_pv = pv.groupby(session).cumsum()
    cumulative_volume = (
        x["volume"].fillna(0).groupby(session).cumsum()
    )

    x["vwap_session"] = (
        cumulative_pv / cumulative_volume.replace(0, np.nan)
    )
    x["vwap_deviation"] = (
        x["close"] - x["vwap_session"]
    ) / x["vwap_session"]

    return x


def resample_candles(candles, minutes):
    x = candles.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"])

    x = x.set_index("timestamp").sort_index()

    result = x.resample(
        f"{minutes}min",
        origin="start_day",
        offset="15min"
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna(subset=["open", "high", "low", "close"])

    return result.reset_index()


def opening_snapshot(day):
    x = day.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"])

    if x["timestamp"].dt.tz is None:
        raise ValueError("Timezone-aware timestamps required")

    local = x["timestamp"].dt.tz_convert("Asia/Kolkata")

    x = x.assign(_local=local)
    x = x[
        (x["_local"].dt.hour == 9)
        & (x["_local"].dt.minute.between(15, 19))
    ].sort_values("_local")

    if len(x) != 5:
        raise ValueError(
            f"Expected 5 opening candles, found {len(x)}"
        )

    opening = float(x.iloc[0]["open"])
    high = float(x["high"].max())
    low = float(x["low"].min())
    close = float(x.iloc[-1]["close"])

    return {
        "open": opening,
        "high": high,
        "low": low,
        "close": close,
        "range": high - low,
        "momentum": close - opening,
        "volume": float(x["volume"].fillna(0).sum())
    }
  
