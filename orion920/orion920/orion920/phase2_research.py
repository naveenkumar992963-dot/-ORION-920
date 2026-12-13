
import numpy as np
import pandas as pd


def _prepare(df):
    """Normalize and sort OHLCV candle data."""
    data = df.copy()

    required = ["timestamp", "open", "high", "low", "close"]
    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(
            "Missing required candle columns: " + ", ".join(missing)
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    for col in ["open", "high", "low", "close", "volume"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "volume" not in data.columns:
        data["volume"] = 0.0

    data = data.dropna(
        subset=["timestamp", "open", "high", "low", "close"]
    )

    data = data.sort_values("timestamp")
    data = data.drop_duplicates(
        subset=["timestamp"], keep="last"
    )

    return data.reset_index(drop=True)


def add_features(df):
    """Add descriptive technical and statistical features."""
    data = _prepare(df)

    close = data["close"]
    volume = data["volume"].fillna(0)

    # Returns
    data["return_1m"] = close.pct_change(1)
    data["return_3m"] = close.pct_change(3)
    data["return_5m"] = close.pct_change(5)

    # Momentum
    data["momentum_5"] = close - close.shift(5)
    data["momentum_15"] = close - close.shift(15)

    # Moving averages
    data["sma_5"] = close.rolling(5, min_periods=5).mean()
    data["sma_15"] = close.rolling(15, min_periods=15).mean()
    data["sma_30"] = close.rolling(30, min_periods=30).mean()

    # Volatility
    log_return = np.log(close / close.shift(1))

    data["realized_vol_5"] = (
        log_return.rolling(5, min_periods=5).std()
        * np.sqrt(5)
    )

    data["realized_vol_15"] = (
        log_return.rolling(15, min_periods=15).std()
        * np.sqrt(15)
    )

    # Volume z-score
    vol_mean = volume.rolling(20, min_periods=10).mean()
    vol_std = volume.rolling(20, min_periods=10).std()

    data["volume_z20"] = (
        (volume - vol_mean) / vol_std.replace(0, np.nan)
    )

    # Session VWAP
    typical_price = (
        data["high"] + data["low"] + data["close"]
    ) / 3

    if data["timestamp"].dt.tz is not None:
        session_date = (
            data["timestamp"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.date
        )
    else:
        session_date = data["timestamp"].dt.date

    price_volume = typical_price * volume

    cumulative_pv = price_volume.groupby(session_date).cumsum()
    cumulative_volume = volume.groupby(session_date).cumsum()

    data["vwap_session"] = (
        cumulative_pv / cumulative_volume.replace(0, np.nan)
    )

    data["vwap_deviation"] = (
        close / data["vwap_session"] - 1
    )

    return data


def resample_candles(df, minutes=3):
    """Convert 1-minute candles into 3 or 5-minute candles."""
    if minutes not in (1, 3, 5):
        raise ValueError("Supported timeframes are 1, 3 and 5 minutes.")

    data = _prepare(df)

    if minutes == 1:
        return data

    data = data.set_index("timestamp")

    aggregation = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }

    result = (
        data.resample(
            f"{minutes}min",
            origin="start_day",
            offset="15min",
            label="left",
            closed="left"
        )
        .agg(aggregation)
    )

    result = result.dropna(subset=["open", "high", "low", "close"])

    return result.reset_index()


def opening_snapshot(day_data):
    """Summarize the 9:15 to 9:19 opening window."""
    data = _prepare(day_data)

    if data.empty:
        return {"status": "No opening data available"}

    if data["timestamp"].dt.tz is not None:
        local_time = data["timestamp"].dt.tz_convert("Asia/Kolkata")
    else:
        local_time = data["timestamp"]

    opening = data[
        (local_time.dt.hour == 9)
        & (local_time.dt.minute >= 15)
        & (local_time.dt.minute <= 19)
    ].copy()

    if opening.empty:
        return {"status": "9:15–9:19 data unavailable"}

    first = opening.iloc[0]
    last = opening.iloc[-1]

    return {
        "status": "Available",
        "candles": int(len(opening)),
        "open": round(float(first["open"]), 2),
        "high": round(float(opening["high"].max()), 2),
        "low": round(float(opening["low"].min()), 2),
        "last_close": round(float(last["close"]), 2),
        "opening_range": round(
            float(opening["high"].max() - opening["low"].min()), 2
        ),
        "net_change": round(
            float(last["close"] - first["open"]), 2
        ),
        "volume": float(opening["volume"].sum()),
    }
    
