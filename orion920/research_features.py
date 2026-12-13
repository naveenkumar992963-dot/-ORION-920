"""Leakage-aware descriptive features. These are inputs, not trading signals."""
import numpy as np
import pandas as pd

def add_features(candles: pd.DataFrame) -> pd.DataFrame:
    required={"timestamp","open","high","low","close","volume"}
    missing=required-set(candles.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    x=candles.copy().sort_values("timestamp").reset_index(drop=True)
    x["return_1m"] = x.close.pct_change()
    x["return_3m"] = x.close.pct_change(3)
    x["return_5m"] = x.close.pct_change(5)
    x["range"] = x.high-x.low
    x["body"] = x.close-x.open
    x["close_location"] = np.where(x["range"]>0,(x.close-x.low)/x["range"],np.nan)
    x["realized_vol_5"] = x.return_1m.rolling(5, min_periods=5).std(ddof=1)
    x["realized_vol_15"] = x.return_1m.rolling(15, min_periods=15).std(ddof=1)
    vol_mean=x.volume.rolling(20,min_periods=20).mean()
    vol_std=x.volume.rolling(20,min_periods=20).std(ddof=1)
    x["volume_z20"]=(x.volume-vol_mean)/vol_std.replace(0,np.nan)
    typical=(x.high+x.low+x.close)/3
    cumvol=x.volume.fillna(0).cumsum()
    x["vwap_session"]=(typical*x.volume.fillna(0)).cumsum()/cumvol.replace(0,np.nan)
    x["vwap_deviation"]=(x.close-x.vwap_session)/x.vwap_session
    # Rolling z-score uses only current and prior observations, never future rows.
    mu=x.return_1m.rolling(30,min_periods=20).mean()
    sd=x.return_1m.rolling(30,min_periods=20).std(ddof=1)
    x["return_z30"]=(x.return_1m-mu)/sd.replace(0,np.nan)
    return x

def add_forward_target(candles: pd.DataFrame, horizon_bars: int=15) -> pd.DataFrame:
    """Research labels only. Never include this target in live features at decision time."""
    if horizon_bars < 1: raise ValueError("horizon_bars must be >= 1")
    x=candles.copy().sort_values("timestamp").reset_index(drop=True)
    x["future_close"] = x.close.shift(-horizon_bars)
    x["future_return"] = x.future_close/x.close-1
    x["target_direction"] = np.select([x.future_return>0, x.future_return<0],[1,-1],default=0)
    return x

def opening_snapshot(day: pd.DataFrame) -> dict:
    """Summarize first five complete 1-minute bars (09:15 through 09:19 IST)."""
    if day.empty: raise ValueError("No candles supplied")
    x=day.copy()
    ts=pd.to_datetime(x.timestamp)
    if ts.dt.tz is None: raise ValueError("timestamps must be timezone-aware")
    local=ts.dt.tz_convert("Asia/Kolkata")
    x=x.assign(_local=local)
    x=x[(x._local.dt.hour==9)&(x._local.dt.minute.between(15,19))].sort_values("_local")
    if len(x)!=5: raise ValueError(f"Expected 5 complete opening bars; found {len(x)}")
    o=float(x.iloc[0].open); h=float(x.high.max()); l=float(x.low.min()); c=float(x.iloc[-1].close)
    rng=h-l
    return {"open":o,"high":h,"low":l,"close":c,"range":rng,
            "momentum_range_fraction":(c-o)/rng if rng>0 else np.nan,
            "close_location":(c-l)/rng if rng>0 else np.nan,
            "volume_5m":float(x.volume.fillna(0).sum())}
