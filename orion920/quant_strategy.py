"""ORION-920 AQRM quantitative baseline strategy (research-only).

Leak-aware chronological ridge regression on NIFTY OHLCV features.
Does not place orders and does not claim calibrated probabilities.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ["ret_1", "ret_3", "ret_5", "vol_5", "vol_15", "vwap_dev", "volume_z"]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ("open", "high", "low", "close", "volume"):
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    close = d["close"].where(d["close"] > 0)
    lr = np.log(close).diff()
    d["ret_1"] = lr
    d["ret_3"] = np.log(close / close.shift(3))
    d["ret_5"] = np.log(close / close.shift(5))
    d["vol_5"] = lr.rolling(5, min_periods=5).std()
    d["vol_15"] = lr.rolling(15, min_periods=15).std()
    typical = (d["high"] + d["low"] + d["close"]) / 3
    vol = d["volume"].clip(lower=0)
    pv = (typical * vol).groupby(d["timestamp"].dt.date).cumsum()
    vv = vol.groupby(d["timestamp"].dt.date).cumsum().replace(0, np.nan)
    vwap = pv / vv
    d["vwap_dev"] = (close - vwap) / vwap
    vmean = vol.rolling(20, min_periods=20).mean()
    vstd = vol.rolling(20, min_periods=20).std().replace(0, np.nan)
    d["volume_z"] = (vol - vmean) / vstd
    # Target is the next five-minute log return; shift prevents look-ahead.
    d["target_5"] = np.log(close.shift(-5) / close)
    return d.replace([np.inf, -np.inf], np.nan)


def evaluate_quant_strategy(data: pd.DataFrame, min_train: int = 250, min_holdout: int = 60) -> dict:
    out = {"status": "NO_TRADE", "side": None, "reason": "Insufficient data for quantitative validation.",
           "regime": "UNCLASSIFIED", "predicted_return": None, "holdout_accuracy": None,
           "holdout_mae": None, "train_rows": 0, "holdout_rows": 0, "features": {}}
    if not isinstance(data, pd.DataFrame) or len(data) < min_train + min_holdout + 30:
        out["reason"] = f"Need at least {min_train + min_holdout + 30} historical candles for chronological training and holdout."
        return out
    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize("Asia/Kolkata")
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert("Asia/Kolkata")
    d = d.dropna(subset=["timestamp", "close"]).sort_values("timestamp").drop_duplicates("timestamp")
    f = _features(d).dropna(subset=FEATURES + ["target_5"]).copy()
    if len(f) < min_train + min_holdout:
        out["reason"] = "Insufficient complete feature/target rows after leakage-safe preparation."
        return out
    split = int(len(f) * 0.80)
    split = min(max(split, min_train), len(f) - min_holdout)
    train, test = f.iloc[:split], f.iloc[split:]
    x_train = train[FEATURES].to_numpy(float)
    y_train = train["target_5"].to_numpy(float)
    x_test = test[FEATURES].to_numpy(float)
    y_test = test["target_5"].to_numpy(float)
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd < 1e-12] = 1.0
    z_train = (x_train - mu) / sd
    z_test = (x_test - mu) / sd
    # Ridge regression with intercept unpenalized.
    a = np.column_stack([np.ones(len(z_train)), z_train])
    b = np.column_stack([np.ones(len(z_test)), z_test])
    penalty = np.eye(a.shape[1]) * 10.0
    penalty[0, 0] = 0.0
    try:
        beta = np.linalg.solve(a.T @ a + penalty, a.T @ y_train)
    except np.linalg.LinAlgError:
        out["reason"] = "Ridge fit failed due to singular numerical system."
        return out
    pred_test = b @ beta
    accuracy = float(np.mean(np.sign(pred_test) == np.sign(y_test)))
    mae = float(np.mean(np.abs(pred_test - y_test)))
    latest_x = f[FEATURES].iloc[-1].to_numpy(float)
    latest_z = (latest_x - mu) / sd
    pred = float(np.r_[1.0, latest_z] @ beta)
    latest = f.iloc[-1]
    vol = float(latest["vol_15"])
    # Regime from volatility percentile and 15-bar drift; descriptive, not a learned label.
    vol_cut = float(f["vol_15"].quantile(0.75))
    drift = float(latest["ret_5"])
    if np.isfinite(vol) and vol >= vol_cut:
        regime = "HIGH_VOLATILITY"
    elif drift > 0 and latest["close"] > (latest["close"] / np.exp(latest["ret_5"])):
        regime = "TRENDING_UP"
    elif drift < 0:
        regime = "TRENDING_DOWN"
    else:
        regime = "RANGE_OR_MIXED"
    out.update({"regime": regime, "predicted_return": pred, "holdout_accuracy": accuracy,
                "holdout_mae": mae, "train_rows": int(len(train)), "holdout_rows": int(len(test)),
                "features": {k: float(latest[k]) for k in FEATURES}})
    # Conservative evidence gate. Accuracy is descriptive holdout accuracy, not probability.
    threshold = max(2.0 * mae, 0.25 * vol if np.isfinite(vol) else 0.0, 0.00015)
    if accuracy < 0.55:
        out["reason"] = "Chronological holdout directional accuracy below 55%; NO TRADE."
    elif abs(pred) <= threshold:
        out["reason"] = "Predicted return does not exceed the uncertainty/volatility threshold; NO TRADE."
    elif regime == "HIGH_VOLATILITY":
        out["reason"] = "High-volatility regime: model candidate blocked by risk gate."
    else:
        out["status"] = "RESEARCH_CANDIDATE"
        out["side"] = "CE" if pred > 0 else "PE"
        out["reason"] = "Chronological Ridge model passed research gates. Candidate only; not a calibrated probability or trade recommendation."
    return out
