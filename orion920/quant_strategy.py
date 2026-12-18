"""ORION-920 quantitative signal baseline.

Research-only; no order placement and no calibrated probability claim.
Fixes:
- predicts from the latest candle (which has no future target yet)
- keeps chronological holdout evaluation separate from latest-row prediction
- reports precise NO TRADE reasons and diagnostic counts
- does not silently treat holdout accuracy as probability
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["ret_1", "ret_3", "ret_5", "vol_5", "vol_15", "vwap_dev", "volume_z"]


def _prepare_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    if "timestamp" not in d.columns:
        raise ValueError("Missing required column: timestamp")
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize("Asia/Kolkata")
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert("Asia/Kolkata")

    for c in ("open", "high", "low", "close", "volume"):
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")

    d = (d.dropna(subset=["timestamp", "close"])
           .sort_values("timestamp")
           .drop_duplicates("timestamp")
           .reset_index(drop=True))
    return d


def _features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close = d["close"].where(d["close"] > 0)
    lr = np.log(close).diff()

    d["ret_1"] = lr
    d["ret_3"] = np.log(close / close.shift(3))
    d["ret_5"] = np.log(close / close.shift(5))
    d["vol_5"] = lr.rolling(5, min_periods=5).std()
    d["vol_15"] = lr.rolling(15, min_periods=15).std()

    typical = (d["high"] + d["low"] + d["close"]) / 3
    vol = d["volume"].clip(lower=0)
    session = d["timestamp"].dt.date
    pv = (typical * vol).groupby(session).cumsum()
    vv = vol.groupby(session).cumsum().replace(0, np.nan)
    vwap = pv / vv
    d["vwap_dev"] = (close - vwap) / vwap

    vmean = vol.rolling(20, min_periods=20).mean()
    vstd = vol.rolling(20, min_periods=20).std().replace(0, np.nan)
    d["volume_z"] = (vol - vmean) / vstd

    # NIFTY index candles can legitimately carry zero/missing volume. In that
    # case VWAP and volume z-score are undefined; do not discard every row.
    # Neutral values explicitly disable these two volume-derived inputs while
    # retaining price/volatility features for the index model.
    has_usable_volume = bool((vol > 0).sum() >= 20)
    if not has_usable_volume:
        d["vwap_dev"] = 0.0
        d["volume_z"] = 0.0

    # Future target exists only for historical rows with known next-five-bar outcome.
    d["target_5"] = np.log(close.shift(-5) / close)
    return d.replace([np.inf, -np.inf], np.nan)


def evaluate_quant_strategy(
    data: pd.DataFrame,
    min_train: int = 150,
    min_holdout: int = 40,
) -> dict:
    out = {
        "status": "NO_TRADE", "side": None,
        "reason": "Not enough valid historical data.",
        "regime": "UNCLASSIFIED", "predicted_return": None,
        "holdout_accuracy": None, "holdout_mae": None,
        "train_rows": 0, "holdout_rows": 0, "feature_rows": 0,
        "latest_timestamp": None, "threshold": None,
        "features": {}, "diagnostics": {},
    }

    if not isinstance(data, pd.DataFrame) or data.empty:
        out["reason"] = "No candle data supplied."
        return out

    try:
        d = _prepare_ohlcv(data)
    except Exception as exc:
        out["reason"] = f"Candle preparation failed: {exc}"
        return out

    if len(d) < 30:
        out["reason"] = f"Need at least 30 raw candles; received {len(d)}."
        return out

    f_all = _features(d)
    # Latest feature row is deliberately independent of target_5.
    latest_rows = f_all.dropna(subset=FEATURES)
    if latest_rows.empty:
        out["reason"] = "Latest candle does not yet have all required features (volume/VWAP/rolling windows may be missing)."
        return out

    latest = latest_rows.iloc[-1]
    out["latest_timestamp"] = latest["timestamp"].isoformat()
    out["features"] = {k: float(latest[k]) for k in FEATURES}
    out["feature_rows"] = int(len(latest_rows))

    # Historical training/evaluation requires a known future target.
    hist = f_all.dropna(subset=FEATURES + ["target_5"]).copy()
    out["diagnostics"] = {
        "raw_candles": int(len(d)),
        "feature_rows": int(len(latest_rows)),
        "labeled_rows": int(len(hist)),
        "latest_row_has_features": True,
        "latest_row_has_future_target": bool(pd.notna(f_all.iloc[-1]["target_5"])),
    }

    # Use a chronological holdout. Do not include the latest unlabeled row in test.
    if len(hist) < min_train + min_holdout:
        out["reason"] = (
            f"Insufficient labeled history: need {min_train + min_holdout}, "
            f"have {len(hist)}. Latest candle features are available, "
            "but model validation is not yet adequate."
        )
        return out

    split = int(len(hist) * 0.80)
    split = min(max(split, min_train), len(hist) - min_holdout)
    train, test = hist.iloc[:split], hist.iloc[split:]

    x_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train["target_5"].to_numpy(dtype=float)
    x_test = test[FEATURES].to_numpy(dtype=float)
    y_test = test["target_5"].to_numpy(dtype=float)

    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd < 1e-12] = 1.0
    z_train = (x_train - mu) / sd
    z_test = (x_test - mu) / sd

    a = np.column_stack([np.ones(len(z_train)), z_train])
    b = np.column_stack([np.ones(len(z_test)), z_test])
    penalty = np.eye(a.shape[1]) * 10.0
    penalty[0, 0] = 0.0

    try:
        beta = np.linalg.solve(a.T @ a + penalty, a.T @ y_train)
    except np.linalg.LinAlgError:
        out["reason"] = "Ridge fit failed due to a singular numerical system."
        return out

    pred_test = b @ beta
    accuracy = float(np.mean(np.sign(pred_test) == np.sign(y_test)))
    mae = float(np.mean(np.abs(pred_test - y_test)))

    # Predict using the latest row, even though its future target is unknown.
    latest_x = latest[FEATURES].to_numpy(dtype=float)
    latest_z = (latest_x - mu) / sd
    pred = float(np.r_[1.0, latest_z] @ beta)

    vol = float(latest["vol_15"])
    vol_cut = float(hist["vol_15"].quantile(0.75))
    drift = float(latest["ret_5"])

    if np.isfinite(vol) and vol >= vol_cut:
        regime = "HIGH_VOLATILITY"
    elif drift > 0:
        regime = "TRENDING_UP"
    elif drift < 0:
        regime = "TRENDING_DOWN"
    else:
        regime = "RANGE_OR_MIXED"

    # Conservative threshold retained; high-volatility is reported, not blindly
    # blocked here. The app may apply its separate risk policy.
    threshold = max(2.0 * mae, 0.25 * vol if np.isfinite(vol) else 0.0, 0.00015)

    out.update({
        "regime": regime,
        "predicted_return": pred,
        "holdout_accuracy": accuracy,
        "holdout_mae": mae,
        "train_rows": int(len(train)),
        "holdout_rows": int(len(test)),
        "threshold": float(threshold),
    })

    # Holdout accuracy is a diagnostic, not a live switch. A single
    # historical accuracy cutoff can suppress every live opportunity and is
    # not a calibrated estimate of the next trade's probability.
    if abs(pred) <= threshold:
        out["reason"] = (
            f"NO TRADE: predicted 5-bar return {pred:.5%} does not exceed "
            f"the estimated threshold {threshold:.5%}."
        )
    else:
        out["status"] = "RESEARCH_CANDIDATE"
        out["side"] = "CE" if pred > 0 else "PE"
        out["reason"] = (
            "Research candidate from latest available candle. "
            "Holdout accuracy is descriptive, not a probability or trade recommendation."
        )
    return out
    



def detect_momentum_alert(data: pd.DataFrame) -> dict:
    """Detect unusually strong price expansion/breakout for an early watch alert.

    This is an alert only, not a trade entry. It intentionally does not require
    the slower 1M/3M/5M research models to agree, so sudden moves are surfaced
    sooner. Uses completed candles and price-only inputs (index volume may be 0).
    """
    out = {"active": False, "side": None, "reason": "No exceptional price expansion detected.",
           "move_pct": None, "move_points": None}
    if not isinstance(data, pd.DataFrame) or len(data) < 25:
        out["reason"] = "Momentum watch needs at least 25 candles."
        return out
    d = _prepare_ohlcv(data)
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    d = d.loc[d["timestamp"] + pd.Timedelta(minutes=1) <= now].copy()
    if len(d) < 25:
        out["reason"] = "Not enough completed candles for momentum watch."
        return out
    # Only compare the current completed bar against preceding bars.
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    last = d.iloc[-1]
    previous = d.iloc[-21:-1]
    if len(previous) < 20 or float(last["close"]) <= 0:
        out["reason"] = "Insufficient prior range for breakout comparison."
        return out
    move_points = float(close.iloc[-1] - close.iloc[-4])
    move_pct = move_points / float(close.iloc[-4]) if float(close.iloc[-4]) > 0 else 0.0
    recent_returns = np.log(close / close.shift(1)).dropna().iloc[-21:-1]
    sigma = float(recent_returns.std()) if len(recent_returns) >= 10 else 0.0
    dynamic_threshold = max(0.0006, 1.5 * sigma * np.sqrt(3.0))
    prior_high = float(previous["high"].max())
    prior_low = float(previous["low"].min())
    breakout_up = float(last["close"]) > prior_high
    breakout_down = float(last["close"]) < prior_low
    impulse_up = move_pct >= dynamic_threshold
    impulse_down = move_pct <= -dynamic_threshold
    if breakout_up or impulse_up:
        side = "CE"
        reasons = []
        if breakout_up:
            reasons.append("closed above prior 20-minute high")
        if impulse_up:
            reasons.append(f"3-minute rise {move_pct:.2%} exceeded volatility threshold {dynamic_threshold:.2%}")
    elif breakout_down or impulse_down:
        side = "PE"
        reasons = []
        if breakout_down:
            reasons.append("closed below prior 20-minute low")
        if impulse_down:
            reasons.append(f"3-minute fall {move_pct:.2%} exceeded volatility threshold {dynamic_threshold:.2%}")
    else:
        return out
    out.update({"active": True, "side": side, "move_pct": move_pct,
                "move_points": move_points, "reason": "; ".join(reasons)})
    return out
