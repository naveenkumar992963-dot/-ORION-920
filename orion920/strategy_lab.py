"""Ten independent, price-action research strategies for NIFTY 1-minute candles.

Signals are research WATCH candidates only. This module never places orders and
never claims profitability. Volume-dependent rules are disabled when index
volume is unavailable rather than treating missing volume as confirmation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Asia/Kolkata"
STRATEGY_NAMES = [
    "Opening Range Breakout", "VWAP Pullback", "EMA Crossover",
    "Previous Day High-Low Breakout", "CPR Breakout", "RSI Mean Reversion",
    "Bollinger Squeeze Breakout", "Supertrend + ADX",
    "First Hour High-Low Breakout", "MTF Momentum + Retest",
]


def _prepare(data: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    if data is None or data.empty or not required.issubset(data.columns):
        return pd.DataFrame()
    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize(TZ)
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert(TZ)
    for c in ("open", "high", "low", "close", "volume"):
        if c not in d:
            d[c] = 0.0 if c == "volume" else np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["timestamp", "open", "high", "low", "close"])
    d = d.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    # A candle timestamp marks its start. Exclude the still-forming candle.
    now = pd.Timestamp.now(tz=TZ)
    d = d.loc[d.timestamp + pd.Timedelta(minutes=1) <= now].copy()
    return d.reset_index(drop=True)


def _indicators(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    c, h, l = x.close, x.high, x.low
    x["ema9"] = c.ewm(span=9, adjust=False).mean()
    x["ema21"] = c.ewm(span=21, adjust=False).mean()
    x["ema20"] = c.ewm(span=20, adjust=False).mean()
    x["ema50"] = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - 100 / (1 + rs)
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / x.atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / x.atr.replace(0, np.nan)
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    x["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    mid = c.rolling(20, min_periods=20).mean()
    sd = c.rolling(20, min_periods=20).std()
    x["bb_mid"] = mid
    x["bb_upper"] = mid + 2*sd
    x["bb_lower"] = mid - 2*sd
    x["bb_width"] = (x.bb_upper-x.bb_lower) / mid.replace(0, np.nan)
    x["bb_squeeze"] = x.bb_width <= x.bb_width.rolling(100, min_periods=30).quantile(.20)
    vol = x.volume.fillna(0).clip(lower=0)
    x["has_volume"] = vol.gt(0).groupby(x.timestamp.dt.date).transform("sum") >= 20
    typical = (h+l+c)/3
    pv = (typical*vol).groupby(x.timestamp.dt.date).cumsum()
    vv = vol.groupby(x.timestamp.dt.date).cumsum().replace(0, np.nan)
    x["vwap"] = pv/vv
    x["vwap_valid"] = x.has_volume & x.vwap.notna()
    # Simple ATR trailing-band Supertrend direction.
    hl2 = (h+l)/2
    upper, lower = hl2 + 3*x.atr, hl2 - 3*x.atr
    st_dir = np.ones(len(x), dtype=int)
    fu, fl = upper.to_numpy(copy=True), lower.to_numpy(copy=True)
    for i in range(1, len(x)):
        if c.iloc[i-1] <= fu[i-1]:
            fu[i] = min(fu[i], fu[i-1])
        if c.iloc[i-1] >= fl[i-1]:
            fl[i] = max(fl[i], fl[i-1])
        if st_dir[i-1] == 1 and c.iloc[i] < fl[i]:
            st_dir[i] = -1
        elif st_dir[i-1] == -1 and c.iloc[i] > fu[i]:
            st_dir[i] = 1
        else:
            st_dir[i] = st_dir[i-1]
    x["supertrend_dir"] = st_dir
    return x


def _result(name: str, side: str | None, reason: str) -> dict:
    return {"strategy": name, "side": side, "status": "WATCH" if side else "NO_SIGNAL",
            "reason": reason}


def evaluate_all_strategies(data: pd.DataFrame) -> dict:
    """Return the latest completed-candle watch signal from each of ten rules."""
    d = _prepare(data)
    if len(d) < 60:
        return {"status": "INSUFFICIENT_DATA", "signals": [
            _result(n, None, f"Need at least 60 completed candles; got {len(d)}.")
            for n in STRATEGY_NAMES
        ]}
    x = _indicators(d)
    last = x.iloc[-1]
    day = x[x.timestamp.dt.date == last.timestamp.date()]
    minute = last.timestamp.hour*60 + last.timestamp.minute
    close, prev_close = float(last.close), float(x.close.iloc[-2])
    signals = []

    # 1: 09:15-09:29 opening range; evaluate only after 09:30.
    opening = day[(day.timestamp.dt.hour == 9) & day.timestamp.dt.minute.between(15,29)]
    if minute >= 570 and len(opening) == 15:
        oh, ol = float(opening.high.max()), float(opening.low.min())
        side = "CE" if close > oh else "PE" if close < ol else None
        signals.append(_result(STRATEGY_NAMES[0], side, f"15-minute opening range H={oh:.2f}, L={ol:.2f}; latest close={close:.2f}."))
    else:
        signals.append(_result(STRATEGY_NAMES[0], None, "Waiting for at least 10 opening-range bars and 09:30 IST."))

    # 2: VWAP pullback/reclaim; requires usable traded volume.
    if bool(last.vwap_valid) and len(x) >= 2:
        v = float(last.vwap)
        side = "CE" if prev_close <= v and close > v and close > float(last.open) else "PE" if prev_close >= v and close < v and close < float(last.open) else None
        signals.append(_result(STRATEGY_NAMES[1], side, f"VWAP={v:.2f}; reclaim/rejection check on latest completed candle."))
    else:
        signals.append(_result(STRATEGY_NAMES[1], None, "VWAP disabled: usable index volume is unavailable."))

    # 3: fresh EMA cross.
    p = x.iloc[-2]
    side = "CE" if p.ema9 <= p.ema21 and last.ema9 > last.ema21 else "PE" if p.ema9 >= p.ema21 and last.ema9 < last.ema21 else None
    signals.append(_result(STRATEGY_NAMES[2], side, "9/21 EMA crossover on latest completed candle."))

    # 4: previous session extremes.
    dates = sorted(x.timestamp.dt.date.unique())
    prior = x[x.timestamp.dt.date == dates[-2]] if len(dates) >= 2 else pd.DataFrame()
    if not prior.empty:
        ph, pl = float(prior.high.max()), float(prior.low.min())
        side = "CE" if close > ph else "PE" if close < pl else None
        signals.append(_result(STRATEGY_NAMES[3], side, f"Previous session H={ph:.2f}, L={pl:.2f}."))
    else:
        signals.append(_result(STRATEGY_NAMES[3], None, "Previous session data is unavailable."))

    # 5: CPR using previous session HLC.
    if not prior.empty:
        pivot = (float(prior.high.max())+float(prior.low.min())+float(prior.close.iloc[-1]))/3
        bc = (float(prior.high.max())+float(prior.low.min()))/2
        tc = 2*pivot-bc
        lo, hi = min(bc,tc), max(bc,tc)
        side = "CE" if close > hi and prev_close <= hi else "PE" if close < lo and prev_close >= lo else None
        signals.append(_result(STRATEGY_NAMES[4], side, f"Previous-session CPR band={lo:.2f}–{hi:.2f}."))
    else:
        signals.append(_result(STRATEGY_NAMES[4], None, "Previous session HLC is unavailable."))

    # 6: RSI extreme plus reversal candle (not RSI alone).
    side = "CE" if float(last.rsi) < 30 and close > float(last.open) and close > prev_close else "PE" if float(last.rsi) > 70 and close < float(last.open) and close < prev_close else None
    signals.append(_result(STRATEGY_NAMES[5], side, f"RSI={float(last.rsi):.1f}; requires reversal candle confirmation."))

    # 7: squeeze followed by band expansion.
    prev = x.iloc[-2]
    squeeze_ready = pd.notna(prev.bb_squeeze) and bool(prev.bb_squeeze) and pd.notna(last.bb_upper) and pd.notna(last.bb_lower)\n    side = "CE" if squeeze_ready and close > float(last.bb_upper) else "PE" if squeeze_ready and close < float(last.bb_lower) else None
    signals.append(_result(STRATEGY_NAMES[6], side, "Prior Bollinger squeeze followed by close outside the current 20-period band."))

    # 8: Supertrend + ADX strength.
    side = "CE" if int(last.supertrend_dir) == 1 and float(last.adx) >= 20 and close > float(last.ema21) else "PE" if int(last.supertrend_dir) == -1 and float(last.adx) >= 20 and close < float(last.ema21) else None
    signals.append(_result(STRATEGY_NAMES[7], side, f"Supertrend direction={int(last.supertrend_dir)}, ADX={float(last.adx):.1f}; threshold 20."))

    # 9: 09:15-10:14 first-hour range, evaluate after 10:15.
    first_hour = day[(day.timestamp.dt.hour == 9) | ((day.timestamp.dt.hour == 10) & (day.timestamp.dt.minute < 15))]
    if minute >= 615 and len(first_hour) >= 45:
        fh, fl = float(first_hour.high.max()), float(first_hour.low.min())
        side = "CE" if close > fh else "PE" if close < fl else None
        signals.append(_result(STRATEGY_NAMES[8], side, f"First-hour range H={fh:.2f}, L={fl:.2f}."))
    else:
        signals.append(_result(STRATEGY_NAMES[8], None, "Waiting until 10:15 IST and at least 45 first-hour bars."))

    # 10: 5m context + 3m momentum + 1m retest of 9 EMA.
    three = x.tail(3)
    five = x.tail(5)
    retest_up = close >= float(last.ema9) and float(last.low) <= float(last.ema9) and close > float(last.open)
    retest_dn = close <= float(last.ema9) and float(last.high) >= float(last.ema9) and close < float(last.open)
    side = "CE" if len(five)==5 and float(five.close.iloc[-1]) > float(five.close.iloc[0]) and float(three.close.iloc[-1]) > float(three.close.iloc[0]) and retest_up else "PE" if len(five)==5 and float(five.close.iloc[-1]) < float(five.close.iloc[0]) and float(three.close.iloc[-1]) < float(three.close.iloc[0]) and retest_dn else None
    signals.append(_result(STRATEGY_NAMES[9], side, "5-bar context + 3-bar momentum + 1-minute EMA9 retest; proxy only, not true resampled 3M/5M bars."))

    watch_count = sum(s["status"] == "WATCH" for s in signals)
    return {"status": "READY", "latest_timestamp": last.timestamp.isoformat(),
            "watch_count": watch_count, "signals": signals}
