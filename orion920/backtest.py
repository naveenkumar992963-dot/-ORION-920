"""30-minute bullish/bearish replay using 5-minute candles."""

def backtest_30m(candles_5m, previous_close):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Kolkata")
    rows = []
    for c in candles_5m or []:
        try:
            t = datetime.fromisoformat(str(c[0]))
            t = t.replace(tzinfo=tz) if t.tzinfo is None else t.astimezone(tz)
            rows.append((t, c))
        except (ValueError, TypeError, IndexError):
            continue
    rows.sort(key=lambda x: x[0])
    if not rows:
        return {"available": False, "reason": "Is date ka 5-minute historical data nahi mila. Weekday trading date select karo."}
    d = rows[0][0].date()
    day = [(t,c) for t,c in rows if t.date() == d]
    start = next((c for t,c in day if t.hour == 9 and t.minute == 10), None)
    finish = next((c for t,c in day if t.hour == 9 and t.minute == 40), None)
    if start is None or finish is None:
        return {"available": False, "reason": "09:15 se 09:45 tak ka complete 30-minute window 5-minute data mein nahi mila."}
    if not previous_close or float(previous_close) <= 0:
        return {"available": False, "reason": "Previous trading day ka close available nahi."}
    day_open = float(day[0][1][1])
    entry = float(start[4])
    exit_price = float(finish[4])
    bar_open = float(start[1])
    if not all((day_open, entry, exit_price, bar_open)):
        return {"available": False, "reason": "Historical OHLC data incomplete."}
    gap = (day_open-float(previous_close))/float(previous_close)*100
    move = (entry-day_open)/day_open*100
    last_bar = (entry-bar_open)/bar_open*100
    score = (1 if gap > .12 else -1 if gap < -.12 else 0)
    score += (1 if move > .08 else -1 if move < -.08 else 0)
    score += (1 if last_bar > .04 else -1 if last_bar < -.04 else 0)
    tie = move*.5 + gap*.25 + last_bar*.25
    side = "BUY CE" if score > 0 or (score == 0 and tie >= 0) else "BUY PE"
    delta = (exit_price-entry)/entry*100
    correct = delta > 0 if side == "BUY CE" else delta < 0
    return {"available": True, "side": side, "direction": "BULLISH" if side == "BUY CE" else "BEARISH",
            "confidence": "Strong" if abs(score)>=2.5 else "Moderate" if abs(score)>=1.5 else "Weak",
            "signal_time": "09:15", "entry_price": round(entry,2), "exit_time": "09:45",
            "exit_price": round(exit_price,2), "change_pct": round(delta,3),
            "result": "CORRECT" if correct else "WRONG", "accuracy": 100.0 if correct else 0.0,
            "reason": "One 30-minute NIFTY direction prediction; outcome measured from 09:15 to 09:45."}
