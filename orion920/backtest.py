"""News-led historical 30-minute direction backtest."""
def backtest_30m(candles_5m, news_data):
    """Use previous-day news for prediction; selected-day candles only for scoring."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    if not news_data or not news_data.get("available"):
        return {"available": False, "reason": "Previous-day archived market news nahi mili; prediction fabricate nahi ki."}
    net = int(news_data.get("score", 0))
    if net == 0:
        return {"available": False, "reason": "Previous-day news mixed/neutral hai; reliable CE/PE bias nahi bana."}
    side = "BUY CE" if net > 0 else "BUY PE"
    confidence = "Strong" if abs(net) >= 5 else "Moderate" if abs(net) >= 2 else "Weak"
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
        return {"available": False, "reason": "Prediction ke liye news mil gayi, lekin actual NIFTY outcome data nahi mila."}
    day = rows[0][0].date()
    session = [(t,c) for t,c in rows if t.date() == day]
    start = next((c for t,c in session if t.hour == 9 and t.minute == 10), None)
    finish = next((c for t,c in session if t.hour == 9 and t.minute == 40), None)
    if start is None or finish is None:
        return {"available": False, "reason": "09:15 se 09:45 tak ka actual 30-minute NIFTY outcome data missing hai."}
    entry, exit_price = float(start[4]), float(finish[4])
    if entry <= 0 or exit_price <= 0:
        return {"available": False, "reason": "Historical NIFTY prices incomplete."}
    change = (exit_price-entry)/entry*100
    correct = change > 0 if side == "BUY CE" else change < 0
    return {
        "available": True, "side": side,
        "direction": "BULLISH" if side == "BUY CE" else "BEARISH",
        "confidence": confidence, "news_score": net, "news_date": news_data.get("date"),
        "news_count": news_data.get("article_count", 0),
        "positive_hits": news_data.get("positive_hits", 0),
        "negative_hits": news_data.get("negative_hits", 0),
        "news_items": news_data.get("items", [])[:12],
        "signal_time": "09:15", "entry_price": round(entry,2),
        "exit_time": "09:45", "exit_price": round(exit_price,2),
        "change_pct": round(change,3), "result": "CORRECT" if correct else "WRONG",
        "accuracy": 100.0 if correct else 0.0,
        "reason": "Prediction previous-day archived news headlines se; selected-day prices sirf result check karne ke liye."
    }
