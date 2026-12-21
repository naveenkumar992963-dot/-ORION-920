"""Previous-day news CE/PE prediction; historical prices are optional for scoring."""
def backtest_30m(candles_5m, news_data):
    if not news_data or not news_data.get("available"):
        return {"available": False, "reason": "Pichhle din ki archived news nahi mili; verified CE/PE call generate nahi ho sakti."}
    score = int(news_data.get("score", 0))
    if score > 0:
        side, direction = "BUY CE", "BULLISH"
    elif score < 0:
        side, direction = "BUY PE", "BEARISH"
    else:
        return {"available": False, "reason": "Pichhle din ki news neutral/mixed hai; force karke CE ya PE nahi diya."}
    result = {"available": True, "side": side, "direction": direction, "confidence": "Strong" if abs(score)>=5 else "Moderate" if abs(score)>=2 else "Weak", "news_score": score, "news_date": news_data.get("date"), "news_count": news_data.get("article_count",0), "positive_hits": news_data.get("positive_hits",0), "negative_hits": news_data.get("negative_hits",0), "news_items": news_data.get("items",[])[:12], "result": None, "accuracy": None}
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Kolkata")
    rows = []
    for c in candles_5m or []:
        try:
            t = datetime.fromisoformat(str(c[0]))
            t = t.replace(tzinfo=tz) if t.tzinfo is None else t.astimezone(tz)
            rows.append((t,c))
        except (ValueError, TypeError, IndexError):
            pass
    rows.sort(key=lambda x:x[0])
    if rows:
        session = [(t,c) for t,c in rows if t.date()==rows[0][0].date()]
        start = next((c for t,c in session if t.hour==9 and t.minute==10),None)
        finish = next((c for t,c in session if t.hour==9 and t.minute==40),None)
        if start is not None and finish is not None:
            entry, exit_price = float(start[4]), float(finish[4])
            if entry>0 and exit_price>0:
                change=(exit_price-entry)/entry*100
                correct=change>0 if side=="BUY CE" else change<0
                result.update({"signal_time":"09:15","entry_price":round(entry,2),"exit_time":"09:45","exit_price":round(exit_price,2),"change_pct":round(change,3),"result":"CORRECT" if correct else "WRONG","accuracy":100.0 if correct else 0.0})
    return result
