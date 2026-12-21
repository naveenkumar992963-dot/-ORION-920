"""Previous trading day's market news from GDELT (weekday fallback; exchange holidays need calendar data)."""
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
import requests

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = '("NIFTY" OR "Nifty 50" OR "Sensex" OR "Indian stock market" OR "RBI" OR "Reserve Bank of India" OR "FII" OR "DII" OR "Indian economy" OR "Indian rupee" OR "crude oil India" OR "US Federal Reserve")'
POS = ("rate cut", "cuts rates", "eases", "inflation cools", "inflation falls", "growth rises", "strong earnings", "beats estimates", "inflows", "record high", "upgrade", "bullish", "positive outlook", "stimulus", "dovish")
NEG = ("rate hike", "raises rates", "inflation rises", "war", "attack", "sanction", "crisis", "selloff", "sell-off", "outflows", "fii selling", "downgrade", "bearish", "recession", "default", "weak earnings", "hawkish", "tariff")


def previous_weekday(selected_date):
    """Return the previous Monday-Friday date (does not yet account for NSE holidays)."""
    day = selected_date - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def fetch_previous_day_news(selected_date):
    ist = ZoneInfo("Asia/Kolkata")
    prev = previous_weekday(selected_date)
    start = datetime.combine(prev, time.min, tzinfo=ist).astimezone(timezone.utc)
    end = start + timedelta(days=1)
    params = {
        "query": QUERY, "mode": "ArtList", "format": "json",
        "maxrecords": 250, "sort": "DateDesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    response = requests.get(URL, params=params, timeout=12)
    response.raise_for_status()
    data = response.json()
    articles = data.get("articles", []) if isinstance(data, dict) else []
    items, seen = [], set()
    pos = neg = 0
    for article in articles:
        title = (article.get("title") or "").strip()
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())
        low = title.lower()
        pos += sum(term in low for term in POS)
        neg += sum(term in low for term in NEG)
        items.append({
            "title": title, "source": article.get("domain") or "GDELT",
            "published": article.get("seendate") or "", "url": article.get("url") or ""
        })
    score = pos - neg
    return {
        "available": bool(items), "date": prev.isoformat(), "items": items[:30],
        "article_count": len(items), "positive_hits": pos, "negative_hits": neg,
        "score": score, "sentiment": "Positive" if score > 0 else "Negative" if score < 0 else "Mixed / Neutral"
    }
