"""Broad NIFTY-impacting news and latest published FII/DII cash-market flow."""
from urllib.parse import quote
import feedparser
import requests

BASE_FEEDS = {
    "Economic Times Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Mint Markets": "https://www.livemint.com/rss/markets",
    "RBI Updates": "https://www.rbi.org.in/Scripts/RSS.aspx?Id=1",
    "Business Standard Markets": "https://www.business-standard.com/rss/markets-106.rss",
    "Moneycontrol Markets": "https://www.moneycontrol.com/rss/marketreports.xml",
}
GOOGLE_NEWS_QUERIES = {
    "FII DII flows": '"FII" OR "FPI" OR "DII" India buy sell market',
    "RBI policy and rates": 'RBI India repo rate monetary policy inflation',
    "US and global markets": 'US markets Dow Nasdaq S&P 500 Asian markets global cues India',
    "Crude oil and commodities": 'crude oil prices gold commodities India market',
    "Rupee and bond yields": 'Indian rupee dollar bond yield India markets',
    "Geopolitics and trade": 'geopolitical tensions war tariffs trade sanctions global markets India',
    "Indian economy and data": 'India GDP CPI WPI inflation IIP PMI economic data',
    "Corporate earnings and stocks": 'Nifty 50 India corporate earnings results guidance large caps',
    "Government and regulation": 'India government policy SEBI RBI regulatory announcement markets',
    "NIFTY derivatives and volatility": 'Nifty options volatility India VIX derivatives market',
}
POSITIVE = (
    "rate cut", "cuts rates", "eases", "inflation cools", "inflation falls",
    "growth rises", "strong earnings", "beats estimates", "fii buying",
    "fpi buying", "dii buying", "net buyers", "inflows", "record high",
    "upgrade", "bullish", "positive outlook", "stimulus", "dovish",
    "crude falls", "rupee gains", "buying interest",
)
NEGATIVE = (
    "rate hike", "raises rates", "inflation rises", "war", "attack",
    "sanction", "crisis", "selloff", "sell-off", "outflows",
    "fii selling", "fpi selling", "net sellers", "downgrade", "bearish",
    "recession", "default", "weak earnings", "hawkish", "tariff",
    "crude surges", "rupee falls", "volatility spikes",
)


def _fetch_rss(url, source, limit, category):
    parsed = feedparser.parse(url)
    rows = []
    for entry in parsed.entries[:limit]:
        title = (entry.get("title") or "").strip()
        summary = (entry.get("summary") or "").strip()
        if not title:
            continue
        rows.append({
            "source": source, "category": category, "title": title,
            "summary": summary, "published": entry.get("published", ""),
            "link": entry.get("link", ""),
        })
    return rows


def fetch_fii_dii_flows():
    """Fetch NSE's latest published FII/FPI and DII cash-market buy/sell data."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/",
    })
    try:
        session.get("https://www.nseindia.com/", timeout=8)
        response = session.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=8)
        response.raise_for_status()
        payload = response.json()
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        output = []
        for row in rows:
            category = str(row.get("category") or row.get("Category") or "").upper()
            if "FII" not in category and "FPI" not in category and "DII" not in category:
                continue
            output.append({
                "category": "FII/FPI" if ("FII" in category or "FPI" in category) else "DII",
                "date": row.get("date") or row.get("Date") or "",
                "buy": row.get("buyValue") or row.get("Buy Value") or row.get("buy_value"),
                "sell": row.get("sellValue") or row.get("Sell Value") or row.get("sell_value"),
                "net": row.get("netValue") or row.get("Net Value") or row.get("net_value"),
            })
        return {"available": bool(output), "items": output, "source": "NSE"}
    except Exception as exc:
        return {"available": False, "items": [], "source": "NSE", "error": str(exc)}


def fetch_news(limit=60):
    items = []
    for source, url in BASE_FEEDS.items():
        try:
            items.extend(_fetch_rss(url, source, limit, "Indian markets / official updates"))
        except Exception:
            continue
    for category, query in GOOGLE_NEWS_QUERIES.items():
        try:
            url = "https://news.google.com/rss/search?q=" + quote(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
            items.extend(_fetch_rss(url, "Google News", 15, category))
        except Exception:
            continue

    unique = {}
    for item in items:
        key = item["title"].lower()
        if key not in unique:
            unique[key] = item
    items = list(unique.values())

    pos = neg = 0
    for item in items:
        text = (item["title"] + " " + item["summary"]).lower()
        pos += sum(term in text for term in POSITIVE)
        neg += sum(term in text for term in NEGATIVE)
    score = pos - neg
    sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral / unclear"
    flows = fetch_fii_dii_flows()
    return {
        "items": items[:limit], "positive_hits": pos, "negative_hits": neg,
        "score": score, "sentiment": sentiment, "available": bool(items),
        "fii_dii": flows,
        "sources_checked": len(BASE_FEEDS) + len(GOOGLE_NEWS_QUERIES),
    }
