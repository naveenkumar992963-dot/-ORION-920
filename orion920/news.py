from datetime import datetime, timezone
import feedparser

FEEDS={
 "Economic Times Markets":"https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
 "Mint Markets":"https://www.livemint.com/rss/markets",
 "RBI Updates":"https://www.rbi.org.in/Scripts/RSS.aspx?Id=1",
}
POSITIVE=("beat estimates","rate cut","eases","growth","record high","inflow","upgrade","bullish","strong demand","surplus")
NEGATIVE=("rate hike","inflation","war","sanction","crisis","selloff","downgrade","weak demand","recession","outflow","default")

def fetch_news(limit=25):
    items=[]
    for source,url in FEEDS.items():
        try:
            parsed=feedparser.parse(url)
            for entry in parsed.entries[:limit]:
                title=(entry.get("title") or "").strip()
                summary=(entry.get("summary") or "").strip()
                if not title: continue
                published=entry.get("published","")
                items.append({"source":source,"title":title,"summary":summary,"published":published,"link":entry.get("link","")})
        except Exception:
            continue
    # De-duplicate headlines across feeds.
    unique={}
    for item in items: unique[item["title"].lower()]=item
    items=list(unique.values())
    pos=sum(any(word in (x["title"]+" "+x["summary"]).lower() for word in POSITIVE) for x in items)
    neg=sum(any(word in (x["title"]+" "+x["summary"]).lower() for word in NEGATIVE) for x in items)
    score=pos-neg
    sentiment="Positive" if score>0 else "Negative" if score<0 else "Neutral / unclear"
    return {"items":items[:limit],"positive_hits":pos,"negative_hits":neg,"score":score,"sentiment":sentiment,"available":bool(items)}
