from datetime import date, timedelta
from urllib.parse import quote
import requests
import pandas as pd
from .config import ACCESS_TOKEN, NIFTY_INSTRUMENT_KEY, validate_upstox_config
from .storage import init_db, save_candles

BASE_URL = "https://api.upstox.com/v3/historical-candle"

class UpstoxAPIError(RuntimeError): pass

def fetch_minutes(instrument_key: str, start: date, end: date, interval: int=1) -> pd.DataFrame:
    """Fetch V3 minute candles. V3 path: /{key}/minutes/{interval}/{to}/{from}."""
    if start > end: raise ValueError("start date must be <= end date")
    if not 1 <= interval <= 15: raise ValueError("For this collector, minute interval must be 1..15")
    key=quote(instrument_key, safe="")
    url=f"{BASE_URL}/{key}/minutes/{interval}/{end.isoformat()}/{start.isoformat()}"
    response=requests.get(url, headers={"Accept":"application/json", "Authorization":f"Bearer {ACCESS_TOKEN}"}, timeout=30)
    if response.status_code == 401: raise UpstoxAPIError("401 Unauthorized: refresh your Upstox access token in local .env")
    if response.status_code == 403: raise UpstoxAPIError("403 Forbidden: check API permissions and instrument access")
    try: response.raise_for_status()
    except requests.HTTPError as e: raise UpstoxAPIError(f"Upstox HTTP error {response.status_code}: {response.text[:500]}") from e
    payload=response.json()
    if payload.get("status") != "success": raise UpstoxAPIError(f"Unexpected Upstox response: {payload}")
    rows=[]
    for c in payload.get("data",{}).get("candles",[]):
        rows.append({"timestamp":pd.to_datetime(c[0], utc=True).tz_convert("Asia/Kolkata"),
                     "open":c[1],"high":c[2],"low":c[3],"close":c[4],
                     "volume":c[5] if len(c)>5 else None,
                     "open_interest":c[6] if len(c)>6 else None})
    return pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume","open_interest"])

def download_history(start: date, end: date, interval: int=1) -> int:
    validate_upstox_config(); init_db()
    if start > end: raise ValueError("start date must be <= end date")
    total=0; cursor=start
    # Upstox V3 documents a one-month maximum window for minute intervals 1..15.
    while cursor <= end:
        chunk_end=min(cursor+timedelta(days=27), end)
        frame=fetch_minutes(NIFTY_INSTRUMENT_KEY, cursor, chunk_end, interval)
        total += save_candles(frame, NIFTY_INSTRUMENT_KEY, f"{interval}minute", "upstox_historical_v3")
        print(f"{cursor} to {chunk_end}: {len(frame)} candles")
        cursor=chunk_end+timedelta(days=1)
    return total
