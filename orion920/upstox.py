import os
from urllib.parse import quote
import requests

BASE="https://api.upstox.com"

class UpstoxClient:
    def __init__(self, token=None):
        self.token=(token or os.getenv("UPSTOX_ACCESS_TOKEN","")).strip()
        if not self.token:
            raise RuntimeError("UPSTOX_ACCESS_TOKEN is missing. Add it to Streamlit Secrets.")
        self.session=requests.Session()
        self.session.headers.update({"Authorization":f"Bearer {self.token}","Accept":"application/json","Content-Type":"application/json"})

    def _get(self,path,params=None):
        response=self.session.get(BASE+path,params=params,timeout=12)
        if response.status_code in (401,403):
            raise RuntimeError("Upstox authentication failed or token expired. Refresh the access token.")
        response.raise_for_status()
        payload=response.json()
        if payload.get("status")=="error":
            raise RuntimeError(str(payload))
        return payload.get("data",{})

    def quotes(self,keys):
        return self._get("/v3/market-quote/quotes",{"instrument_key":",".join(keys)})

    def candles(self,interval):
        key=quote("NSE_INDEX|Nifty 50",safe="")
        return self._get(f"/v3/historical-candle/intraday/{key}/minutes/{interval}").get("candles",[])

    def option_chain(self,expiry="current_week"):
        return self._get("/v2/option/chain",{"instrument_key":"NSE_INDEX|Nifty 50","expiry_date":expiry})


    def historical_candles(self, date_value, unit="minutes", interval=1, from_date=None):
        """Fetch Upstox V3 historical candles for a selected date."""
        key=quote("NSE_INDEX|Nifty 50",safe="")
        to_date=str(date_value)
        path=f"/v3/historical-candle/{key}/{unit}/{interval}/{to_date}"
        if from_date:
            path += f"/{from_date}"
        return self._get(path).get("candles",[])
