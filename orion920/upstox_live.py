"""Upstox live REST market-data helpers for ORION-920.

This module deliberately does not place, modify, or cancel orders.
"""
from __future__ import annotations

import os
from datetime import date
from typing import Any

import requests

BASE_URL = "https://api.upstox.com"
TIMEOUT_SECONDS = 12


class UpstoxAPIError(RuntimeError):
    pass


def get_access_token(streamlit_secrets: Any = None) -> str:
    """Read token from Streamlit secrets first, then environment."""
    token = ""
    if streamlit_secrets is not None:
        try:
            token = str(streamlit_secrets.get("UPSTOX_ACCESS_TOKEN", "") or "").strip()
        except Exception:
            token = ""
    return token or os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()


def _get(path: str, token: str, params: dict | None = None) -> dict:
    if not token:
        raise UpstoxAPIError("UPSTOX_ACCESS_TOKEN is not configured.")
    url = f"{BASE_URL}{path}"
    try:
        response = requests.get(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
            params=params or {},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise UpstoxAPIError(f"Network error contacting Upstox: {exc}") from exc

    if response.status_code in (401, 403):
        raise UpstoxAPIError("Upstox rejected the token. Refresh the daily access token in Streamlit Secrets.")
    if response.status_code == 429:
        raise UpstoxAPIError("Upstox rate limit reached. Wait before refreshing again.")
    if not response.ok:
        detail = response.text[:500]
        raise UpstoxAPIError(f"Upstox HTTP {response.status_code}: {detail}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise UpstoxAPIError("Upstox returned a non-JSON response.") from exc
    if payload.get("status") != "success":
        raise UpstoxAPIError(str(payload.get("errors") or payload)[:500])
    return payload


def get_option_contracts(token: str, underlying_key: str) -> list[dict]:
    payload = _get(
        "/v2/option/contract",
        token,
        params={"instrument_key": underlying_key},
    )
    data = payload.get("data") or []
    if not isinstance(data, list):
        raise UpstoxAPIError("Unexpected option-contract response format.")
    return data


def get_expiry_dates(token: str, underlying_key: str) -> list[str]:
    contracts = get_option_contracts(token, underlying_key)
    expiries = {
        str(item.get("expiry"))
        for item in contracts
        if item.get("expiry")
    }
    return sorted(expiries)


def get_option_lot_size_map(token: str, underlying_key: str, expiry_date: str) -> dict[str, int]:
    """Return verified lot sizes keyed by option instrument key for one expiry."""
    payload = _get(
        "/v2/option/contract",
        token,
        params={"instrument_key": underlying_key, "expiry_date": expiry_date},
    )
    contracts = payload.get("data") or []
    result = {}
    for item in contracts:
        key = item.get("instrument_key")
        try:
            lot_size = int(item.get("lot_size"))
        except (TypeError, ValueError):
            continue
        if key and lot_size > 0:
            result[str(key)] = lot_size
    return result


def get_option_chain(token: str, underlying_key: str, expiry_date: str) -> list[dict]:
    # Upstox expects YYYY-MM-DD for expiry_date.
    payload = _get(
        "/v2/option/chain",
        token,
        params={
            "instrument_key": underlying_key,
            "expiry_date": expiry_date,
        },
    )
    data = payload.get("data") or []
    if not isinstance(data, list):
        raise UpstoxAPIError("Unexpected option-chain response format.")
    return data


def option_chain_to_frame(rows: list[dict]):
    """Flatten the documented Upstox call_options/put_options response."""
    import pandas as pd

    output = []
    for row in rows:
        base = {
            "strike": row.get("strike_price"),
            "underlying_spot": row.get("underlying_spot_price"),
        }
        for side, field in (("CE", "call_options"), ("PE", "put_options")):
            option = row.get(field) or {}
            market = option.get("market_data") or {}
            greeks = option.get("option_greeks") or {}
            output.append({
                **base,
                "side": side,
                "instrument_key": option.get("instrument_key"),
                "ltp": market.get("ltp"),
                "volume": market.get("volume"),
                "oi": market.get("oi"),
                "prev_oi": market.get("prev_oi"),
                "bid_price": market.get("bid_price"),
                "bid_qty": market.get("bid_qty"),
                "ask_price": market.get("ask_price"),
                "ask_qty": market.get("ask_qty"),
                "delta": greeks.get("delta"),
                "gamma": greeks.get("gamma"),
                "theta": greeks.get("theta"),
                "vega": greeks.get("vega"),
                "iv": greeks.get("iv"),
                "pop": greeks.get("pop"),
            })
    frame = pd.DataFrame(output)
    if not frame.empty:
        for column in frame.columns:
            if column not in ("side", "instrument_key"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.sort_values(["strike", "side"], na_position="last").reset_index(drop=True)
    return frame


def get_ltp(token: str, instrument_keys: list[str]) -> dict:
    if not instrument_keys:
        return {}
    payload = _get(
        "/v3/market-quote/ltp",
        token,
        params={"instrument_key": ",".join(instrument_keys)},
    )
    return payload.get("data") or {}


def get_intraday_candles(token: str, instrument_key: str, interval: int = 1):
    """Fetch current-session OHLCV candles using Upstox History V3."""
    if not instrument_key:
        raise UpstoxAPIError("NIFTY_INSTRUMENT_KEY is not configured.")
    if not isinstance(interval, int) or not 1 <= interval <= 300:
        raise ValueError("Intraday minute interval must be between 1 and 300.")
    from urllib.parse import quote
    safe_key = quote(instrument_key, safe="")
    payload = _get(
        f"/v3/historical-candle/intraday/{safe_key}/minutes/{interval}",
        token,
    )
    candles = (payload.get("data") or {}).get("candles") or []
    import pandas as pd
    rows = []
    for candle in candles:
        if not isinstance(candle, (list, tuple)) or len(candle) < 6:
            continue
        rows.append({
            "timestamp": pd.to_datetime(candle[0], errors="coerce"),
            "open": candle[1],
            "high": candle[2],
            "low": candle[3],
            "close": candle[4],
            "volume": candle[5],
            "open_interest": candle[6] if len(candle) > 6 else None,
        })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
        frame = frame.sort_values("timestamp").drop_duplicates("timestamp")
    return frame


def get_market_holidays(token: str) -> list[dict]:
    """Fetch the current-year exchange holiday and special-session calendar."""
    payload = _get("/v2/market/holidays", token)
    data = payload.get("data") or []
    if not isinstance(data, list):
        raise UpstoxAPIError("Unexpected market-holiday response format.")
    return data
