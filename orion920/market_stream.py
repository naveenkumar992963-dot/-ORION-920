"""Persistent Upstox Market Data Feed V3 consumer for ORION-920.

Runs the official SDK streamer in its own background worker. It stores only
NIFTY index spot state and completed/available I1 OHLC snapshots. No orders.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .storage import save_candles


class UpstoxMarketStream:
    def __init__(self, access_token: str, instrument_key: str):
        if not access_token or not instrument_key:
            raise ValueError("Access token and instrument key are required.")
        self.access_token = access_token
        self.instrument_key = instrument_key
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "status": "STARTING",
            "connected": False,
            "last_message_at": None,
            "last_tick_at": None,
            "ltp": None,
            "previous_close": None,
            "error": None,
            "ticks_received": 0,
            "option_quotes": {},
        }
        self._streamer = None
        self._started = False
        self._last_connect_attempt = 0.0
        self._subscribed_keys = {instrument_key}

    def snapshot(self) -> dict[str, Any]:
        """Return a point-in-time view with stale market data excluded."""
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        with self._lock:
            state = dict(self._state)
            raw_quotes = dict(self._state.get("option_quotes") or {})
        fresh_quotes = {}
        for key, quote in raw_quotes.items():
            try:
                received = pd.Timestamp(quote.get("received_at"))
                if received.tzinfo is None:
                    received = received.tz_localize("Asia/Kolkata")
                else:
                    received = received.tz_convert("Asia/Kolkata")
                age = (now - received).total_seconds()
                if 0 <= age <= 15:
                    fresh_quotes[key] = {**quote, "quote_age_seconds": age}
            except (TypeError, ValueError):
                continue
        state["option_quotes"] = fresh_quotes
        state["stale_option_quotes_dropped"] = len(raw_quotes) - len(fresh_quotes)
        tick_at = state.get("last_tick_at")
        try:
            tick = pd.Timestamp(tick_at)
            if tick.tzinfo is None:
                tick = tick.tz_localize("Asia/Kolkata")
            else:
                tick = tick.tz_convert("Asia/Kolkata")
            tick_age = (now - tick).total_seconds()
            state["spot_age_seconds"] = tick_age
            state["spot_fresh"] = bool(0 <= tick_age <= 10)
        except (TypeError, ValueError):
            state["spot_age_seconds"] = None
            state["spot_fresh"] = False
        return state

    def _set(self, **values):
        with self._lock:
            self._state.update(values)

    @staticmethod
    def _epoch_timestamp(value):
        if value is None:
            return None
        try:
            number = int(value)
            unit = "ms" if number > 10_000_000_000 else "s"
            return pd.to_datetime(number, unit=unit, utc=True).tz_convert("Asia/Kolkata")
        except (TypeError, ValueError, OverflowError):
            return None

    def _on_open(self):
        self._set(status="CONNECTED", connected=True, error=None)
        extras = sorted(self._subscribed_keys - {self.instrument_key})
        if extras and self._streamer is not None:
            try:
                self._streamer.subscribe(extras, "full")
            except Exception as exc:
                self._set(error=f"Option subscription failed: {exc}"[:500])

    def _on_close(self, *args):
        self._set(status="DISCONNECTED", connected=False)

    def _on_error(self, error):
        self._set(status="ERROR", connected=False, error=str(error)[:500])

    def _on_message(self, message):
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        self._set(last_message_at=now.isoformat())
        if not isinstance(message, dict):
            return
        feeds = message.get("feeds") or {}
        option_updates = {}
        for key, option_feed in feeds.items():
            if key == self.instrument_key:
                continue
            full_option = (option_feed or {}).get("fullFeed") or {}
            market = full_option.get("marketFF") or {}
            first = (option_feed or {}).get("firstLevelWithGreeks") or {}
            option_ltpc = market.get("ltpc") or first.get("ltpc") or (option_feed or {}).get("ltpc") or {}
            greeks = market.get("optionGreeks") or first.get("optionGreeks") or {}
            levels = (market.get("marketLevel") or {}).get("bidAskQuote") or []
            best = levels[0] if levels else {}
            if option_ltpc.get("ltp") is not None:
                option_updates[key] = {
                    "ltp": option_ltpc.get("ltp"),
                    "bid_price": best.get("bidP"),
                    "bid_qty": best.get("bidQ"),
                    "ask_price": best.get("askP"),
                    "ask_qty": best.get("askQ"),
                    "oi": market.get("oi", first.get("oi")),
                    "volume": market.get("vtt", first.get("vtt")),
                    "iv": market.get("iv", first.get("iv")),
                    "delta": greeks.get("delta"),
                    "gamma": greeks.get("gamma"),
                    "theta": greeks.get("theta"),
                    "vega": greeks.get("vega"),
                    "received_at": now.isoformat(),
                }
        if option_updates:
            with self._lock:
                current = dict(self._state.get("option_quotes") or {})
                current.update(option_updates)
                self._state["option_quotes"] = current
        feed = feeds.get(self.instrument_key) or {}
        full = feed.get("fullFeed") or {}
        index_feed = full.get("indexFF") or {}
        ltpc = index_feed.get("ltpc") or feed.get("ltpc") or {}
        ltp = ltpc.get("ltp")
        cp = ltpc.get("cp")
        tick_time = self._epoch_timestamp(ltpc.get("ltt")) or now
        if ltp is not None:
            try:
                self._set(
                    ltp=float(ltp),
                    previous_close=float(cp) if cp is not None else None,
                    last_tick_at=tick_time.isoformat(),
                    ticks_received=self.snapshot().get("ticks_received", 0) + 1,
                    status="LIVE",
                    connected=True,
                    error=None,
                )
            except (TypeError, ValueError):
                pass

        market_ohlc = index_feed.get("marketOHLC") or {}
        ohlc_rows = market_ohlc.get("ohlc") or []
        candle_rows = []
        for item in ohlc_rows:
            if not isinstance(item, dict) or item.get("interval") != "I1":
                continue
            ts = self._epoch_timestamp(item.get("ts"))
            if ts is None:
                continue
            try:
                candle_rows.append({
                    "timestamp": ts,
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": float(item.get("vol") or 0),
                    "open_interest": None,
                })
            except (KeyError, TypeError, ValueError):
                continue
        if candle_rows:
            frame = pd.DataFrame(candle_rows)
            try:
                save_candles(
                    frame, self.instrument_key, "1minute", "upstox_v3_websocket"
                )
            except Exception as exc:
                self._set(error=f"Candle persistence error: {exc}"[:500])

    def subscribe_instruments(self, instrument_keys: list[str]):
        """Subscribe option contracts to the same V3 stream; repeated calls are idempotent."""
        keys = {str(key) for key in (instrument_keys or []) if key and str(key) != self.instrument_key}
        with self._lock:
            new_keys = sorted(keys - self._subscribed_keys)
            streamer = self._streamer
            connected = bool(self._state.get("connected"))
            if new_keys and connected and streamer is not None:
                try:
                    streamer.subscribe(new_keys, "full")
                except Exception as exc:
                    # Keep failed keys pending so the next dashboard poll retries them.
                    self._state["error"] = f"Option subscription failed: {exc}"[:500]
                    return 0
                self._subscribed_keys.update(new_keys)
            elif new_keys and (not connected or streamer is None):
                self._subscribed_keys.update(new_keys)
        return len(new_keys)

    def ensure_running(self, retry_seconds: float = 10.0):
        """Start or retry the WebSocket when its initial connection failed or closed."""
        with self._lock:
            now = time.monotonic()
            connected = bool(self._state.get("connected"))
            if connected or now - self._last_connect_attempt < retry_seconds:
                return self
            self._last_connect_attempt = now
            self._started = True
        return self._connect_streamer()

    def start(self):
        with self._lock:
            if self._started:
                return self
            self._started = True
            self._last_connect_attempt = time.monotonic()
        return self._connect_streamer()

    def _connect_streamer(self):
        try:
            import upstox_client

            configuration = upstox_client.Configuration()
            configuration.access_token = self.access_token
            api_client = upstox_client.ApiClient(configuration)
            self._streamer = upstox_client.MarketDataStreamerV3(
                api_client, [self.instrument_key], "full"
            )
            self._streamer.on("open", self._on_open)
            self._streamer.on("message", self._on_message)
            self._streamer.on("error", self._on_error)
            self._streamer.on("close", self._on_close)
            self._streamer.auto_reconnect(True, 5, 20)
            self._streamer.connect()
            return self
        except Exception as exc:
            with self._lock:
                self._started = False
                self._state.update(status="ERROR", connected=False, error=str(exc)[:500])
            return self
