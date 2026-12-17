import pandas as pd

from orion920 import market_stream


def test_v3_message_updates_index_and_option_quotes(monkeypatch):
    saved = []
    monkeypatch.setattr(market_stream, "save_candles", lambda *args: saved.append(args))

    stream = market_stream.UpstoxMarketStream("token", "NSE_INDEX|Nifty 50")
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    epoch_ms = int(now.timestamp() * 1000)

    message = {
        "feeds": {
            "NSE_INDEX|Nifty 50": {
                "fullFeed": {
                    "indexFF": {
                        "ltpc": {"ltp": 25000.0, "cp": 24900.0, "ltt": str(epoch_ms)},
                        "marketOHLC": {
                            "ohlc": [{
                                "interval": "I1", "open": 24990.0, "high": 25010.0,
                                "low": 24980.0, "close": 25000.0,
                                "vol": "0", "ts": str(epoch_ms),
                            }]
                        },
                    }
                }
            },
            "NSE_FO|TEST": {
                "fullFeed": {
                    "marketFF": {
                        "ltpc": {"ltp": 125.0},
                        "marketLevel": {
                            "bidAskQuote": [{
                                "bidP": 124.8, "bidQ": "100",
                                "askP": 125.1, "askQ": "80",
                            }]
                        },
                        "optionGreeks": {
                            "delta": 0.52, "gamma": 0.01,
                            "theta": -2.0, "vega": 3.0,
                        },
                        "oi": 123456.0,
                        "vtt": "98765",
                        "iv": 14.5,
                    }
                }
            },
        }
    }

    stream._on_message(message)
    state = stream.snapshot()

    assert state["ltp"] == 25000.0
    assert state["previous_close"] == 24900.0
    assert state["ticks_received"] == 1
    assert "NSE_FO|TEST" in state["option_quotes"]

    quote = state["option_quotes"]["NSE_FO|TEST"]
    assert quote["ltp"] == 125.0
    assert quote["bid_price"] == 124.8
    assert quote["ask_price"] == 125.1
    assert quote["delta"] == 0.52
    assert quote["oi"] == 123456.0
    assert quote["volume"] == "98765"
    assert len(saved) == 1
    assert saved[0][2] == "1minute"


def test_non_dict_message_is_ignored_safely():
    stream = market_stream.UpstoxMarketStream("token", "NSE_INDEX|Nifty 50")
    stream._on_message(b"unexpected")
    state = stream.snapshot()
    assert state["ticks_received"] == 0
    assert state["last_message_at"] is not None


def test_snapshot_drops_stale_option_quotes_and_reports_spot_freshness():
    stream = market_stream.UpstoxMarketStream("token", "NSE_INDEX|Nifty 50")
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    stream._set(
        last_tick_at=(now - pd.Timedelta(seconds=3)).isoformat(),
        option_quotes={
            "FRESH": {"ltp": 100, "received_at": now.isoformat()},
            "STALE": {"ltp": 90, "received_at": (now - pd.Timedelta(seconds=20)).isoformat()},
        },
    )

    state = stream.snapshot()

    assert state["spot_fresh"] is True
    assert state["spot_age_seconds"] <= 10
    assert set(state["option_quotes"]) == {"FRESH"}
    assert state["stale_option_quotes_dropped"] == 1


def test_snapshot_marks_old_spot_tick_stale():
    stream = market_stream.UpstoxMarketStream("token", "NSE_INDEX|Nifty 50")
    old_tick = pd.Timestamp.now(tz="Asia/Kolkata") - pd.Timedelta(seconds=30)
    stream._set(last_tick_at=old_tick.isoformat())

    state = stream.snapshot()

    assert state["spot_fresh"] is False
    assert state["spot_age_seconds"] > 10


def test_option_subscription_failure_is_reported_without_crashing():
    class BrokenStreamer:
        def subscribe(self, keys, mode):
            raise RuntimeError("subscription rejected")

    stream = market_stream.UpstoxMarketStream("token", "NSE_INDEX|Nifty 50")
    stream._streamer = BrokenStreamer()
    stream._set(connected=True, status="CONNECTED")

    added = stream.subscribe_instruments(["NSE_FO|TEST"])

    assert added == 0
    state = stream.snapshot()
    assert state["connected"] is True
    assert state["status"] == "CONNECTED"
    assert "subscription rejected" in state["error"]

    class WorkingStreamer:
        def __init__(self):
            self.calls = []

        def subscribe(self, keys, mode):
            self.calls.append((keys, mode))

    working = WorkingStreamer()
    stream._streamer = working
    assert stream.subscribe_instruments(["NSE_FO|TEST"]) == 1
    assert working.calls == [(["NSE_FO|TEST"], "full")]
