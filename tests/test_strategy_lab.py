import pandas as pd
from orion920.strategy_lab import STRATEGY_NAMES, evaluate_all_strategies


def sample():
    # Historical timestamps ensure every candle is complete at test time.
    ts = pd.date_range("2026-01-05 09:15", periods=240, freq="min", tz="Asia/Kolkata")
    close = [25000 + i * 1.2 for i in range(len(ts))]
    return pd.DataFrame({
        "timestamp": ts,
        "open": [v - 0.3 for v in close],
        "high": [v + 0.8 for v in close],
        "low": [v - 0.8 for v in close],
        "close": close,
        "volume": [1000 + i for i in range(len(ts))],
    })


def test_all_ten_strategies_return_independent_rows():
    result = evaluate_all_strategies(sample())
    assert result["status"] == "READY"
    assert len(result["signals"]) == 10
    assert [s["strategy"] for s in result["signals"]] == STRATEGY_NAMES
    assert all(s["status"] in {"WATCH", "NO_SIGNAL"} for s in result["signals"])


def test_insufficient_data_fails_closed():
    result = evaluate_all_strategies(sample().head(20))
    assert result["status"] == "INSUFFICIENT_DATA"
    assert len(result["signals"]) == 10
    assert all(s["side"] is None for s in result["signals"])


def test_vwap_rule_disables_when_index_volume_missing():
    frame = sample()
    frame["volume"] = 0
    result = evaluate_all_strategies(frame)
    vwap = next(s for s in result["signals"] if s["strategy"] == "VWAP Pullback")
    assert vwap["status"] == "NO_SIGNAL"
    assert "volume is unavailable" in vwap["reason"]
