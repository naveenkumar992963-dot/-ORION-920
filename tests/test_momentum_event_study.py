import pandas as pd

from orion920.momentum_backtest import run_momentum_event_study


def _candles(periods=90):
    ts = pd.date_range("2026-12-01 09:15", periods=periods, freq="min", tz="Asia/Kolkata")
    close = [25000.0] * periods
    return pd.DataFrame({"timestamp": ts, "high": close, "low": close, "close": close})


def test_gap_in_future_window_is_not_counted_as_valid_bar():
    clean = _candles()
    with_gap = clean.drop(index=55).reset_index(drop=True)

    clean_result = run_momentum_event_study(clean, horizon_minutes=10)
    gap_result = run_momentum_event_study(with_gap, horizon_minutes=10)

    assert clean_result["status"] == "COMPLETE"
    assert gap_result["status"] == "COMPLETE"
    assert gap_result["bars"] < clean_result["bars"]


def test_session_boundary_is_not_bridged():
    first = _candles(45)
    second = _candles(45)
    second["timestamp"] = pd.date_range(
        "2026-12-02 09:15", periods=45, freq="min", tz="Asia/Kolkata"
    )
    combined = pd.concat([first, second], ignore_index=True)

    result = run_momentum_event_study(combined, horizon_minutes=10)

    # Each session is evaluated independently; no eligible window crosses dates.
    assert result["status"] == "COMPLETE"
    assert result["bars"] <= 2 * (45 - 20 - 10)


def test_duplicate_timestamps_do_not_inflate_bar_count():
    data = _candles()
    duplicated = pd.concat([data, data.iloc[[30]]], ignore_index=True)

    result = run_momentum_event_study(duplicated, horizon_minutes=10)
    baseline = run_momentum_event_study(data, horizon_minutes=10)

    assert result["bars"] == baseline["bars"]


def test_future_data_is_used_only_for_outcome_not_alert_side():
    data = _candles()
    baseline = run_momentum_event_study(data, horizon_minutes=10)
    changed = data.copy()
    changed.loc[80:, ["high", "low", "close"]] = [26000.0, 26000.0, 26000.0]
    revised = run_momentum_event_study(changed, horizon_minutes=10)

    # Alert count is determined by the same historical signal rule, not future labels.
    assert revised["alerts"] == baseline["alerts"]


def test_gap_immediately_after_signal_bar_invalidates_window():
    data = _candles()
    baseline = run_momentum_event_study(data, horizon_minutes=10)
    # Remove the minute immediately after the first eligible signal bar.
    with_boundary_gap = data.drop(index=21).reset_index(drop=True)
    revised = run_momentum_event_study(with_boundary_gap, horizon_minutes=10)

    assert revised["bars"] < baseline["bars"]
