import pandas as pd

from orion920.market_clock import is_nse_market_open


def test_regular_nse_weekday_session_uses_ist():
    holidays = []
    assert is_nse_market_open("2026-12-17T09:15:00+05:30", holidays)
    assert is_nse_market_open("2026-12-17T15:29:59+05:30", holidays)
    assert not is_nse_market_open("2026-12-17T09:14:59+05:30", holidays)
    assert not is_nse_market_open("2026-12-17T15:30:00+05:30", holidays)


def test_weekends_are_closed_without_special_session():
    assert not is_nse_market_open("2026-12-19T11:00:00+05:30", [])


def test_nse_trading_holiday_is_closed():
    holidays = [{
        "date": "2026-12-17",
        "holiday_type": "TRADING_HOLIDAY",
        "closed_exchanges": ["NSE", "NFO"],
        "open_exchanges": [],
    }]
    assert not is_nse_market_open("2026-12-17T11:00:00+05:30", holidays)


def test_special_nse_session_uses_exchange_published_timestamps():
    start = int(pd.Timestamp("2026-12-19T10:00:00+05:30").timestamp() * 1000)
    end = int(pd.Timestamp("2026-12-19T13:00:00+05:30").timestamp() * 1000)
    holidays = [{
        "date": "2026-12-19",
        "holiday_type": "SPECIAL_TIMING",
        "closed_exchanges": [],
        "open_exchanges": [{"exchange": "NSE", "start_time": start, "end_time": end}],
    }]
    assert is_nse_market_open("2026-12-19T11:00:00+05:30", holidays)
    assert not is_nse_market_open("2026-12-19T09:30:00+05:30", holidays)
    assert not is_nse_market_open("2026-12-19T13:00:00+05:30", holidays)


def test_naive_timestamps_are_interpreted_as_ist():
    assert is_nse_market_open("2026-12-17 10:00:00", [])
