import pandas as pd

from orion920.multi_timeframe import _completed_bars


def test_resampler_excludes_unfinished_and_incomplete_groups():
    now = pd.Timestamp.now(tz="Asia/Kolkata").floor("min")
    start = now - pd.Timedelta(minutes=14)
    timestamps = pd.date_range(start=start, periods=14, freq="min")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "open": range(100, 114),
        "high": range(101, 115),
        "low": range(99, 113),
        "close": range(100, 114),
        "volume": [10] * 14,
    })
    three = _completed_bars(frame, 3)
    five = _completed_bars(frame, 5)
    assert len(three) <= 4
    assert len(five) <= 2
    assert (three["timestamp"] + pd.Timedelta(minutes=3) <= now).all()
    assert (five["timestamp"] + pd.Timedelta(minutes=5) <= now).all()
