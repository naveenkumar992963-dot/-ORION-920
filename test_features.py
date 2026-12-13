import pandas as pd
from orion920.research_features import add_features, add_forward_target
from orion920.data_quality import validate_candles

def sample():
    ts=pd.date_range("2026-01-01 09:15", periods=40, freq="min", tz="Asia/Kolkata")
    close=[100+i*0.1 for i in range(40)]
    return pd.DataFrame({"timestamp":ts,"open":[x-0.02 for x in close],"high":[x+0.05 for x in close],"low":[x-0.05 for x in close],"close":close,"volume":[100+i for i in range(40)]})

def test_feature_columns_exist():
    out=add_features(sample())
    assert "return_1m" in out and "vwap_deviation" in out and "return_z30" in out

def test_forward_target_is_shifted_future_label():
    out=add_forward_target(sample(),15)
    assert pd.isna(out.future_close.iloc[-1])
    assert out.future_close.iloc[0] == sample().close.iloc[15]

def test_ohlc_quality():
    assert validate_candles(sample()) == []
