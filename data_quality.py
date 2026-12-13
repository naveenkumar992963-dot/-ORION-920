import pandas as pd

def validate_candles(df: pd.DataFrame) -> list[str]:
    issues=[]
    if df.empty: return ["No candle rows returned"]
    required=["timestamp","open","high","low","close"]
    for c in required:
        if c not in df: issues.append(f"Missing column: {c}")
    if issues: return issues
    if df.timestamp.duplicated().any(): issues.append("Duplicate timestamps detected")
    if (df.high < df.low).any(): issues.append("High below Low detected")
    if (df.high < df[["open","close"]].max(axis=1)).any(): issues.append("High below Open/Close detected")
    if (df.low > df[["open","close"]].min(axis=1)).any(): issues.append("Low above Open/Close detected")
    if df[["open","high","low","close"]].isna().any().any(): issues.append("Null OHLC values detected")
    return issues
