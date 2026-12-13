
import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta, time

from orion920.storage import init_db, load_candles
from orion920.upstox_history import download_history
from orion920.config import NIFTY_INSTRUMENT_KEY
from orion920.data_quality import validate_candles
from orion920.phase2_research import (
    add_features,
    resample_candles,
    opening_snapshot,
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ORION-920 AQRM",
    layout="wide"
)

st.title("ORION-920 · AQRM")
st.caption(
    "Phase 2.1 — Timestamp & Multi-Timeframe Validation | "
    "Historical Data | Research Only | Manual Execution"
)

init_db()

st.warning(
    "Research system only. Prediction models, live CE/PE "
    "signals and automated order execution are not enabled."
)


# --------------------------------------------------
# DISPLAY HELPERS
# --------------------------------------------------

def show_percent(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value * 100:.4f}%"


def show_number(value, decimals=2):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def get_exact_return(data, minutes):
    """
    Calculate return using an exact earlier 1-minute candle.
    Both candles must belong to the same trading date.
    """

    result = {
        "return": np.nan,
        "start_time": None,
        "end_time": None,
        "start_close": np.nan,
        "end_close": np.nan,
        "points": np.nan,
        "status": "Insufficient data"
    }

    if len(data) < 2:
        return result

    latest = data.iloc[-1]
    end_time = latest["timestamp"]
    start_time = end_time - pd.Timedelta(minutes=minutes)

    result["start_time"] = start_time
    result["end_time"] = end_time
    result["end_close"] = float(latest["close"])

    if start_time.date() != end_time.date():
        result["status"] = "Different trading dates"
        return result

    matches = data[data["timestamp"] == start_time]

    if matches.empty:
        result["status"] = "Exact earlier candle unavailable"
        return result

    start_close = float(matches.iloc[-1]["close"])
    end_close = float(latest["close"])

    result["start_close"] = start_close
    result["points"] = end_close - start_close

    if not np.isfinite(start_close) or start_close <= 0:
        result["status"] = "Invalid starting price"
        return result

    result["return"] = end_close / start_close - 1
    result["status"] = "Available"

    return result


# --------------------------------------------------
# SIDEBAR: HISTORICAL DATA IMPORT
# --------------------------------------------------

with st.sidebar:

    st.subheader("Historical Import · Upstox V3")

    start = st.date_input(
        "From",
        value=date.today() - timedelta(days=28)
    )

    end = st.date_input(
        "To",
        value=date.today() - timedelta(days=1)
    )

    if st.button(
        "Download NIFTY 1-minute history",
        type="primary"
    ):

        try:
            with st.spinner("Downloading historical candles..."):
                n = download_history(start, end, 1)

            st.success(f"Saved/updated {n} candles")
            st.rerun()

        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")


# --------------------------------------------------
# INSTRUMENT CONFIGURATION
# --------------------------------------------------

st.subheader("Instrument Configuration")
st.code(NIFTY_INSTRUMENT_KEY or "Not configured")


# --------------------------------------------------
# LOAD HISTORICAL DATA
# --------------------------------------------------

df = load_candles(10000)

if df.empty:
    st.info(
        "Database is empty. Configure Upstox credentials "
        "and import historical data."
    )
    st.stop()


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

try:

    df = df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp", "open", "high", "low", "close"]
    )

    # Normalize all timestamps to Indian Standard Time.
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(
            "Asia/Kolkata"
        )
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(
            "Asia/Kolkata"
        )

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    df = df.sort_values("timestamp")

    duplicate_count = int(
        df.duplicated(subset=["timestamp"]).sum()
    )

    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    ).reset_index(drop=True)

    if df.empty:
        st.error("No valid OHLC candles available.")
        st.stop()

    # --------------------------------------------------
    # BASIC DATA QUALITY
    # --------------------------------------------------

    st.divider()
    st.header("Data Quality")

    issues = validate_candles(df)

    if issues:
        for issue in issues:
            st.error(issue)
    else:
        st.success("Basic OHLC data-quality checks passed.")

    st.metric("Duplicate timestamps removed", duplicate_count)

    
    # --------------------------------------------------
    # MARKET SESSION VALIDATION
    # --------------------------------------------------

    st.divider()
    st.header("Market Session Validation")

    minute_of_day = (
        df["timestamp"].dt.hour * 60
        + df["timestamp"].dt.minute
    )

    weekday_mask = df["timestamp"].dt.weekday < 5

    weekend_mask = ~weekday_mask

    premarket_mask = (
        weekday_mask
        & (minute_of_day < 9 * 60 + 15)
    )

    postmarket_mask = (
        weekday_mask
        & (minute_of_day >= 15 * 60 + 30)
    )

    session_mask = (
        weekday_mask
        & (minute_of_day >= 9 * 60 + 15)
        & (minute_of_day < 15 * 60 + 30)
    )

    valid_df = df.loc[session_mask].copy()
    excluded_df = df.loc[~session_mask].copy()

    excluded_df["exclusion_reason"] = np.select(
        [
            weekend_mask.loc[excluded_df.index],
            premarket_mask.loc[excluded_df.index],
            postmarket_mask.loc[excluded_df.index]
        ],
        [
            "Weekend",
            "Pre-market",
            "Post-market"
        ],
        default="Other invalid timestamp"
    )

    weekend_count = int(weekend_mask.sum())
    premarket_count = int(premarket_mask.sum())
    postmarket_count = int(postmarket_mask.sum())
    other_count = int(
        len(df) - len(valid_df)
        - weekend_count
        - premarket_count
        - postmarket_count
    )

    st.subheader("Candle Classification")

    a, b = st.columns(2)
    c, d = st.columns(2)

    a.metric("Valid Market Candles", f"{len(valid_df):,}")
    b.metric("Weekend Candles", f"{weekend_count:,}")
    c.metric("Pre-market Candles", f"{premarket_count:,}")
    d.metric("Post-market Candles", f"{postmarket_count:,}")

    st.metric("Other Invalid Timestamps", f"{other_count:,}")

    if len(excluded_df) > 0:

        st.warning(
            f"{len(excluded_df)} candles are excluded "
            "from research calculations."
        )

        with st.expander("Excluded Candle Breakdown"):

            reason_summary = (
                excluded_df["exclusion_reason"]
                .value_counts()
                .rename_axis("Reason")
                .reset_index(name="Count")
            )

            st.dataframe(
                reason_summary,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Excluded Candle Details")

            st.dataframe(
                excluded_df[
                    [
                        "timestamp",
                        "open",
                        "high",
                        "low",
                        "close",
                        "exclusion_reason"
                    ]
                ].tail(200),
                use_container_width=True,
                hide_index=True
            )

    if valid_df.empty:
        st.error(
            "No candles found inside regular NSE market hours."
        )
        st.stop()

    valid_df = valid_df.reset_index(drop=True)
    

    # --------------------------------------------------
    # CANDLE DATA SUMMARY
    # --------------------------------------------------

    st.divider()
    st.subheader("Historical Data Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Research Rows", f"{len(valid_df):,}")
    col2.metric("First Valid Candle", str(valid_df["timestamp"].iloc[0]))
    col3.metric("Latest Valid Candle", str(valid_df["timestamp"].iloc[-1]))

    # --------------------------------------------------
    # GAP VALIDATION
    # --------------------------------------------------

    st.divider()
    st.subheader("Missing Candle Diagnostics")

    time_diffs = (
        valid_df.groupby(valid_df["timestamp"].dt.date)["timestamp"]
        .diff()
        .dropna()
    )

    gap_count = int((time_diffs > pd.Timedelta(minutes=1)).sum())

    g1, g2 = st.columns(2)

    g1.metric("Gaps Greater Than 1 Minute", gap_count)
    g2.metric(
        "Largest Observed Gap",
        str(time_diffs.max()) if not time_diffs.empty else "N/A"
    )

    st.caption(
        "Gaps are counted within each date. Market breaks and "
        "missing candles are not automatically treated as continuous data."
    )

    # --------------------------------------------------
    # PHASE 2 FEATURE ENGINE
    # --------------------------------------------------

    st.divider()
    st.header("Phase 2.1 · Quantitative Research Engine")

    features_1m = add_features(valid_df)

    if features_1m.empty:
        st.error("Feature engine returned no data.")
        st.stop()

    features_1m = features_1m.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    latest_1m = features_1m.iloc[-1]

    # --------------------------------------------------
    # MULTI-TIMEFRAME RETURNS
    # --------------------------------------------------

    r1 = get_exact_return(features_1m, 1)
    r3 = get_exact_return(features_1m, 3)
    r5 = get_exact_return(features_1m, 5)

    st.subheader("Multi-Timeframe Returns")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Latest Close",
        show_number(latest_1m["close"])
    )

    c2.metric("1-Minute Return", show_percent(r1["return"]))
    c3.metric("3-Minute Return", show_percent(r3["return"]))
    c4.metric("5-Minute Return", show_percent(r5["return"]))

    # --------------------------------------------------
    # RETURN DIAGNOSTICS
    # --------------------------------------------------

    st.subheader("Return Calculation Diagnostics")

    diagnostic_rows = []

    for label, result in [
        ("1 minute", r1),
        ("3 minutes", r3),
        ("5 minutes", r5)
    ]:

        diagnostic_rows.append({
            "Timeframe": label,
            "Start Time": result["start_time"],
            "End Time": result["end_time"],
            "Start Close": show_number(result["start_close"]),
            "End Close": show_number(result["end_close"]),
            "Point Change": show_number(result["points"]),
            "Return": show_percent(result["return"]),
            "Status": result["status"]
        })

    diagnostics = pd.DataFrame(diagnostic_rows)

    st.dataframe(
        diagnostics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "All returns use exact earlier timestamps from the same "
        "trading date. Identical returns must be checked against "
        "the displayed starting and ending prices."
    )

    # --------------------------------------------------
    # TIMEFRAME RESEARCH
    # --------------------------------------------------

    st.divider()
    st.subheader("Timeframe Research")

    timeframe = st.selectbox(
        "Select Research Timeframe",
        [1, 3, 5],
        format_func=lambda x: f"{x}-minute"
    )

    if timeframe == 1:
        view = features_1m.copy()
    else:
        resampled = resample_candles(
            valid_df,
            timeframe
        )
        view = add_features(resampled)

    if view.empty:
        st.warning(
            "Not enough complete candles for this timeframe."
        )
        st.stop()

    view = view.sort_values("timestamp").reset_index(drop=True)
    latest = view.iloc[-1]

    st.caption(f"Selected timeframe: {timeframe}-minute")

    st.dataframe(
        view.tail(100),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # SELECTED TIMEFRAME INDICATORS
    # --------------------------------------------------

    st.divider()
    st.subheader(f"Research Indicators · {timeframe}-minute")

    i1, i2, i3 = st.columns(3)

    i1.metric(
        "Session VWAP",
        show_number(latest.get("vwap_session", np.nan))
    )

    i2.metric(
        "VWAP Deviation",
        show_percent(latest.get("vwap_deviation", np.nan))
    )

    i3.metric(
        "Volume Z-score",
        show_number(latest.get("volume_z20", np.nan))
    )

    volume_available = latest.get("volume_available", False)

    if pd.isna(volume_available):
        volume_available = False

    if not bool(volume_available):
        st.info(
            "Real traded volume is unavailable for this instrument. "
            "VWAP and Volume Z-score are not reliable."
        )

    # --------------------------------------------------
    # REALIZED VOLATILITY
    # --------------------------------------------------

    st.divider()
    st.subheader("Realized Volatility")

    v1, v2 = st.columns(2)

    v1.metric(
        "5-period Realized Volatility",
        show_number(latest.get("realized_vol_5", np.nan), 6)
    )

    v2.metric(
        "15-period Realized Volatility",
        show_number(latest.get("realized_vol_15", np.nan), 6)
    )

    # --------------------------------------------------
    # OPENING SNAPSHOT
    # --------------------------------------------------

    st.divider()
    st.subheader("Opening Snapshot · 9:15–9:19")

    try:

        local_time = features_1m["timestamp"].dt.tz_convert(
            "Asia/Kolkata"
        )

        latest_day = local_time.dt.date.max()

        day_data = features_1m[
            local_time.dt.date == latest_day
        ].copy()

        snapshot = opening_snapshot(day_data)

        st.json(snapshot)

    except Exception as e:

        st.warning(
            f"Opening snapshot unavailable: {type(e).__name__}: {e}"
        )

    # --------------------------------------------------
    # RESEARCH STATUS
    # --------------------------------------------------

    st.divider()
    st.subheader("Research Engine Status")

    st.write(
        "Phase 2.1 includes historical OHLC data, "
        "market-session validation, duplicate timestamp checks, "
        "missing-candle diagnostics, exact multi-timeframe returns, "
        "momentum, volatility and opening-range analysis."
    )

    st.info(
        "Prediction models, calibrated probabilities, live signals "
        "and automated execution are not enabled."
    )

except Exception as e:

    st.error(
        f"Research Engine Error: {type(e).__name__}: {e}"
    )
    
