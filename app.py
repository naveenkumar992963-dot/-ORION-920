
import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta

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
    "Phase 2 — Quantitative Research Foundation | "
    "Historical Data | Research Only | Manual Execution"
)

init_db()

st.warning(
    "Research system only. Live prediction, CE/PE signals "
    "and automated order execution are not enabled."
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
    Calculate return only when an exact earlier timestamp exists.
    Avoids treating missing candles as consecutive minutes.
    """

    if len(data) < 2:
        return {
            "return": np.nan,
            "start_time": None,
            "end_time": None,
            "status": "Insufficient data"
        }

    latest = data.iloc[-1]
    end_time = latest["timestamp"]
    start_time = end_time - pd.Timedelta(minutes=minutes)

    matches = data[data["timestamp"] == start_time]

    if matches.empty:
        return {
            "return": np.nan,
            "start_time": start_time,
            "end_time": end_time,
            "status": "Exact earlier candle unavailable"
        }

    start_close = float(matches.iloc[-1]["close"])
    end_close = float(latest["close"])

    if start_close <= 0:
        return {
            "return": np.nan,
            "start_time": start_time,
            "end_time": end_time,
            "status": "Invalid starting price"
        }

    result = end_close / start_close - 1

    return {
        "return": result,
        "start_time": start_time,
        "end_time": end_time,
        "status": "Available"
    }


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
            st.error(str(e))


# --------------------------------------------------
# INSTRUMENT CONFIGURATION
# --------------------------------------------------

st.subheader("Instrument Configuration")

st.code(
    NIFTY_INSTRUMENT_KEY or "Not configured"
)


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

    df = df.sort_values("timestamp")

    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    ).reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume"]:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    if df.empty:
        st.error("No valid OHLC candles available.")
        st.stop()

    # --------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------

    st.divider()
    st.header("Data Quality")

    issues = validate_candles(df)

    if issues:

        for issue in issues:
            st.error(issue)

    else:

        st.success(
            "Basic OHLC data-quality checks passed."
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical Rows",
        f"{len(df):,}"
    )

    col2.metric(
        "First Candle",
        str(df["timestamp"].iloc[0])
    )

    col3.metric(
        "Latest Candle",
        str(df["timestamp"].iloc[-1])
    )

    # --------------------------------------------------
    # PHASE 2 FEATURE ENGINE
    # --------------------------------------------------

    st.divider()
    st.header("Phase 2 · Quantitative Research Engine")

    features_1m = add_features(df)

    if features_1m.empty:
        st.error("Feature engine returned no data.")
        st.stop()

    latest_1m = features_1m.iloc[-1]

    # --------------------------------------------------
    # EXACT MULTI-TIMEFRAME RETURNS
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

    c2.metric(
        "1-Minute Return",
        show_percent(r1["return"])
    )

    c3.metric(
        "3-Minute Return",
        show_percent(r3["return"])
    )

    c4.metric(
        "5-Minute Return",
        show_percent(r5["return"])
    )

    # --------------------------------------------------
    # RETURN DIAGNOSTICS
    # --------------------------------------------------

    with st.expander("Return Calculation Diagnostics"):

        diagnostics = pd.DataFrame([

            {
                "Timeframe": "1 minute",
                "Start Time": r1["start_time"],
                "End Time": r1["end_time"],
                "Return": show_percent(r1["return"]),
                "Status": r1["status"]
            },

            {
                "Timeframe": "3 minutes",
                "Start Time": r3["start_time"],
                "End Time": r3["end_time"],
                "Return": show_percent(r3["return"]),
                "Status": r3["status"]
            },

            {
                "Timeframe": "5 minutes",
                "Start Time": r5["start_time"],
                "End Time": r5["end_time"],
                "Return": show_percent(r5["return"]),
                "Status": r5["status"]
            }

        ])

        st.dataframe(
            diagnostics,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Returns are calculated only when the exact "
            "earlier timestamp exists."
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
            df,
            timeframe
        )

        view = add_features(resampled)

    if view.empty:

        st.warning(
            "Not enough complete candles for this timeframe."
        )

        st.stop()

    latest = view.iloc[-1]

    st.caption(
        f"Selected timeframe: {timeframe}-minute"
    )

    st.dataframe(
        view.tail(100),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # SELECTED TIMEFRAME INDICATORS
    # --------------------------------------------------

    st.divider()

    st.subheader(
        f"Research Indicators · {timeframe}-minute"
    )

    i1, i2, i3 = st.columns(3)

    i1.metric(
        "Session VWAP",
        show_number(latest["vwap_session"])
    )

    i2.metric(
        "VWAP Deviation",
        show_percent(latest["vwap_deviation"])
    )

    i3.metric(
        "Volume Z-score",
        show_number(latest["volume_z20"])
    )

    if (
        "volume_available" in latest.index
        and not bool(latest["volume_available"])
    ):

        st.info(
            "Real traded volume is unavailable for this "
            "instrument. VWAP and Volume Z-score are not reliable."
        )

    # --------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------

    st.divider()
    st.subheader("Realized Volatility")

    v1, v2 = st.columns(2)

    v1.metric(
        "5-period Realized Volatility",
        show_number(
            latest["realized_vol_5"],
            6
        )
    )

    v2.metric(
        "15-period Realized Volatility",
        show_number(
            latest["realized_vol_15"],
            6
        )
    )

    # --------------------------------------------------
    # OPENING SNAPSHOT
    # --------------------------------------------------

    st.divider()

    st.subheader(
        "Opening Snapshot · 9:15–9:19"
    )

    try:

        timestamps = features_1m["timestamp"]

        if timestamps.dt.tz is not None:

            local_time = timestamps.dt.tz_convert(
                "Asia/Kolkata"
            )

        else:

            local_time = timestamps

        latest_day = local_time.dt.date.max()

        day_data = features_1m[
            local_time.dt.date == latest_day
        ]

        snapshot = opening_snapshot(day_data)

        st.json(snapshot)

    except Exception as e:

        st.warning(
            f"Opening snapshot unavailable: {e}"
        )

    # --------------------------------------------------
    # RESEARCH STATUS
    # --------------------------------------------------

    st.divider()

    st.subheader("Research Engine Status")

    st.write(
        "Phase 2 includes historical OHLC data, "
        "data-quality checks, multi-timeframe returns, "
        "momentum, volatility, VWAP availability checks "
        "and opening-range analysis."
    )

    st.info(
        "Prediction models, calibrated probabilities, "
        "live signals and automated execution are not enabled."
    )

except Exception as e:

    st.error(
        f"Research Engine Error: {type(e).__name__}: {e}"
    )
    
