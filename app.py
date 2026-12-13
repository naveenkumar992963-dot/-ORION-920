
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

st.set_page_config(
    page_title="ORION-920 AQRM",
    layout="wide"
)

st.title("ORION-920 · AQRM")
st.caption(
    "Phase 2 — Research features | Historical data | "
    "Research only | Manual execution"
)

init_db()

st.warning(
    "यह Research Dashboard है। अभी live prediction, "
    "CE/PE signal या order execution उपलब्ध नहीं है।"
)


def show_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.4f}%"


def show_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}f}"


with st.sidebar:
    st.subheader("Historical import · Upstox V3")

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
            with st.spinner("Downloading candles..."):
                n = download_history(start, end, 1)

            st.success(f"Saved/updated {n} candles")
            st.rerun()

        except Exception as e:
            st.error(str(e))


st.subheader("Instrument configuration")
st.code(NIFTY_INSTRUMENT_KEY or "Not configured")

df = load_candles(10000)

if df.empty:
    st.info(
        "Database is empty. Configure Upstox credentials "
        "and import historical data."
    )

else:
    try:
        df = df.copy()

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce"
        )

        df = df.dropna(subset=["timestamp"])
        df = df.sort_values("timestamp")
        df = df.drop_duplicates(
            subset=["timestamp"],
            keep="last"
        ).reset_index(drop=True)

        issues = validate_candles(df)

        if issues:
            st.error(
                "Data quality issues: " + "; ".join(issues)
            )
        else:
            st.success(
                "Basic OHLC data-quality checks passed."
            )

        st.metric("Historical rows", len(df))

        st.divider()
        st.header("Phase 2 · Research Engine")

        # Base 1-minute features
        features_1m = add_features(df)

        if features_1m.empty:
            st.warning("No valid candle data available.")
            st.stop()

        latest_1m = features_1m.iloc[-1]

        # Calculate returns explicitly from 1-minute closes
        close = features_1m["close"]

        return_1m = (
            close.iloc[-1] / close.iloc[-2] - 1
            if len(close) >= 2 else np.nan
        )

        return_3m = (
            close.iloc[-1] / close.iloc[-4] - 1
            if len(close) >= 4 else np.nan
        )

        return_5m = (
            close.iloc[-1] / close.iloc[-6] - 1
            if len(close) >= 6 else np.nan
        )

        st.subheader("Multi-Timeframe Returns")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Latest Close",
            show_number(latest_1m["close"])
        )

        c2.metric(
            "1-minute Return",
            show_percent(return_1m)
        )

        c3.metric(
            "3-minute Return",
            show_percent(return_3m)
        )

        c4.metric(
            "5-minute Return",
            show_percent(return_5m)
        )

        st.divider()
        st.subheader("Timeframe Research")

        timeframe = st.selectbox(
            "Select timeframe",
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
                "Real traded volume is unavailable. "
                "VWAP and Volume Z-score cannot be reliably calculated."
            )

        st.divider()
        st.subheader("Volatility")

        v1, v2 = st.columns(2)

        v1.metric(
            "5-period realized volatility",
            show_number(
                latest["realized_vol_5"], 6
            )
        )

        v2.metric(
            "15-period realized volatility",
            show_number(
                latest["realized_vol_15"], 6
            )
        )

        st.divider()
        st.subheader("Opening Snapshot · 9:15–9:19")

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
            st.info(
                f"Opening snapshot unavailable: {e}"
            )

    except Exception as e:
        st.error(
            f"Research calculation error: {e}"
        )

st.divider()

st.subheader("Research layers planned")

st.write(
    "Descriptive features → regime research → "
    "calibrated probabilities → 15-minute point forecast "
    "→ options valuation. Predictive layers will be activated "
    "only after chronological out-of-sample validation."
)
