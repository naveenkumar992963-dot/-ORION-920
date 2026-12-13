
import streamlit as st
import pandas as pd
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

st.set_page_config(page_title="ORION-920 AQRM", layout="wide")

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

    if st.button("Download NIFTY 1-minute history", type="primary"):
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
    df = df.copy()
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    df = df.dropna(subset=["timestamp"])

    issues = validate_candles(df)

    if issues:
        st.error("Data quality issues: " + "; ".join(issues))
    else:
        st.success("Basic OHLC data-quality checks passed.")

    st.metric("Historical rows", len(df))

    st.divider()
    st.header("Phase 2 · Research Engine")

    try:
        features = add_features(df)

        latest = features.iloc[-1]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Latest Close", f"{latest['close']:.2f}")
        c2.metric(
            "1-minute Return",
            f"{latest['return_1m'] * 100:.4f}%"
            if pd.notna(latest["return_1m"]) else "N/A"
        )
        c3.metric(
            "3-minute Return",
            f"{latest['return_3m'] * 100:.4f}%"
            if pd.notna(latest["return_3m"]) else "N/A"
        )
        c4.metric(
            "5-minute Return",
            f"{latest['return_5m'] * 100:.4f}%"
            if pd.notna(latest["return_5m"]) else "N/A"
        )

        st.subheader("Timeframe Research")

        timeframe = st.selectbox(
            "Select timeframe",
            [1, 3, 5],
            format_func=lambda x: f"{x}-minute"
        )

        if timeframe == 1:
            view = features
        else:
            view = resample_candles(df, timeframe)
            view = add_features(view)

        st.dataframe(
            view.tail(100),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Research Indicators")

        i1, i2, i3 = st.columns(3)

        i1.metric(
            "Session VWAP",
            f"{latest['vwap_session']:.2f}"
            if pd.notna(latest["vwap_session"]) else "N/A"
        )

        i2.metric(
            "VWAP Deviation",
            f"{latest['vwap_deviation'] * 100:.4f}%"
            if pd.notna(latest["vwap_deviation"]) else "N/A"
        )

        i3.metric(
            "Volume Z-score",
            f"{latest['volume_z20']:.2f}"
            if pd.notna(latest["volume_z20"]) else "N/A"
        )

        st.subheader("Volatility")

        v1, v2 = st.columns(2)

        v1.metric(
            "5-minute realized volatility",
            f"{latest['realized_vol_5']:.6f}"
            if pd.notna(latest["realized_vol_5"]) else "N/A"
        )

        v2.metric(
            "15-minute realized volatility",
            f"{latest['realized_vol_15']:.6f}"
            if pd.notna(latest["realized_vol_15"]) else "N/A"
        )

        st.subheader("Opening Snapshot · 9:15–9:19")

        try:
            local_time = (
                features["timestamp"]
                .dt.tz_convert("Asia/Kolkata")
            )
            latest_day = local_time.dt.date.max()

            day_data = features[
                local_time.dt.date == latest_day
            ]

            snapshot = opening_snapshot(day_data)

            st.json(snapshot)

        except Exception as e:
            st.info(f"Opening snapshot unavailable: {e}")

    except Exception as e:
        st.error(f"Research calculation error: {e}")

    st.divider()
    st.subheader("Research layers planned")

    st.write(
        "Descriptive features → regime research → "
        "calibrated probabilities → 15-minute point forecast "
        "→ options valuation. Predictive layers will be activated "
        "only after chronological out-of-sample validation."
    )
    
