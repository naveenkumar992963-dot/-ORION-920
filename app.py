import streamlit as st
from datetime import date, timedelta
from orion920.storage import init_db, load_candles
from orion920.upstox_history import download_history
from orion920.config import NIFTY_INSTRUMENT_KEY
from orion920.data_quality import validate_candles

st.set_page_config(page_title="ORION-920 AQRM", layout="wide")
st.title("ORION-920 · AQRM")
st.caption("Phase 1 — Data foundation | Research only | Manual execution | No order placement")
init_db()
st.warning("यह चरण डेटा संग्रह और गुणवत्ता जाँच है। अभी कोई live prediction, CE/PE signal या order execution उपलब्ध नहीं है।")
with st.sidebar:
    st.subheader("Historical import · Upstox V3")
    start=st.date_input("From", value=date.today()-timedelta(days=28))
    end=st.date_input("To", value=date.today()-timedelta(days=1))
    if st.button("Download NIFTY 1-minute history", type="primary"):
        try:
            with st.spinner("Downloading candles..."):
                n=download_history(start,end,1)
            st.success(f"Saved/updated {n} candles")
        except Exception as e: st.error(str(e))

st.subheader("Instrument configuration")
st.code(NIFTY_INSTRUMENT_KEY or "NIFTY_INSTRUMENT_KEY not configured")
df=load_candles(3000)
if df.empty:
    st.info("Database is empty. Configure your local .env and import historical data.")
else:
    st.metric("Rows shown",len(df))
    parsed=df.copy(); parsed["timestamp"]=__import__("pandas").to_datetime(parsed.timestamp, errors="coerce")
    issues=validate_candles(parsed)
    if issues:
        st.error("Data quality issues: " + "; ".join(issues))
    else: st.success("Basic OHLC data-quality checks passed for displayed rows.")
    st.dataframe(df, use_container_width=True, hide_index=True)
st.subheader("Research layers planned")
st.write("Descriptive features → regime research → calibrated probabilities → 15-minute point forecast → options valuation. Each predictive layer will be activated only after chronological out-of-sample validation.")
