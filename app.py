
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, timedelta

from orion920.storage import init_db, load_candles, save_candles
from orion920.upstox_history import download_history
from orion920.config import NIFTY_INSTRUMENT_KEY
from orion920.data_quality import validate_candles
from orion920.upstox_live import (
    UpstoxAPIError,
    get_access_token,
    get_expiry_dates,
    get_option_chain,
    option_chain_to_frame,
    get_ltp,
    get_intraday_candles,
    get_option_lot_size_map,
    get_market_holidays,
)
from orion920.market_clock import is_nse_market_open

from orion920.phase2_research import (
    add_features,
    resample_candles,
    opening_snapshot,
)

from orion920.phase2_integrity import (
    prepare_backtest_dataset,
)

from orion920.phase2_backtest import (
    calculate_future_outcomes,
    summarize_backtest_outcomes,
)

from orion920.phase2_signal_research import (
    analyze_signal_features,
    feature_research_summary,
    research_status,
)

from orion920.phase2_validation import (
    run_walk_forward_validation,
)

from orion920.phase2_diagnostics import (
    run_model_diagnostics,
)

from orion920.phase2_model_improvement import (
    run_model_improvement,
)

from orion920.phase2_model_stability import (
    analyze_model_stability,
)

from orion920.phase2_robustness import (
    analyze_robustness,
)

from orion920.phase3_audit import (
    run_phase3_audit,
)

from orion920.phase3_advanced_validation import (
    analyze_advanced_validation,
)

from orion920.phase3_calibration import (
    analyze_probability_calibration,
)

from orion920.phase3_regime import (
    analyze_market_regimes,
)

from orion920.phase3_regime_validation import (
    analyze_regime_performance,
)

from orion920.phase3_regime_stability import (
    analyze_regime_stability,
)

from orion920.phase3_regime_generalization import (
    analyze_regime_generalization,
)

from orion920.phase3_regime_drift import (
    analyze_regime_drift,
)

from orion920.phase3_integrated_reliability import (
    assess_research_reliability,
)

from orion920.phase3_statistical_significance import (
    analyze_statistical_significance,
)

from orion920.phase3_final_readiness import (
    assess_final_readiness,
)

from orion920.quant_strategy import evaluate_quant_strategy, detect_momentum_alert
from orion920.momentum_backtest import run_momentum_event_study
from orion920.strategy_lab import evaluate_all_strategies
from orion920.multi_timeframe import evaluate_multi_timeframe
from orion920.risk_engine import calculate_position_risk
from orion920.market_stream import UpstoxMarketStream
from orion920.trade_lock import (
    init_trade_state, get_active_trade, open_trade, evaluate_exit, close_trade,
)

@st.cache_resource(show_spinner=False)
def start_nifty_market_stream(access_token: str, instrument_key: str):
    """One persistent SDK WebSocket worker per token/instrument in this process."""
    return UpstoxMarketStream(access_token, instrument_key).start()



# ==================================================
# ORION-920 AQRM
# PHASE 2.3
# ==================================================

st.set_page_config(
    page_title="ORION-920 AQRM",
    layout="wide"
)


st.markdown("""
<style>
/* ORION-920 visual-only theme: preserve all existing widgets, layout and logic */
:root {
  --orion-bg: #07111f;
  --orion-panel: #101e31;
  --orion-panel-2: #14263d;
  --orion-border: rgba(117, 166, 214, .22);
  --orion-text: #e8f1fb;
  --orion-muted: #9bb0c8;
  --orion-cyan: #38c8f2;
  --orion-blue: #5688ff;
  --orion-green: #28d79a;
  --orion-red: #ff647c;
  --orion-purple: #a78bfa;
  --orion-amber: #ffc45c;
}
.stApp {
  background:
    radial-gradient(ellipse at 8% 0%, rgba(38, 119, 190, .16), transparent 34%),
    radial-gradient(ellipse at 92% 4%, rgba(130, 75, 210, .12), transparent 30%),
    linear-gradient(145deg, #07111f 0%, #0a1728 55%, #0b1424 100%);
  color: var(--orion-text);
}
[data-testid="stHeader"] { background: rgba(7,17,31,.78); }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1600px; }
h1 { color: #f4f8ff !important; letter-spacing: -.035em; font-weight: 800 !important; }
h2, h3 { color: #dcecff !important; font-weight: 700 !important; }
h1, h2, h3 { text-shadow: 0 2px 18px rgba(56,200,242,.10); }
p, label, [data-testid="stMarkdownContainer"] { color: var(--orion-text); }
small, .stCaption, [data-testid="stCaptionContainer"] { color: var(--orion-muted) !important; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(21,43,68,.96), rgba(13,29,48,.96));
  border: 1px solid var(--orion-border);
  border-radius: 15px;
  padding: 15px 17px;
  box-shadow: 0 10px 28px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.035);
}
[data-testid="stMetricLabel"] { color: #9fc2e8 !important; font-weight: 650; }
[data-testid="stMetricValue"] { color: #f3f8ff !important; font-weight: 800; }
[data-testid="stMetricDelta"] { font-weight: 700; }
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stExpander"], [data-testid="stForm"] {
  background: rgba(15,31,51,.72);
  border: 1px solid var(--orion-border);
  border-radius: 14px;
}
[data-testid="stTabs"] button[role="tab"] {
  color: #a9bfd9;
  border-radius: 10px 10px 0 0;
  font-weight: 650;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: #54d5ff !important;
  border-bottom: 3px solid #38c8f2 !important;
  background: rgba(56,200,242,.08);
}
.stButton > button, .stDownloadButton > button {
  color: #f7fbff;
  background: linear-gradient(110deg, #176da8, #5148a8);
  border: 1px solid rgba(113,190,255,.35);
  border-radius: 10px;
  font-weight: 700;
  transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #5bd6ff;
  box-shadow: 0 0 18px rgba(56,200,242,.22);
  transform: translateY(-1px);
}
[data-testid="stAlert"] {
  border-radius: 12px;
  border: 1px solid rgba(111,174,230,.25);
  background: rgba(20,43,68,.82);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--orion-border);
  border-radius: 12px;
  overflow: hidden;
}
[data-testid="stDataFrame"] [role="grid"] { background: #0d1b2d; }
input, textarea, [data-baseweb="select"] > div {
  background-color: #102239 !important;
  color: #eaf4ff !important;
  border-color: rgba(117,166,214,.32) !important;
  border-radius: 9px !important;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1b2d, #101a30);
  border-right: 1px solid var(--orion-border);
}
[data-testid="stSidebar"] * { color: #dcecff; }
hr { border-color: rgba(117,166,214,.20) !important; }
[data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg,#28d79a,#38c8f2,#a78bfa); }
[data-testid="stStatusWidget"] { border-radius: 10px; }
code { color: #83ddff !important; background: rgba(56,200,242,.09) !important; }
@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
  [data-testid="stMetric"] { padding: 11px 12px; }
}
</style>
""", unsafe_allow_html=True)


st.title("ORION-920 · AQRM")

st.caption(
    "Phase 2.3 — Historical Research, Data Integrity "
    "& Backtesting | Research Only | Manual Execution"
)

init_db()

# Automatic dashboard rerun: user should not need to press Refresh/Fetch.
# REST requests below are individually throttled through session state.
st_autorefresh(interval=3000, key="orion920_market_auto_refresh")

st.warning(
    "Research system only. This dashboard does not provide "
    "validated predictions, live CE/PE signals or automated orders."
)

# Render live NIFTY first and the decision panel immediately below it.
market_panel = st.container()
signal_panel = st.container()



def select_best_option_contract(option_frame, requested_side, option_age_seconds):
    """Rank a manually selected CE/PE side for display; never overrides signal gates."""
    if not isinstance(option_frame, pd.DataFrame) or option_frame.empty:
        return None, "Option chain is unavailable."
    if option_age_seconds is None or not (0 <= option_age_seconds <= 15):
        return None, "Option-chain snapshot is stale (must be 15 seconds or newer)."
    side = "CE" if str(requested_side).upper().startswith("CALL") else "PE"
    candidates = option_frame[option_frame["side"].astype(str).str.upper() == side].copy()
    required = ["strike", "ltp", "bid_price", "ask_price", "volume", "oi", "delta", "quote_age_seconds"]
    missing = [name for name in required if name not in candidates.columns]
    if missing:
        return None, "Missing option-chain fields: " + ", ".join(missing)
    for name in required:
        candidates[name] = pd.to_numeric(candidates[name], errors="coerce")
    candidates = candidates.dropna(subset=required)
    candidates = candidates[
        (candidates["quote_age_seconds"] <= 15)
        & (candidates["bid_price"] > 0)
        & (candidates["ask_price"] > candidates["bid_price"])
        & (candidates["ltp"] > 0)
        & (candidates["volume"] > 0)
        & (candidates["oi"] > 0)
    ].copy()
    if candidates.empty:
        return None, "No fresh, liquid contract is available for this option type."
    candidates["abs_delta"] = candidates["delta"].abs()
    candidates["spread_pct"] = (candidates["ask_price"] - candidates["bid_price"]) / candidates["ask_price"]
    candidates = candidates[
        candidates["abs_delta"].between(0.30, 0.70)
        & (candidates["spread_pct"] <= 0.08)
    ].copy()
    if candidates.empty:
        return None, "No contract passed |delta| 0.30–0.70 and spread ≤8% filters."
    def rank(s, ascending=True):
        return s.rank(pct=True, ascending=ascending).fillna(0.0)
    candidates["liquidity_score"] = (
        0.40 * rank(candidates["volume"])
        + 0.25 * rank(candidates["oi"])
        + 0.35 * rank(candidates["spread_pct"], ascending=False)
    )
    candidates["delta_score"] = 1.0 - ((candidates["abs_delta"] - 0.50).abs() / 0.20).clip(0, 1)
    candidates["selection_score"] = 0.55 * candidates["liquidity_score"] + 0.45 * candidates["delta_score"]
    return candidates.sort_values(
        ["selection_score", "volume", "oi"], ascending=[False, False, False]
    ).iloc[0], "Highest score using delta near 0.50, spread, volume and OI."

def build_top_signal(data, option_frame, option_age_seconds, lot_size_map=None):
    """Conservative experimental multi-timeframe candidate; never places orders."""
    result = {"signal": "NO TRADE", "reason": "Signal prerequisites not met.", "side": None,
              "strike": None, "premium": None, "entry": None, "stop": None,
              "target1": None, "target2": None, "target3": None, "confidence": 0, "checks": [],
              "bid": None, "ask": None, "delta": None, "spread_pct": None,
              "volume": None, "oi": None, "selection_method": None, "test_accuracy": None, "test_mae": None, "predicted_return": None, "regime": "UNCLASSIFIED"}
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if data is None or len(data) < 60:
        result["reason"] = "Insufficient validated 1-minute candles (minimum 60)."
        return result
    d = data.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize("Asia/Kolkata")
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert("Asia/Kolkata")
    d = d.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    # Signals use closed 1-minute candles only, never the in-progress bar.
    d = d.loc[d["timestamp"] + pd.Timedelta(minutes=1) <= now].copy()
    if d.empty:
        result["reason"] = "No completed 1-minute candle is available yet."
        return result
    latest_time = d["timestamp"].iloc[-1]
    age = (now - latest_time).total_seconds()
    market_open = is_nse_market_open(
        now, st.session_state.get("orion920_nse_holidays")
    )
    market_fresh = age >= -60 and age <= 120 and latest_time.date() == now.date()
    result["checks"].append(f"1M candle age: {age:.0f}s")
    if not market_open:
        result["reason"] = "NSE market is closed. Signal generation is disabled outside market hours."
        return result
    if not market_fresh:
        result["reason"] = "Latest NIFTY candle is stale or not from today's session."
        return result

    quant = evaluate_quant_strategy(d)
    result["checks"].append(
        f"Quant model: train={quant.get('train_rows', 0)}, holdout={quant.get('holdout_rows', 0)}, "
        f"holdout directional accuracy={quant.get('holdout_accuracy')} (diagnostic only; not a fixed pass/fail gate)"
    )
    result["checks"].append(f"Market regime: {quant.get('regime', 'UNCLASSIFIED')}")
    result["checks"].append(f"Predicted 5-minute log return: {quant.get('predicted_return')}")
    if quant.get("status") != "RESEARCH_CANDIDATE":
        result["reason"] = quant.get("reason", "Quantitative model did not pass research gates.")
        return result

    mtf = evaluate_multi_timeframe(d)
    for timeframe, frame_result in mtf["timeframes"].items():
        result["checks"].append(
            f"{timeframe}: status={frame_result.get('status')}, "
            f"side={frame_result.get('side')}, "
            f"holdout={frame_result.get('holdout_accuracy')}"
        )
    if mtf.get("status") != "CONFIRMED":
        result["reason"] = mtf.get("reason", "Multi-timeframe confirmation failed.")
        return result
    side = quant["side"]
    result["checks"].append("Decision source: chronological Ridge regression + volatility/regime gate; EMA crossover is not used as the primary signal.")

    if not isinstance(option_frame, pd.DataFrame) or option_frame.empty or option_age_seconds is None or not (0 <= option_age_seconds <= 15):
        result["reason"] = "Fresh option-chain snapshot (15 seconds or less) is required."
        return result
    spot_values = pd.to_numeric(option_frame.get("underlying_spot"), errors="coerce").dropna()
    if spot_values.empty:
        result["reason"] = "Underlying spot price is missing from option chain."
        return result
    spot = float(spot_values.iloc[-1])
    candidates = option_frame[option_frame["side"].astype(str).str.upper() == side].copy()
    for col in ("strike", "ltp", "bid_price", "ask_price", "volume", "oi", "delta", "quote_age_seconds"):
        if col not in candidates.columns:
            result["reason"] = f"Option chain is missing required field: {col}."
            return result
        candidates[col] = pd.to_numeric(candidates[col], errors="coerce")
    candidates = candidates.dropna(subset=["strike", "ltp", "bid_price", "ask_price", "volume", "oi", "delta", "quote_age_seconds"])
    candidates = candidates[(candidates["quote_age_seconds"] <= 15)
                            & (candidates["bid_price"] > 0)
                            & (candidates["ask_price"] > candidates["bid_price"])
                            & (candidates["ltp"] > 0)
                            & (candidates["volume"] > 0)
                            & (candidates["oi"] > 0)]
    if candidates.empty:
        result["reason"] = "No liquid contract with valid bid/ask, volume, OI and Greeks is available."
        return result

    # Rank contracts by tradability and useful directional exposure, NOT by nearest strike.
    # Delta target is |0.50| for both CE and PE; spread, volume and OI are also considered.
    candidates["abs_delta"] = candidates["delta"].abs()
    candidates["spread"] = candidates["ask_price"] - candidates["bid_price"]
    candidates["spread_pct"] = candidates["spread"] / candidates["ask_price"]
    candidates = candidates[(candidates["abs_delta"] >= 0.30)
                            & (candidates["abs_delta"] <= 0.70)
                            & (candidates["spread_pct"] <= 0.08)]
    if candidates.empty:
        result["reason"] = "No contract passed delta (0.30–0.70) and spread (≤8%) quality filters."
        return result

    def percentile_rank(series, ascending=True):
        return series.rank(pct=True, ascending=ascending).fillna(0.0)

    candidates["liquidity_score"] = (
        0.40 * percentile_rank(candidates["volume"])
        + 0.25 * percentile_rank(candidates["oi"])
        + 0.35 * percentile_rank(candidates["spread_pct"], ascending=False)
    )
    candidates["delta_score"] = 1.0 - ((candidates["abs_delta"] - 0.50).abs() / 0.20).clip(0, 1)
    candidates["selection_score"] = 0.55 * candidates["liquidity_score"] + 0.45 * candidates["delta_score"]
    candidates = candidates.sort_values(["selection_score", "volume", "oi"], ascending=[False, False, False])
    contract = candidates.iloc[0]
    entry = float(contract["ask_price"])
    # Explicitly provisional display levels, not statistically validated risk parameters.
    # User's configured NIFTY option stop is a fixed 10 premium points,
    # not 10 percent of the option premium.
    stop = round(max(0.05, entry - 10.0), 2)
    lot_size_map = lot_size_map or {}
    instrument_key = str(contract.get("instrument_key") or "")
    lot_size = lot_size_map.get(instrument_key)
    if not lot_size:
        result["reason"] = "NO TRADE: verified lot size for the selected option contract is unavailable."
        return result
    risk = calculate_position_risk(
        capital=32000,
        risk_percent=2.0,
        entry_price=entry,
        stop_price=stop,
        lot_size=int(lot_size),
    )
    one_lot_risk = round(risk["risk_per_unit"] * int(lot_size), 2)
    # Show the selected contract and its indicative levels even when the risk
    # gate blocks execution; the status remains NO TRADE in that case.
    result.update({
        "side": side, "strike": float(contract["strike"]), "instrument_key": instrument_key, "premium": float(contract["ltp"]),
        "entry": entry, "stop": stop,
        "target1": round(entry * 1.12, 2), "target2": round(entry * 1.20, 2), "target3": round(entry * 1.28, 2),
        "risk_budget": risk["risk_budget"], "risk_per_unit": risk["risk_per_unit"],
        "lot_size": int(lot_size), "one_lot_risk": one_lot_risk, "max_lots": risk["max_lots"],
        "max_units_before_lot_rounding": risk["max_units_before_lot_rounding"],
        "bid": float(contract["bid_price"]), "ask": float(contract["ask_price"]),
        "delta": float(contract["delta"]), "spread_pct": float(contract["spread_pct"] * 100),
        "volume": int(contract["volume"]), "oi": int(contract["oi"]),
        "selection_method": "Highest rule-based score: |Delta| near 0.50 + tighter spread + stronger volume/OI; nearest strike is not the selection rule.",
    })
    result["checks"].append(
        f"Lot size={int(lot_size)}; estimated one-lot stop risk=₹{one_lot_risk:.2f}; "
        f"risk budget=₹{risk['risk_budget']:.2f}."
    )
    if risk["max_lots"] < 1:
        result["reason"] = (
            f"NO TRADE: {side} {float(contract['strike']):g} candidate identified, "
            f"but one lot risk ₹{one_lot_risk:.2f} exceeds ₹{risk['risk_budget']:.2f} budget. "
            "Candidate levels below are informational only; risk gate blocks entry."
        )
        return result
    result.update({
        "signal": f"RESEARCH BUY {side}", "reason": quant.get("reason", "Quantitative research candidate; not a trade recommendation."),
        "test_accuracy": quant.get("holdout_accuracy"), "test_mae": quant.get("holdout_mae"),
        "predicted_return": quant.get("predicted_return"), "regime": quant.get("regime", "UNCLASSIFIED"),
        "entry": entry, "stop": stop,
        "target1": round(entry * 1.12, 2), "target2": round(entry * 1.20, 2), "target3": round(entry * 1.28, 2),
        "risk_budget": risk["risk_budget"], "risk_per_unit": risk["risk_per_unit"],
        "lot_size": int(lot_size), "one_lot_risk": one_lot_risk, "max_lots": risk["max_lots"],
        "max_units_before_lot_rounding": risk["max_units_before_lot_rounding"],
        "confidence": 0,
        "bid": float(contract["bid_price"]), "ask": float(contract["ask_price"]),
        "delta": float(contract["delta"]), "spread_pct": float(contract["spread_pct"] * 100),
        "volume": int(contract["volume"]), "oi": int(contract["oi"]),
        "selection_method": "Highest rule-based score: |Delta| near 0.50 + tighter spread + stronger volume/OI; nearest strike is not the selection rule.",
    })
    result["checks"].append(f"Best-contract score: {float(contract['selection_score']):.3f}; |Delta|: {abs(float(contract['delta'])):.2f}; spread: {float(contract['spread']):.2f} ({float(contract['spread_pct'])*100:.1f}% of ask); volume: {int(contract['volume'])}; OI: {int(contract['oi'])}")
    return result


# ==================================================
# HELPERS
# ==================================================

def show_percent(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value * 100:.4f}%"


def show_number(value, decimals=2):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def get_exact_return(data, minutes):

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

    matches = data[
        data["timestamp"] == start_time
    ]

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


def build_session_diagnostics(data):

    expected_times = []

    for hour in range(9, 16):
        for minute in range(60):

            current = hour * 60 + minute

            if 9 * 60 + 15 <= current <= 15 * 60 + 29:
                expected_times.append(
                    f"{hour:02d}:{minute:02d}"
                )

    daily_rows = []
    missing_rows = []

    dates = sorted(
        data["timestamp"].dt.date.unique()
    )

    for trading_date in dates:

        day = data[
            data["timestamp"].dt.date == trading_date
        ].copy()

        observed = set(
            day["timestamp"].dt.strftime("%H:%M")
        )

        missing = [
            value
            for value in expected_times
            if value not in observed
        ]

        first_time = day["timestamp"].min()
        last_time = day["timestamp"].max()

        starts_at_open = (
            first_time.strftime("%H:%M") == "09:15"
        )

        reaches_close = (
            last_time.strftime("%H:%M") == "15:29"
        )

        if starts_at_open and reaches_close:
            boundary_status = "Full session boundaries present"
        else:
            boundary_status = "Partial session / boundary data unavailable"

        daily_rows.append({
            "Date": str(trading_date),
            "Observed Candles": len(observed),
            "Expected Candles": 375,
            "Missing Candles": len(missing),
            "First Candle": first_time.strftime("%H:%M"),
            "Last Candle": last_time.strftime("%H:%M"),
            "Boundary Status": boundary_status,
            "Coverage %": round(
                len(observed) / 375 * 100, 2
            )
        })

        for missing_time in missing:

            missing_rows.append({
                "Date": str(trading_date),
                "Missing Timestamp": (
                    f"{trading_date} {missing_time}:00"
                )
            })

    return (
        pd.DataFrame(daily_rows),
        pd.DataFrame(missing_rows)
    )


# ==================================================
# SIDEBAR: HISTORICAL DATA IMPORT
# ==================================================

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

        if start > end:

            st.error("From date cannot be after To date.")

        else:

            try:

                with st.spinner(
                    "Downloading historical candles..."
                ):

                    n = download_history(start, end, 1)

                st.success(
                    f"Saved/updated {n} candles"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"{type(e).__name__}: {e}"
                )


# ==================================================
# INSTRUMENT CONFIGURATION
# ==================================================

st.subheader("Instrument Configuration")

st.code(
    NIFTY_INSTRUMENT_KEY or "Not configured"
)


# ==================================================
# UPSTOX LIVE MARKET DATA · OPTION CHAIN SNAPSHOT
# ==================================================

st.divider()
st.header("Upstox · Live Market Data & Option Chain")
st.caption(
    "Persistent Upstox V3 WebSocket for NIFTY spot and candles; option-chain "
    "snapshots refresh separately every 15 seconds. Manual execution only; no orders are placed."
)

upstox_token = get_access_token(st.secrets)
option_chain_available = False
live_option_frame = pd.DataFrame()

# Persistent Upstox Market Data Feed V3 WebSocket for NIFTY spot and I1 candles.
# Option-chain REST snapshots remain separately throttled below; no order APIs are used.
now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
holiday_cache_key = "orion920_nse_holidays"
holiday_fetch_key = "orion920_nse_holidays_fetched_at"
holiday_fetched_at = st.session_state.get(holiday_fetch_key)
holiday_refresh_due = (
    holiday_fetched_at is None
    or (now_ist - holiday_fetched_at).total_seconds() >= 12 * 60 * 60
)
if upstox_token and holiday_refresh_due:
    try:
        st.session_state[holiday_cache_key] = get_market_holidays(upstox_token)
        st.session_state[holiday_fetch_key] = now_ist
        st.session_state.pop("orion920_nse_calendar_error", None)
    except Exception as exc:
        st.session_state["orion920_nse_calendar_error"] = (
            f"{type(exc).__name__}: {exc}"
        )
nse_holidays = st.session_state.get(holiday_cache_key)
calendar_ready = isinstance(nse_holidays, list)
market_open = bool(
    calendar_ready and is_nse_market_open(now_ist, nse_holidays)
)
if not calendar_ready and upstox_token:
    st.warning(
        "NSE holiday calendar unavailable. Live signal generation is held at NO TRADE "
        "until the exchange calendar can be verified."
    )
calendar_error = st.session_state.get("orion920_nse_calendar_error")
if calendar_error:
    st.caption(f"NSE calendar refresh: {calendar_error}")

market_stream = None
stream_state = {"status": "NOT CONFIGURED", "connected": False, "error": None}
if upstox_token and NIFTY_INSTRUMENT_KEY:
    market_stream = start_nifty_market_stream(upstox_token, NIFTY_INSTRUMENT_KEY)
    market_stream.ensure_running(retry_seconds=10)
    stream_state = market_stream.snapshot()

spot_fetched_at = None
spot_quote = None
spot_age_seconds = None
if stream_state.get("last_tick_at"):
    try:
        spot_fetched_at = pd.Timestamp(stream_state["last_tick_at"])
        spot_age_seconds = (now_ist - spot_fetched_at).total_seconds()
        if stream_state.get("ltp") is not None:
            spot_quote = {
                "last_price": stream_state.get("ltp"),
                "cp": stream_state.get("previous_close"),
            }
    except Exception:
        spot_age_seconds = None

ws_healthy = bool(
    stream_state.get("connected")
    and spot_age_seconds is not None
    and 0 <= spot_age_seconds <= 10
)
with market_panel:
    st.subheader("NIFTY 50 · Live Spot")
    if isinstance(spot_quote, dict):
        spot_price = pd.to_numeric(spot_quote.get("last_price"), errors="coerce")
        previous_close = pd.to_numeric(spot_quote.get("cp"), errors="coerce")
        spot_change = (
            spot_price - previous_close
            if pd.notna(spot_price) and pd.notna(previous_close)
            else float("nan")
        )
        if pd.notna(spot_price):
            change_text = f"{spot_change:+.2f} pts" if pd.notna(spot_change) else "Change unavailable"
            m1, m2, m3 = st.columns(3)
            m1.metric("NIFTY 50 LTP", f"₹{float(spot_price):,.2f}", change_text)
            m2.metric("Day Change", f"{float(spot_change):+.2f}" if pd.notna(spot_change) else "N/A")
            feed_label = (
                "LIVE WEBSOCKET" if ws_healthy
                else "MARKET CLOSED · LAST SESSION DATA" if not market_open
                else "STALE / DISCONNECTED"
            )
            m3.metric("Feed Status", feed_label)
            st.caption(
                f"Last WebSocket tick: {spot_fetched_at.strftime('%H:%M:%S')} IST · "
                f"{spot_age_seconds:.1f}s ago · {stream_state.get('ticks_received', 0)} ticks received."
            )
        else:
            st.warning("NIFTY LTP is not numeric. Check the Upstox instrument key.")
    elif not upstox_token:
        st.warning("NIFTY live feed unavailable: UPSTOX_ACCESS_TOKEN is not configured in Streamlit Secrets.")
    else:
        st.warning("Waiting for the first Upstox V3 WebSocket tick. Signal remains NO TRADE.")
    if stream_state.get("error"):
        st.error(f"WebSocket status: {stream_state['error']}")
    if market_open and not ws_healthy:
        last_message_age = None
        if stream_state.get("last_message_at"):
            try:
                last_message_time = pd.Timestamp(stream_state["last_message_at"])
                last_message_age = (now_ist - last_message_time).total_seconds()
            except Exception:
                last_message_age = None
        with st.expander("Live feed diagnostics · why NO TRADE?", expanded=True):
            st.write(f"Connection: {stream_state.get('status')} · connected={stream_state.get('connected')}")
            st.write(f"NIFTY tick age: {spot_age_seconds:.1f}s" if spot_age_seconds is not None else "NIFTY tick age: no tick received")
            st.write(f"Last WebSocket message age: {last_message_age:.1f}s" if last_message_age is not None else "Last WebSocket message: none")
            st.write(f"Ticks received: {stream_state.get('ticks_received', 0)}")
            st.write(f"Instrument key: {NIFTY_INSTRUMENT_KEY}")
            if stream_state.get("error"):
                st.write(f"Last error: {stream_state['error']}")
            st.caption("The app retries a disconnected WebSocket every 10 seconds. Signals remain blocked until a fresh NIFTY tick arrives.")
    if not market_open:
        st.info("NSE market is closed. Live ticks may be quiet; signal generation remains disabled outside market hours.")

    # NIFTY 50 live 1-minute candlestick chart using the existing Upstox V3 I1 feed.
    st.markdown("### NIFTY 50 · LIVE CHART")
    chart_frame = load_candles(limit=180, instrument_key=NIFTY_INSTRUMENT_KEY, interval="1minute")
    if not chart_frame.empty:
        chart_frame["timestamp"] = pd.to_datetime(chart_frame["timestamp"], errors="coerce")
        for price_col in ("open", "high", "low", "close", "volume"):
            chart_frame[price_col] = pd.to_numeric(chart_frame[price_col], errors="coerce")
        chart_frame = chart_frame.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp").tail(150)
        if not chart_frame.empty:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.78, 0.22])
            fig.add_trace(go.Candlestick(x=chart_frame["timestamp"], open=chart_frame["open"], high=chart_frame["high"], low=chart_frame["low"], close=chart_frame["close"], name="NIFTY 50", increasing_line_color="#20c997", decreasing_line_color="#ff5c75", increasing_fillcolor="#20c997", decreasing_fillcolor="#ff5c75"), row=1, col=1)
            fig.add_trace(go.Bar(x=chart_frame["timestamp"], y=chart_frame["volume"].fillna(0), name="Volume", marker_color=["#20c997" if c >= o else "#ff5c75" for o, c in zip(chart_frame["open"], chart_frame["close"])], opacity=0.72), row=2, col=1)
            fig.update_layout(template="plotly_dark", height=590, margin=dict(l=12, r=12, t=24, b=12), paper_bgcolor="#081525", plot_bgcolor="#0b1a2b", font=dict(color="#dcecff", family="Arial"), showlegend=False, xaxis_rangeslider_visible=False, hovermode="x unified", dragmode="pan", uirevision="orion920-nifty-live")
            fig.update_xaxes(showgrid=True, gridcolor="rgba(130,160,190,.12)", zeroline=False, row=1, col=1)
            fig.update_xaxes(showgrid=True, gridcolor="rgba(130,160,190,.10)", zeroline=False, row=2, col=1)
            fig.update_yaxes(title_text="NIFTY", showgrid=True, gridcolor="rgba(130,160,190,.12)", side="right", row=1, col=1)
            fig.update_yaxes(title_text="Volume", showgrid=True, gridcolor="rgba(130,160,190,.10)", side="right", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
            latest_chart_time = chart_frame["timestamp"].iloc[-1]
            st.caption(f"Upstox V3 WebSocket · 1-minute candles · Last candle: {latest_chart_time.strftime('%d %b %Y, %H:%M:%S')} IST · Auto-refresh: 3 seconds · {len(chart_frame)} candles displayed.")
        else:
            st.info("Waiting for valid NIFTY 50 OHLC candles from the live feed.")
    else:
        st.info("NIFTY 50 live chart is waiting for WebSocket OHLC candles. It will populate automatically when fresh I1 data arrives.")

st.divider()

# Cache the expiry list so a full dashboard rerun does not repeatedly call
# the option-contract endpoint.
expiry_dates = st.session_state.get("orion920_expiry_dates")
expiry_fetched_at = st.session_state.get("orion920_expiry_fetched_at")
expiry_due = (
    expiry_dates is None or expiry_fetched_at is None
    or (now_ist - expiry_fetched_at).total_seconds() >= 600
)
if upstox_token and NIFTY_INSTRUMENT_KEY and expiry_due:
    try:
        expiry_dates = get_expiry_dates(upstox_token, NIFTY_INSTRUMENT_KEY)
        st.session_state["orion920_expiry_dates"] = expiry_dates
        st.session_state["orion920_expiry_fetched_at"] = now_ist
        st.session_state.pop("orion920_expiry_error", None)
    except Exception as exc:
        st.session_state["orion920_expiry_error"] = f"{type(exc).__name__}: {exc}"
        expiry_dates = st.session_state.get("orion920_expiry_dates") or []
else:
    expiry_dates = expiry_dates or []

if not upstox_token:
    st.warning("Add UPSTOX_ACCESS_TOKEN in Streamlit Secrets. Never paste the token into chat or GitHub.")
elif not NIFTY_INSTRUMENT_KEY:
    st.error("NIFTY_INSTRUMENT_KEY is not configured in Streamlit Secrets.")
elif expiry_dates:
    selected_expiry = st.selectbox(
        "Option expiry",
        expiry_dates,
        index=expiry_dates.index(st.session_state["upstox_option_expiry"])
        if st.session_state.get("upstox_option_expiry") in expiry_dates else 0,
        key="upstox_option_expiry",
    )
    chain_key = "orion920_live_option_chain"
    chain_time_key = "orion920_live_option_fetched_at"
    chain_expiry_key = "orion920_live_option_expiry"
    chain_last_attempt = st.session_state.get("orion920_chain_last_attempt")
    chain_due = (
        chain_last_attempt is None
        or (now_ist - chain_last_attempt).total_seconds() >= 15
        or st.session_state.get(chain_expiry_key) != selected_expiry
    )
    if market_open and chain_due:
        try:
            chain_rows = get_option_chain(upstox_token, NIFTY_INSTRUMENT_KEY, selected_expiry)
            chain_frame = option_chain_to_frame(chain_rows)
            if chain_frame.empty:
                raise UpstoxAPIError("Upstox returned an empty option chain.")
            st.session_state[chain_key] = chain_frame
            st.session_state[chain_expiry_key] = selected_expiry
            if (
                not st.session_state.get("orion920_option_lot_sizes")
                or st.session_state.get("orion920_option_lot_expiry") != selected_expiry
            ):
                st.session_state["orion920_option_lot_sizes"] = get_option_lot_size_map(
                    upstox_token, NIFTY_INSTRUMENT_KEY, selected_expiry
                )
                st.session_state["orion920_option_lot_expiry"] = selected_expiry
            st.session_state[chain_time_key] = now_ist
            st.session_state["orion920_chain_last_attempt"] = now_ist
            st.session_state.pop("orion920_chain_error", None)
        except Exception as exc:
            st.session_state["orion920_chain_error"] = f"{type(exc).__name__}: {exc}"
            st.session_state["orion920_chain_last_attempt"] = now_ist
    cached_chain = st.session_state.get(chain_key)
    cached_expiry = st.session_state.get(chain_expiry_key)
    fetched_at = st.session_state.get(chain_time_key)
    if isinstance(cached_chain, pd.DataFrame) and not cached_chain.empty and cached_expiry == selected_expiry:
        live_option_frame = cached_chain.copy()
        if market_stream is not None and "instrument_key" in live_option_frame.columns:
            market_stream.subscribe_instruments(
                live_option_frame["instrument_key"].dropna().astype(str).tolist()
            )
            option_quotes = market_stream.snapshot().get("option_quotes") or {}
            if option_quotes:
                ws_frame = pd.DataFrame.from_dict(option_quotes, orient="index")
                ws_frame.index.name = "instrument_key"
                ws_frame = ws_frame.reset_index()
                live_option_frame = live_option_frame.merge(
                    ws_frame, on="instrument_key", how="left", suffixes=("", "_ws")
                )
                for field in (
                    "ltp", "bid_price", "bid_qty", "ask_price", "ask_qty",
                    "oi", "volume", "iv", "delta", "gamma", "theta", "vega",
                ):
                    ws_field = f"{field}_ws"
                    if ws_field in live_option_frame.columns:
                        live_option_frame[field] = live_option_frame[ws_field].combine_first(
                            live_option_frame[field]
                        )
                if "received_at" in live_option_frame.columns:
                    received = pd.to_datetime(
                        live_option_frame["received_at"], errors="coerce"
                    )
                    live_option_frame["quote_age_seconds"] = (
                        pd.Timestamp.now(tz="Asia/Kolkata") - received
                    ).dt.total_seconds()
                else:
                    live_option_frame["quote_age_seconds"] = pd.NA
            else:
                live_option_frame["quote_age_seconds"] = pd.NA
        else:
            live_option_frame["quote_age_seconds"] = pd.NA
        age_seconds = (now_ist - fetched_at).total_seconds() if fetched_at is not None else None
        option_chain_available = age_seconds is not None and 0 <= age_seconds <= 20
        if option_chain_available:
            st.success(f"Option chain · {selected_expiry} · WebSocket contract quotes + 15-second REST snapshot.")
        else:
            st.warning("Option-chain snapshot is stale. Signal status must remain NO TRADE.")
        st.dataframe(live_option_frame, width="stretch", hide_index=True)
        st.caption(f"Last option-chain structure refresh: {fetched_at.strftime('%H:%M:%S')} IST · contract LTP/Greeks/bid-ask update from WebSocket where fresh.")
    else:
        if not market_open:
            st.info("NSE market is closed. Automatic option-chain snapshots resume during the next market session; no manual refresh is needed.")
        else:
            st.info("Waiting for the first automatic option-chain snapshot. Signal remains NO TRADE until a fresh snapshot arrives.")
    chain_error = st.session_state.get("orion920_chain_error")
    if chain_error:
        st.error(f"Option-chain polling failed: {chain_error}")
elif st.session_state.get("orion920_expiry_error"):
    st.error(f"Unable to load option expiries: {st.session_state['orion920_expiry_error']}")
else:
    st.warning("Upstox returned no available NIFTY option expiries.")


# ==================================================
# LOAD DATA
# ==================================================

# Collect current-session 1-minute candles from Upstox REST at a conservative
# 15-second cadence. This is candle polling, not a WebSocket market feed.
collector_key = "orion920_last_candle_collection"
collector_error = None
if upstox_token and NIFTY_INSTRUMENT_KEY:
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    last_collection = st.session_state.get(collector_key)
    due = (
        market_open
        and not ws_healthy
        and (
            last_collection is None
            or (now_ist - last_collection).total_seconds() >= 15
        )
    )
    if due:
        try:
            intraday_frame = get_intraday_candles(
                upstox_token, NIFTY_INSTRUMENT_KEY, interval=1
            )
            saved_rows = save_candles(
                intraday_frame,
                NIFTY_INSTRUMENT_KEY,
                "1minute",
                "upstox_v3_intraday_rest",
            )
            st.session_state[collector_key] = now_ist
            st.session_state["orion920_last_collected_rows"] = saved_rows
            st.session_state.pop("orion920_candle_collection_error", None)
        except Exception as exc:
            collector_error = f"{type(exc).__name__}: {exc}"
            st.session_state["orion920_candle_collection_error"] = collector_error

collector_error = collector_error or st.session_state.get("orion920_candle_collection_error")
if collector_error:
    st.warning(f"Live candle collection unavailable: {collector_error}. Signal freshness checks remain active.")
elif upstox_token and NIFTY_INSTRUMENT_KEY:
    if not market_open:
        st.caption("Intraday candle collector is paused outside NSE market hours. It resumes automatically in the next session.")
    elif ws_healthy:
        st.caption("Intraday candle collector: WebSocket I1 candles are being stored automatically.")
    else:
        st.caption(
            f"Intraday candle collector: REST fallback · last cycle saved "
            f"{st.session_state.get('orion920_last_collected_rows', 0)} rows. "
            "WebSocket is preferred; REST candle polling is fallback only."
        )

df = load_candles(
    10000,
    instrument_key=NIFTY_INSTRUMENT_KEY or None,
    interval="1minute",
)

if df.empty:

    st.info(
        "Database is empty. Configure Upstox credentials "
        "and import historical data."
    )

    st.stop()


# ==================================================
# DATA PREPARATION AND VALIDATION
# ==================================================

try:

    df = df.copy()

    raw_rows = len(df)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].dt.tz is None:

        df["timestamp"] = df["timestamp"].dt.tz_localize(
            "Asia/Kolkata"
        )

    else:

        df["timestamp"] = df["timestamp"].dt.tz_convert(
            "Asia/Kolkata"
        )

    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    invalid_timestamp_count = int(
        df["timestamp"].isna().sum()
    )

    df = df.dropna(
        subset=["timestamp"]
    ).copy()

    duplicate_count = int(
        df.duplicated(
            subset=["timestamp"]
        ).sum()
    )

    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    ).copy()

    required = [
        "open",
        "high",
        "low",
        "close"
    ]

    missing_price_values = int(
        df[required].isna().any(axis=1).sum()
    )

    finite_mask = np.isfinite(
        df[required].to_numpy(dtype=float)
    ).all(axis=1)

    positive_mask = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
    )

    structure_mask = (
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
    )

    valid_ohlc_mask = (
        finite_mask
        & positive_mask.to_numpy()
        & structure_mask.to_numpy()
    )

    invalid_ohlc_count = int(
        (~valid_ohlc_mask).sum()
    )

    quality_issues = validate_candles(df)

    df = df.loc[
        valid_ohlc_mask
    ].copy()

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if df.empty:

        st.error(
            "No valid OHLC candles available."
        )

        st.stop()

    st.divider()
    st.header("Data Quality")

    if quality_issues:

        for issue in quality_issues:
            st.warning(str(issue))

    else:

        st.success(
            "Basic OHLC data-quality checks passed."
        )

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Raw Database Rows",
        f"{raw_rows:,}"
    )

    q2.metric(
        "Duplicate Timestamps Removed",
        f"{duplicate_count:,}"
    )

    q3.metric(
        "Invalid OHLC Rows Excluded",
        f"{invalid_ohlc_count:,}"
    )

    st.metric(
        "Invalid Timestamp Rows Excluded",
        f"{invalid_timestamp_count:,}"
    )

    st.metric(
        "Rows With Missing OHLC Values",
        f"{missing_price_values:,}"
    )


    # ==================================================
    # MARKET SESSION CLASSIFICATION
    # ==================================================

    st.divider()
    st.header("Market Session Validation")

    minute_of_day = (
        df["timestamp"].dt.hour * 60
        + df["timestamp"].dt.minute
    )

    weekday_mask = (
        df["timestamp"].dt.weekday < 5
    )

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

    valid_df = df.loc[
        session_mask
    ].copy()

    excluded_df = df.loc[
        ~session_mask
    ].copy()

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

    other_count = (
        len(df)
        - len(valid_df)
        - weekend_count
        - premarket_count
        - postmarket_count
    )

    a, b = st.columns(2)
    c, d = st.columns(2)

    a.metric(
        "Valid Market Candles",
        f"{len(valid_df):,}"
    )

    b.metric(
        "Weekend Candles",
        f"{weekend_count:,}"
    )

    c.metric(
        "Pre-market Candles",
        f"{premarket_count:,}"
    )

    d.metric(
        "Post-market Candles",
        f"{postmarket_count:,}"
    )

    st.metric(
        "Other Invalid Timestamps",
        f"{other_count:,}"
    )

    if not excluded_df.empty:

        with st.expander("View excluded candles"):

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

    # ==================================================
    # TOP-OF-DASHBOARD EXPERIMENTAL SIGNAL PANEL
    # ==================================================
    cached_chain_for_signal = st.session_state.get("orion920_live_option_chain")
    cached_fetched_for_signal = st.session_state.get("orion920_live_option_fetched_at")
    chain_age_for_signal = None
    if cached_fetched_for_signal is not None:
        chain_age_for_signal = (pd.Timestamp.now(tz="Asia/Kolkata") - cached_fetched_for_signal).total_seconds()
    init_trade_state()
    active_trade_at_start = get_active_trade()
    top_signal = build_top_signal(
        valid_df, live_option_frame, chain_age_for_signal,
        st.session_state.get("orion920_option_lot_sizes", {}),
    )
    momentum_watch = (
        detect_momentum_alert(valid_df)
        if market_open and ws_healthy else
        {"active": False, "side": None,
         "reason": "Momentum watch waits for a healthy live feed during market hours."}
    )
    if market_open and not ws_healthy:
        top_signal["signal"] = "NO TRADE"
        top_signal["side"] = None
        top_signal["reason"] = "NO TRADE: Upstox WebSocket is disconnected or the last NIFTY tick is older than 10 seconds."
        top_signal["checks"].append(
            f"WebSocket health: {stream_state.get('status')} · last tick age={spot_age_seconds}"
        )

    # One active virtual/paper trade at a time. Existing trade is evaluated
    # before any new candidate can be opened; stale/disconnected quotes never unlock it.
    trade_just_closed = False
    active_trade = active_trade_at_start
    if active_trade is not None:
        trade_quote = None
        if isinstance(live_option_frame, pd.DataFrame) and not live_option_frame.empty:
            if "instrument_key" in live_option_frame.columns:
                matched = live_option_frame[
                    live_option_frame["instrument_key"].astype(str)
                    == str(active_trade["instrument_key"])
                ]
            else:
                matched = pd.DataFrame()
            if not matched.empty:
                trade_quote = matched.iloc[-1]
        bid = None
        quote_age = None
        if trade_quote is not None:
            try:
                bid = float(trade_quote.get("bid_price"))
                quote_age = float(trade_quote.get("quote_age_seconds"))
            except (TypeError, ValueError):
                bid, quote_age = None, None
        exit_reason = evaluate_exit(active_trade, bid, quote_age)
        if exit_reason:
            close_trade(int(active_trade["id"]), bid, exit_reason)
            trade_just_closed = True
            active_trade = None
            top_signal.update({
                "signal": "NO TRADE", "side": None,
                "strike": None, "instrument_key": None, "premium": None,
                "entry": None, "stop": None, "target1": None, "target2": None,
                "target3": None,
                "reason": f"Previous virtual trade closed: {exit_reason.replace('_', ' ')} at bid ₹{bid:.2f}. A new setup can be evaluated on the next dashboard refresh.",
            })
        else:
            top_signal.update({
                "signal": "ACTIVE TRADE", "side": active_trade["side"],
                "strike": float(active_trade["strike"]),
                "instrument_key": active_trade["instrument_key"],
                "entry": float(active_trade["entry_price"]),
                "stop": float(active_trade["stop_price"]),
                "target1": float(active_trade["target1"]),
                "target2": float(active_trade["target2"]),
                "target3": float(active_trade["target3"]),
                "reason": "ACTIVE TRADE LOCK: no new signal is allowed until Target 1 or Stop-Loss is verified by a fresh option bid quote. Missing/stale data keeps the trade locked.",
            })
            if bid is not None:
                top_signal["premium"] = bid
            top_signal["checks"].append(
                f"Active trade #{active_trade['id']} · quote age={quote_age if quote_age is not None else 'unavailable'}s"
            )
    elif not trade_just_closed and top_signal.get("signal", "").startswith("RESEARCH BUY"):
        opened = open_trade(top_signal)
        if opened is not None:
            active_trade = opened
            top_signal.update({
                "signal": "ACTIVE TRADE", "side": opened["side"],
                "strike": float(opened["strike"]),
                "instrument_key": opened["instrument_key"],
                "entry": float(opened["entry_price"]),
                "stop": float(opened["stop_price"]),
                "target1": float(opened["target1"]),
                "target2": float(opened["target2"]),
                "target3": float(opened["target3"]),
                "reason": (
                    "VIRTUAL/PAPER TRADE LOCKED at the model's suggested ask price. "
                    "No broker order was placed. The lock remains until Target 1 or Stop-Loss "
                    "is verified from a fresh option bid quote."
                ),
            })
    with signal_panel:
        st.divider()
        st.header("ORION-920 · TRADE DECISION")
        st.caption("EARLY ALERT → ENTRY CONFIRMED → NO TRADE · Research only · Manual execution · No orders are placed")

        # 1) Direction / status
        if top_signal["signal"] == "ACTIVE TRADE":
            st.info("ACTIVE TRADE LOCK · " + ("CALL (CE)" if top_signal.get("side") == "CE" else "PUT (PE)") + " · New signals paused until exit")
            st.write(top_signal["reason"])
        elif top_signal["signal"] != "NO TRADE":
            st.success("ENTRY SETUP · " + top_signal["signal"] + " — research candidate only")
            st.write(top_signal["reason"])
        elif momentum_watch.get("active") and not trade_just_closed:
            st.warning(f"EARLY ALERT · {momentum_watch['side']} watch")
            st.write(momentum_watch["reason"])
            st.error("ENTRY STATUS · NO TRADE — confirmation or risk gates are not yet passed.")
            st.write(top_signal["reason"])
        else:
            st.error("NO TRADE")
            st.write(top_signal["reason"])
            st.caption(f"Early-move monitor: {momentum_watch.get('reason', 'Inactive')}")

        st.container(border=True)
        st.subheader("1 · SIGNAL — CALL OR PUT")
        sig_color = "🟢" if top_signal.get("side") == "CE" else "🔴" if top_signal.get("side") == "PE" else "⚪"
        st.markdown(f"### {sig_color} {('CALL (CE)' if top_signal.get('side') == 'CE' else 'PUT (PE)' if top_signal.get('side') == 'PE' else 'WAIT / NO TRADE')}")
        st.caption("The manual selector below only filters strike candidates; it cannot override the model direction or risk gates.")

        st.subheader("2 · BEST STRIKE PRICE")
        manual_side = st.radio(
            "Show contract shortlist",
            ["CALL (CE)", "PUT (PE)"],
            index=0 if top_signal.get("side") != "PE" else 1,
            horizontal=True,
            key="orion920_manual_option_side",
        )
        manual_contract, manual_reason = select_best_option_contract(
            live_option_frame, manual_side, chain_age_for_signal
        )
        if manual_contract is not None:
            st.success(f"{manual_side} · Best-scoring strike candidate: {float(manual_contract['strike']):g}")
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Strike", f"{float(manual_contract['strike']):g}")
            sc2.metric("Option LTP", f"₹{float(manual_contract['ltp']):.2f}")
            sc3.metric("Bid / Ask", f"₹{float(manual_contract['bid_price']):.2f} / ₹{float(manual_contract['ask_price']):.2f}")
            sc4.metric("|Delta|", f"{abs(float(manual_contract['delta'])):.2f}")
            st.caption(f"{manual_reason} · Spread {float(manual_contract['spread_pct'])*100:.2f}% · Volume {int(manual_contract['volume']):,} · OI {int(manual_contract['oi']):,}.")
        else:
            st.warning(manual_reason)

        st.subheader("3 · ENTRY PRICE")
        e1, e2, e3 = st.columns(3)
        e1.metric("Model-selected strike", f"{top_signal['strike']:g}" if top_signal.get("strike") is not None else "—")
        e2.metric("Entry (Ask)", f"₹{top_signal['entry']:.2f}" if top_signal.get("entry") is not None else "—")
        e3.metric("Option LTP", f"₹{top_signal['premium']:.2f}" if top_signal.get("premium") is not None else "—")

        st.subheader("4 · TARGETS")
        t1, t2, t3 = st.columns(3)
        t1.metric("TARGET 1 · +12%", f"₹{top_signal['target1']:.2f}" if top_signal.get("target1") is not None else "—")
        t2.metric("TARGET 2 · +20%", f"₹{top_signal['target2']:.2f}" if top_signal.get("target2") is not None else "—")
        t3.metric("TARGET 3 · +28%", f"₹{top_signal['target3']:.2f}" if top_signal.get("target3") is not None else "—")

        st.subheader("5 · STOP-LOSS")
        st.error(f"STOP-LOSS · ₹{top_signal['stop']:.2f}" if top_signal.get("stop") is not None else "STOP-LOSS · Not available")

        if top_signal.get("strike") is not None and top_signal.get("signal") == "NO TRADE":
            st.warning("Candidate levels only — NO TRADE gate is active. Do not treat these as approved entries.")
        if top_signal.get("risk_budget") is not None:
            r1, r2, r3 = st.columns(3)
            r1.metric("Risk budget (2% of ₹32,000)", f"₹{top_signal['risk_budget']:.0f}")
            r2.metric("Risk per option unit at SL", f"₹{top_signal['risk_per_unit']:.2f}")
            r3.metric("Max lots within risk", str(top_signal["max_lots"]))
            st.caption(f"Verified lot size: {top_signal['lot_size']} · Estimated one-lot risk: ₹{top_signal['one_lot_risk']:.2f}")
        with st.expander("Signal checks / transparency"):
            for check in top_signal["checks"]:
                st.write("• " + check)
            st.caption("Targets +12%/+20%/+28% and the ₹10 premium-point stop are provisional research assumptions, not validated exits. Historical holdout accuracy is not a live probability.")
        st.warning("Experimental research output only. No live trade recommendation or order placement. Backtest and paper-trade before any real use.")

    # Ten independent strategy research panel. These are watch signals only.
    with st.expander("10 Strategy Lab · Independent NIFTY Signals", expanded=True):
        st.caption("Each rule is evaluated independently on completed 1-minute candles. WATCH is not an entry instruction; no orders are placed.")
        strategy_result = evaluate_all_strategies(valid_df)
        if strategy_result["status"] != "READY":
            st.warning("Strategy Lab: " + strategy_result["signals"][0]["reason"])
        else:
            st.metric("Independent strategy watches", f'{strategy_result["watch_count"]}/10')
            strategy_table = pd.DataFrame([{
                "Strategy": item["strategy"],
                "Status": item["status"],
                "Direction": item["side"] or "—",
                "Reason": item["reason"],
            } for item in strategy_result["signals"]])
            st.dataframe(strategy_table, use_container_width=True, hide_index=True)
            st.caption("VWAP Pullback is disabled when NIFTY index volume is unavailable. The MTF rule currently uses 3/5 completed 1-minute bars as a proxy, not true resampled timeframes. Validate every rule with separate backtests before considering any live use.")

    # Historical momentum event study: spot-only detection/capture metrics.
    with st.expander("Momentum Alert · Historical Big-Move Backtest", expanded=False):
        st.caption("Uses completed historical NIFTY 1-minute candles. Alert rules use past data only; future bars label outcomes only.")
        h1, h2 = st.columns(2)
        horizon = h1.selectbox("Outcome window (minutes)", [5, 10, 15], index=1, key="momentum_bt_horizon")
        move_threshold = h2.selectbox("Big move threshold (NIFTY points)", [20, 30, 40, 50], index=1, key="momentum_bt_points")
        study = run_momentum_event_study(valid_df, horizon_minutes=int(horizon), big_move_points=float(move_threshold))
        st.info(study["message"])
        if study["status"] == "COMPLETE":
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Historical alerts", study["alerts"])
            m2.metric("Big-move events", study["big_moves"])
            m3.metric("Big moves captured", f'{study["captured_moves"]}/{study["big_moves"]}')
            m4.metric("Big moves missed", study["missed_moves"])
            m5, m6 = st.columns(2)
            m5.metric("Move capture rate", f'{study["move_capture_pct"]:.1f}%' if study["move_capture_pct"] is not None else "N/A")
            m6.metric("Alert precision", f'{study["alert_precision_pct"]:.1f}%' if study["alert_precision_pct"] is not None else "N/A")
            st.caption("Capture rate = share of non-overlapping large spot moves with a same-direction alert in the preceding window. Precision = share of alerts followed by a same-direction large excursion. Neither is a live win rate.")
            if not study["events"].empty:
                st.write("Examples of missed large moves")
                st.dataframe(study["events"], use_container_width=True, hide_index=True)
            else:
                st.success("No missed large moves in this selected historical sample and threshold.")
        else:
            st.warning(study["message"])



    # ==================================================
    # HISTORICAL DATA SUMMARY
    # ==================================================

    st.divider()
    st.subheader("Historical Data Summary")

    h1, h2, h3 = st.columns(3)

    h1.metric(
        "Research Rows",
        f"{len(valid_df):,}"
    )

    h2.metric(
        "First Valid Candle",
        str(valid_df["timestamp"].iloc[0])
    )

    h3.metric(
        "Latest Valid Candle",
        str(valid_df["timestamp"].iloc[-1])
    )


    # ==================================================
    # PHASE 2.2: MISSING CANDLE VALIDATION
    # ==================================================

    st.divider()

    st.header(
        "Phase 2.2 · Missing Candle Validation"
    )

    daily_diagnostics, missing_timestamps = (
        build_session_diagnostics(valid_df)
    )

    if daily_diagnostics.empty:

        st.warning(
            "No daily session data available."
        )

    else:

        total_missing = int(
            daily_diagnostics["Missing Candles"].sum()
        )

        full_boundary_days = int(
            (
                daily_diagnostics["Boundary Status"]
                == "Full session boundaries present"
            ).sum()
        )

        d1, d2, d3 = st.columns(3)

        d1.metric(
            "Dates With Data",
            len(daily_diagnostics)
        )

        d2.metric(
            "Missing Expected Candles",
            f"{total_missing:,}"
        )

        d3.metric(
            "Full-Boundary Sessions",
            full_boundary_days
        )

        st.caption(
            "Expected session timestamps: 09:15 to 15:29 inclusive "
            "(375 one-minute candles). Missing timestamps are counted "
            "for dates that contain at least one stored candle."
        )

        st.subheader("Daily Session Coverage")

        st.dataframe(
            daily_diagnostics,
            use_container_width=True,
            hide_index=True
        )

        if total_missing > 0:

            st.warning(
                f"{total_missing} expected candle timestamps "
                "are absent from the loaded data."
            )

            with st.expander("View exact missing timestamps"):

                st.dataframe(
                    missing_timestamps.head(1000),
                    use_container_width=True,
                    hide_index=True
                )

                if len(missing_timestamps) > 1000:

                    st.caption(
                        "Showing first 1,000 missing timestamps only."
                    )

        else:

            st.success(
                "No missing expected timestamps were found "
                "on dates containing data."
            )

        partial_days = daily_diagnostics[
            daily_diagnostics["Boundary Status"]
            != "Full session boundaries present"
        ]

        if not partial_days.empty:

            st.warning(
                f"{len(partial_days)} dates do not contain both "
                "the 09:15 opening and 15:29 closing boundary candles. "
                "These dates may be partial or truncated."
            )

    time_diffs = (
        valid_df.groupby(
            valid_df["timestamp"].dt.date
        )["timestamp"]
        .diff()
        .dropna()
    )

    gap_count = int(
        (
            time_diffs > pd.Timedelta(minutes=1)
        ).sum()
    )

    g1, g2 = st.columns(2)

    g1.metric(
        "Gaps Greater Than 1 Minute",
        gap_count
    )

    g2.metric(
        "Largest Observed Gap",
        str(time_diffs.max())
        if not time_diffs.empty
        else "N/A"
    )

    st.caption(
        "Dates with no stored candles are not automatically "
        "classified as missing because exchange holidays and "
        "non-trading dates are not verified against an exchange calendar."
    )


    # ==================================================
    # PHASE 2.3: BACKTEST DATASET INTEGRITY
    # ==================================================

    st.divider()

    st.header(
        "Phase 2.3 · Backtest Dataset Integrity"
    )

    st.caption(
        "Complete sessions are separated from partial sessions. "
        "Only complete sessions are selected for future backtesting."
    )

    integrity_result = prepare_backtest_dataset(
        valid_df
    )

    counts = integrity_result["counts"]

    backtest_data = integrity_result["backtest_data"]
    partial_data = integrity_result["partial_data"]
    session_summary = integrity_result["session_summary"]

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Complete Sessions",
        counts["complete_sessions"]
    )

    p2.metric(
        "Partial Sessions",
        counts["partial_sessions"]
    )

    p3.metric(
        "Backtest Eligible Candles",
        f'{counts["complete_rows"]:,}'
    )

    p4, p5 = st.columns(2)

    p4.metric(
        "Partial Session Candles",
        f'{counts["partial_rows"]:,}'
    )

    p5.metric(
        "Total Checked Candles",
        f'{counts["total_rows"]:,}'
    )

    if not session_summary.empty:

        st.subheader(
            "Complete / Partial Session Report"
        )

        st.dataframe(
            session_summary,
            use_container_width=True,
            hide_index=True
        )

    if not backtest_data.empty:

        st.success(
            f'{counts["complete_sessions"]} complete sessions '
            "are available for future backtesting."
        )

    else:

        st.warning(
            "No complete trading sessions are currently "
            "available for backtesting."
        )

    if not partial_data.empty:

        with st.expander(
            "View Partial Session Data"
        ):

            st.dataframe(
                partial_data.tail(100),
                use_container_width=True,
                hide_index=True
            )


    # ==================================================
    # PHASE 2.3: HISTORICAL BACKTEST OUTCOMES
    # ==================================================

    st.divider()

    st.header(
        "Phase 2.3 · Historical Backtesting"
    )

    st.caption(
        "Measures actual future NIFTY price movement after "
        "1M, 3M and 5M candles close. Uses complete sessions only."
    )

    if backtest_data.empty:

        st.warning(
            "Backtesting is unavailable because no complete "
            "sessions are available."
        )

    else:

        with st.spinner(
            "Calculating historical future outcomes..."
        ):

            outcomes = calculate_future_outcomes(
                backtest_data
            )

            outcome_summary = summarize_backtest_outcomes(
                outcomes
            )

        if outcomes.empty or outcome_summary.empty:

            st.warning(
                "Not enough historical observations to calculate "
                "backtest outcomes."
            )

        else:

            st.success(
                "Historical outcome calculations completed."
            )

            total_observations = len(outcomes)

            available_observations = int(
                (
                    outcomes["outcome"] != "UNAVAILABLE"
                ).sum()
            )

            unavailable_observations = (
                total_observations - available_observations
            )

            b1, b2, b3 = st.columns(3)

            b1.metric(
                "Total Outcome Rows",
                f"{total_observations:,}"
            )

            b2.metric(
                "Available Outcomes",
                f"{available_observations:,}"
            )

            b3.metric(
                "Unavailable Outcomes",
                f"{unavailable_observations:,}"
            )

            st.subheader(
                "Timeframe and Horizon Summary"
            )

            display_summary = outcome_summary.rename(
                columns={
                    "timeframe_minutes": "Timeframe (min)",
                    "horizon_minutes": "Future Horizon (min)",
                    "observations": "Observations",
                    "up_count": "UP Count",
                    "down_count": "DOWN Count",
                    "flat_count": "FLAT Count",
                    "average_points": "Average Points",
                    "median_points": "Median Points",
                    "up_percentage": "UP %",
                    "down_percentage": "DOWN %",
                    "flat_percentage": "FLAT %"
                }
            )

            st.dataframe(
                display_summary.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Individual Timeframe Results"
            )

            selected_backtest_tf = st.selectbox(
                "Select Backtest Timeframe",
                [1, 3, 5],
                format_func=lambda x: f"{x}-minute"
            )

            selected_outcomes = outcomes[
                outcomes["timeframe_minutes"]
                == selected_backtest_tf
            ].copy()

            if not selected_outcomes.empty:

                st.dataframe(
                    selected_outcomes[
                        [
                            "timestamp",
                            "horizon_minutes",
                            "close",
                            "future_timestamp",
                            "future_close",
                            "future_points",
                            "future_return",
                            "outcome"
                        ]
                    ].tail(200),
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "UP/DOWN/FLAT describes observed price movement only. "
                "It is not a prediction signal, win rate or strategy accuracy."
            )

            with st.expander(
                "View all historical outcome rows"
            ):

                st.dataframe(
                    outcomes,
                    use_container_width=True,
                    hide_index=True
                )

    
    # ==================================================
    # PHASE 2.4: SIGNAL FEATURE RESEARCH
    # ==================================================

    st.divider()
    st.header("Phase 2.4 · Signal Feature Research")

    st.caption(
        "Historical analysis of indicator conditions "
        "against future NIFTY price movements. Research only."
    )

    if backtest_data.empty:

        st.warning(
            "Feature research unavailable: no complete sessions."
        )

    else:

        with st.spinner("Analyzing historical feature conditions..."):

            research_feature_frames = {}

            research_feature_frames[1] = add_features(
                backtest_data,
                interval_minutes=1
            )

            for research_tf in [3, 5]:

                research_resampled = resample_candles(
                    backtest_data,
                    research_tf
                )

                research_feature_frames[research_tf] = add_features(
                    research_resampled,
                    interval_minutes=research_tf
                )

            research_outcomes = calculate_future_outcomes(
                backtest_data
            )

            signal_results = analyze_signal_features(
                research_feature_frames,
                research_outcomes
            )

            signal_summary = feature_research_summary(
                signal_results
            )

            phase_status = research_status()

        st.subheader("Research Module Status")
        st.json(phase_status)

        if signal_results.empty:

            st.warning(
                "Not enough matched feature observations."
            )

        else:

            st.success(
                "Historical feature research completed."
            )

            st.metric(
                "Feature Research Rows",
                f"{len(signal_results):,}"
            )

            st.subheader("Feature Research Summary")

            st.dataframe(
                signal_summary.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Detailed Feature Conditions")

            selected_research_tf = st.selectbox(
                "Research timeframe",
                [1, 3, 5],
                format_func=lambda x: f"{x}-minute",
                key="phase24_timeframe"
            )

            selected_research_horizon = st.selectbox(
                "Future horizon",
                [5, 10, 15],
                format_func=lambda x: f"{x}-minute",
                key="phase24_horizon"
            )

            filtered_research = signal_results[
                (signal_results["timeframe_minutes"] == selected_research_tf)
                & (signal_results["horizon_minutes"] == selected_research_horizon)
            ]

            st.dataframe(
                filtered_research.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "These are historical descriptive percentages, "
                "not calibrated probabilities or live trading signals."
            )
            
        

    # ==================================================
    # PHASE 2 FEATURE ENGINE
    # ==================================================

    st.divider()

    st.header(
        "Phase 2.2 · Quantitative Research Engine"
    )

    features_1m = add_features(valid_df)

    if features_1m.empty:

        st.error(
            "Feature engine returned no data."
        )

        st.stop()

    features_1m = (
        features_1m.sort_values("timestamp")
        .reset_index(drop=True)
    )

    latest_1m = features_1m.iloc[-1]


    # ==================================================
    # MULTI-TIMEFRAME RETURNS
    # ==================================================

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

    st.subheader(
        "Return Calculation Diagnostics"
    )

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

    st.dataframe(
        pd.DataFrame(diagnostic_rows),
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # TIMEFRAME RESEARCH
    # ==================================================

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

        view = add_features(
            resampled,
            interval_minutes=timeframe
        )

    if view.empty:

        st.warning(
            "Not enough complete candles for this timeframe."
        )

        st.stop()

    view = (
        view.sort_values("timestamp")
        .reset_index(drop=True)
    )

    latest = view.iloc[-1]

    st.caption(
        f"Selected timeframe: {timeframe}-minute"
    )

    st.dataframe(
        view.tail(100),
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # INDICATORS
    # ==================================================

    st.divider()

    st.subheader(
        f"Research Indicators · {timeframe}-minute"
    )

    i1, i2, i3 = st.columns(3)

    i1.metric(
        "Session VWAP",
        show_number(
            latest.get("vwap_session", np.nan)
        )
    )

    i2.metric(
        "VWAP Deviation",
        show_percent(
            latest.get("vwap_deviation", np.nan)
        )
    )

    i3.metric(
        "Volume Z-score",
        show_number(
            latest.get("volume_z20", np.nan)
        )
    )

    volume_available = latest.get(
        "volume_available",
        False
    )

    if pd.isna(volume_available):
        volume_available = False

    if not bool(volume_available):

        st.info(
            "Real traded volume is unavailable for this instrument. "
            "VWAP and Volume Z-score are not reliable."
        )


    # ==================================================
    # REALIZED VOLATILITY
    # ==================================================

    st.divider()

    st.subheader("Realized Volatility")

    v1, v2 = st.columns(2)

    v1.metric(
        "5-period Realized Volatility",
        show_number(
            latest.get("realized_vol_5", np.nan),
            6
        )
    )

    v2.metric(
        "15-period Realized Volatility",
        show_number(
            latest.get("realized_vol_15", np.nan),
            6
        )
    )


    # ==================================================
    # OPENING SNAPSHOT
    # ==================================================

    st.divider()

    st.subheader(
        "Opening Snapshot · 9:15–9:19"
    )

    try:

        local_time = features_1m[
            "timestamp"
        ].dt.tz_convert("Asia/Kolkata")

        latest_day = local_time.dt.date.max()

        day_data = features_1m[
            local_time.dt.date == latest_day
        ].copy()

        snapshot = opening_snapshot(day_data)

        st.json(snapshot)

    except Exception as e:

        st.warning(
            f"Opening snapshot unavailable: "
            f"{type(e).__name__}: {e}"
        )


    # ==================================================
    # RESEARCH STATUS
    # ==================================================

    st.divider()

    st.subheader("Research Engine Status")

    st.write(
        "Phase 2.3 includes historical data integrity, "
        "complete and partial session separation, "
        "future outcome measurement, OHLC validation, "
        "missing candle diagnostics, exact returns, "
        "momentum and volatility analysis."
    )

    st.info(
        "This is a historical research system, not a validated "
        "prediction model. No calibrated probabilities, live "
        "CE/PE signals or automated execution are enabled."
    )


    # ==================================================
    # PHASE 2.5: WALK-FORWARD VALIDATION
    # ==================================================

    st.divider()
    st.header("Phase 2.5 · Walk-Forward Validation")

    st.caption(
        "Chronological out-of-sample model validation. "
        "Research only; not a live trading signal."
    )

    if backtest_data.empty:

        st.warning(
            "Validation unavailable: no complete sessions."
        )

    else:

        with st.spinner(
            "Running chronological walk-forward validation..."
        ):

            validation_feature_frames = {}

            validation_feature_frames[1] = add_features(
                backtest_data,
                interval_minutes=1
            )

            for validation_tf in [3, 5]:

                validation_resampled = resample_candles(
                    backtest_data,
                    validation_tf
                )

                validation_feature_frames[validation_tf] = (
                    add_features(
                        validation_resampled,
                        interval_minutes=validation_tf
                    )
                )

            validation_outcomes = calculate_future_outcomes(
                backtest_data
            )

            validation_result = run_walk_forward_validation(
                validation_feature_frames,
                validation_outcomes,
                min_train_sessions=10,
                test_sessions=3
            )

        st.subheader("Validation Status")
        st.write(validation_result["status"])

        validation_summary = validation_result["summary"]

        if validation_summary.empty:

            st.warning(
                "Insufficient historical sessions or matched "
                "observations for validation."
            )

        else:

            st.success(
                "Walk-forward validation completed."
            )

            st.subheader("Out-of-Sample Performance")

            st.dataframe(
                validation_summary.drop(
                    columns=["confusion_matrix"],
                    errors="ignore"
                ).round(4),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Fold Details")

            st.dataframe(
                validation_result["fold_details"].drop(
                    columns=["confusion_matrix"],
                    errors="ignore"
                ).round(4),
                use_container_width=True,
                hide_index=True
            )

            
            st.subheader("Confusion Matrices")

            validation_predictions = validation_result[
                "predictions"
            ]

            if validation_predictions.empty:
                st.warning(
                    "No out-of-sample predictions available."
                )

            else:
                for (
                    timeframe,
                    horizon,
                ), group in validation_predictions.groupby(
                    [
                        "timeframe_minutes",
                        "horizon_minutes",
                    ]
                ):

                    st.write(
                        f"{int(timeframe)}-minute "
                        f"Timeframe · "
                        f"{int(horizon)}-minute Horizon"
                    )

                    confusion = pd.crosstab(
                        group["outcome"],
                        group["predicted_outcome"],
                    ).reindex(
                        index=["DOWN", "FLAT", "UP"],
                        columns=["DOWN", "FLAT", "UP"],
                        fill_value=0,
                    )

                    confusion.index = [
                        "Actual DOWN",
                        "Actual FLAT",
                        "Actual UP",
                    ]

                    confusion.columns = [
                        "Pred DOWN",
                        "Pred FLAT",
                        "Pred UP",
                    ]

                    st.dataframe(
                        confusion,
                        use_container_width=True,
                    )

            st.subheader("Out-of-Sample Predictions")

            st.dataframe(
                validation_predictions.round(4),
                use_container_width=True,
                hide_index=True,
            )
            

            
                        # ==========================================
            # PHASE 2.5 · MODEL DIAGNOSTICS
            # ==========================================

            diagnostics = run_model_diagnostics(
                validation_result["predictions"],
                validation_result["fold_details"]
            )

            st.divider()
            st.subheader("Model Diagnostics")

            st.write(diagnostics["status"])

            st.markdown("### Overall Diagnostic Metrics")

            st.dataframe(
                diagnostics["overall"].round(4),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Class-wise Performance")

            st.dataframe(
                diagnostics["class_metrics"].round(4),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Prediction Bias")

            st.dataframe(
                diagnostics["prediction_bias"].round(2),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Fold Performance Audit")

            if not diagnostics["fold_audit"].empty:
                st.dataframe(
                    diagnostics["fold_audit"].drop(
                        columns=["confusion_matrix"],
                        errors="ignore"
                    ).round(4),
                    use_container_width=True,
                    hide_index=True
                )

    
            # ==========================================
            # PHASE 2.6 · MODEL IMPROVEMENT COMPARISON
            # ==========================================

            st.divider()
            st.header("Phase 2.6 · Model Improvement")

            st.caption(
                "Baseline vs Class-Weighted model. "
                "Same chronological validation framework."
            )

            with st.spinner(
                "Comparing baseline and class-weighted models..."
            ):

                improvement_result = run_model_improvement(
                    validation_feature_frames,
                    validation_outcomes,
                    min_train_sessions=10,
                    test_sessions=3
                )

            st.subheader("Improvement Status")
            st.write(improvement_result["status"])

            improvement_summary = improvement_result["summary"]

            if improvement_summary.empty:

                st.warning(
                    "No sufficient data for model comparison."
                )

            else:

                st.subheader("Model Performance Comparison")

                st.dataframe(
                    improvement_summary.drop(
                        columns=["confusion_matrix"],
                        errors="ignore"
                    ).round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Model Comparison by Metric")

                comparison = improvement_summary.pivot_table(
                    index=[
                        "timeframe_minutes",
                        "horizon_minutes"
                    ],
                    columns="model",
                    values=[
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1"
                    ]
                )

                st.dataframe(
                    comparison.round(4),
                    use_container_width=True
                )

                st.subheader("Improved Model Prediction Bias")

                weighted_predictions = (
                    improvement_result["predictions"]
                )

                weighted_predictions = weighted_predictions[
                    weighted_predictions["model"]
                    == "CLASS_WEIGHTED"
                ]

                bias_rows = []

                for label in ["DOWN", "FLAT", "UP"]:

                    actual_count = int(
                        (
                            weighted_predictions["outcome"]
                            == label
                        ).sum()
                    )

                    predicted_count = int(
                        (
                            weighted_predictions["predicted_outcome"]
                            == label
                        ).sum()
                    )

                    bias_rows.append({
                        "class": label,
                        "actual_count": actual_count,
                        "predicted_count": predicted_count,
                    })

                st.dataframe(
                    pd.DataFrame(bias_rows),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Improvement Fold Details")

                st.dataframe(
                    improvement_result["fold_details"].drop(
                        columns=["confusion_matrix"],
                        errors="ignore"
                    ).round(4),
                    use_container_width=True,
                    hide_index=True
                )

                            # ==========================================
                # PHASE 2.7 · MODEL STABILITY ANALYSIS
                # ==========================================

                st.divider()
                st.header("Phase 2.7 · Model Stability")

                with st.spinner(
                    "Analyzing model stability across folds..."
                ):

                    stability_result = analyze_model_stability(
                        improvement_result
                    )

                st.subheader("Stability Analysis Status")
                st.write(stability_result["status"])

                st.subheader("Model Stability by Fold")

                st.dataframe(
                    stability_result["stability"].round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Baseline vs Weighted Stability")

                st.dataframe(
                    stability_result["comparison"].round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Exploratory Model Ranking")

                st.dataframe(
                    stability_result["best_model"].round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.warning(
                    "This ranking is exploratory research only. "
                    "It does not establish a profitable trading model."
                )

                
                # ==========================================
                # PHASE 2.8 · FOLD-LEVEL AUDIT
                # ==========================================

                st.divider()
                st.header("Phase 2.8 · Fold-Level Audit")

                fold_audit = stability_result["fold_audit"]

                if fold_audit.empty:

                    st.warning(
                        "No fold audit data available."
                    )

                else:

                    st.success(
                        "Fold-level audit generated successfully."
                    )

                    st.subheader("Fold Audit Results")

                    st.dataframe(
                        fold_audit.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Sample Count Verification")

                    matched_folds = int(
                        fold_audit["sample_counts_match"].sum()
                    )

                    total_folds = len(fold_audit)

                    st.write(
                        f"Matching sample-count folds: "
                        f"{matched_folds} / {total_folds}"
                    )

                    st.subheader("Model Comparison by Fold")

                    st.dataframe(
                        fold_audit[
                            [
                                "timeframe_minutes",
                                "horizon_minutes",
                                "fold",
                                "balanced_accuracy_difference",
                                "accuracy_difference",
                                "macro_f1_difference",
                            ]
                        ].round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.info(
                        "Positive differences favor CLASS_WEIGHTED. "
                        "Negative differences favor BASELINE. "
                        "This is historical validation, not a "
                        "guarantee of future performance."
                    )

               
                # ==========================================
                # PHASE 2.9 · ROBUSTNESS & GENERALIZATION
                # ==========================================

                st.divider()
                st.header(
                    "Phase 2.9 · Robustness & Generalization"
                )

                with st.spinner(
                    "Running robustness and generalization analysis..."
                ):

                    robustness_result = analyze_robustness(
                        improvement_result
                    )

                st.subheader("Robustness Analysis Status")

                st.write(
                    robustness_result["status"]
                )

                st.subheader("Fold Performance")

                fold_performance = (
                    robustness_result["fold_performance"]
                )

                if fold_performance.empty:

                    st.warning(
                        "No fold performance data available."
                    )

                else:

                    st.dataframe(
                        fold_performance.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                st.subheader("Temporal Generalization")

                temporal_analysis = (
                    robustness_result["temporal_analysis"]
                )

                if temporal_analysis.empty:

                    st.warning(
                        "Insufficient folds for temporal comparison."
                    )

                else:

                    st.dataframe(
                        temporal_analysis.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                st.subheader("Class-wise Performance")

                class_performance = (
                    robustness_result["class_performance"]
                )

                if class_performance.empty:

                    st.warning(
                        "No class-wise performance data available."
                    )

                else:

                    st.dataframe(
                        class_performance.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                st.subheader("Robustness Summary")

                robustness_summary = (
                    robustness_result["robustness_summary"]
                )

                if robustness_summary.empty:

                    st.warning(
                        "No robustness summary available."
                    )

                else:

                    st.dataframe(
                        robustness_summary.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                st.warning(
                    "Robustness analysis is historical research. "
                    "It does not establish future accuracy, "
                    "profitability, or live trading readiness."
                )

            
                
                # ==========================================
                # PHASE 3.1 · DATA ALIGNMENT AUDIT
                # ==========================================

                st.divider()
                st.header("Phase 3.1 · Data Alignment Audit")

                with st.spinner(
                    "Running feature timing and target alignment audit..."
                ):
                    phase3_result = run_phase3_audit(
                        validation_feature_frames,
                        validation_outcomes,
                        improvement_result,
                    )

                st.subheader("Audit Status")
                st.write(phase3_result["status"])

                audit_summary = phase3_result["summary"]

                if audit_summary:
                    st.subheader("Audit Summary")
                    st.json(audit_summary)

                audit_checks = phase3_result["checks"]

                if not audit_checks.empty:
                    st.subheader("Individual Audit Checks")

                    st.dataframe(
                        audit_checks,
                        use_container_width=True,
                        hide_index=True,
                    )

                    warning_rows = audit_checks[
                        audit_checks["check"]
                        == "Suspicious feature-name scan"
                    ]

                    if not warning_rows.empty:
                        st.subheader("Suspicious Columns Details")

                        st.code(
                            str(warning_rows.iloc[0]["details"])
                        )

                st.subheader("Audited Dataset")

                audited_dataset = phase3_result["dataset"]

                if audited_dataset.empty:
                    st.warning("No audited dataset available.")
                else:
                    st.write(
                        f"Audited dataset rows: {len(audited_dataset)}"
                    )

                    st.dataframe(
                        audited_dataset.head(100),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.warning(
                    "This audit checks feature timing, target alignment, "
                    "and prediction structure. It does not prove complete "
                    "absence of future-data leakage or establish a "
                    "profitable trading strategy."
                )
                
            
                # ==========================================
                # PHASE 3.2 · ADVANCED VALIDATION
                # ==========================================

                st.divider()
                st.header("Phase 3.2 · Advanced Validation")

                with st.spinner(
                    "Running advanced model validation..."
                ):
                    advanced_result = analyze_advanced_validation(
                        improvement_result
                    )

                st.subheader("Advanced Validation Status")
                st.write(advanced_result["status"])

                st.caption(advanced_result["message"])

                st.subheader("Validation Summary")
                st.json(advanced_result["summary"])

                st.subheader("Data Quality")
                st.json(advanced_result["data_quality"])

                st.subheader("Paired Model Comparison")

                paired_comparison = advanced_result[
                    "paired_comparison"
                ]

                if paired_comparison.empty:
                    st.warning(
                        "No paired BASELINE and CLASS_WEIGHTED "
                        "folds available."
                    )
                else:
                    st.dataframe(
                        paired_comparison,
                        use_container_width=True,
                        hide_index=True,
                    )

                st.subheader("Fold-wise Performance")

                fold_metrics = advanced_result["fold_metrics"]

                if fold_metrics.empty:
                    st.warning("No fold metrics available.")
                else:
                    st.dataframe(
                        fold_metrics,
                        use_container_width=True,
                        hide_index=True,
                    )

                st.subheader("Temporal Stability")

                temporal_analysis = advanced_result[
                    "temporal_analysis"
                ]

                if temporal_analysis.empty:
                    st.info(
                        "Insufficient folds for temporal analysis."
                    )
                else:
                    st.dataframe(
                        temporal_analysis,
                        use_container_width=True,
                        hide_index=True,
                    )

                st.subheader("Performance Uncertainty")

                uncertainty = advanced_result["uncertainty"]

                if uncertainty.empty:
                    st.info(
                        "Insufficient paired folds for uncertainty analysis."
                    )
                else:
                    st.dataframe(
                        uncertainty,
                        use_container_width=True,
                        hide_index=True,
                    )

                st.subheader("Majority Class Baseline")

                st.json(
                    advanced_result["baseline_reference"]
                )

                st.warning(
                    "Phase 3.2 is research-only. Fold comparisons "
                    "and uncertainty intervals do not prove a "
                    "profitable trading edge or live-market readiness."
                )

            
            # ============================================================
            # PHASE 3.3 - PROBABILITY CALIBRATION AUDIT
            # ============================================================

            st.divider()
            st.header("Phase 3.3 · Probability Calibration")

            try:
                with st.spinner("Running probability calibration audit..."):
                    calibration_result = analyze_probability_calibration(
                        improvement_result
                    )

                st.subheader("Calibration Audit Status")
                st.write(calibration_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(calibration_result.get("message", "Probability calibration audit completed."))

                st.subheader("1. Probability Quality Summary")
                calibration_summary = calibration_result.get("summary")

                if calibration_summary is not None and not calibration_summary.empty:
                    st.dataframe(calibration_summary, use_container_width=True, hide_index=True)
                else:
                    st.info("Calibration summary is not available.")

                st.subheader("2. Reliability Analysis")
                reliability_data = calibration_result.get("reliability")

                if reliability_data is not None and not reliability_data.empty:
                    st.dataframe(reliability_data, use_container_width=True, hide_index=True)
                else:
                    st.info("Reliability analysis is not available.")

                st.subheader("3. Class-wise Reliability")
                class_reliability = calibration_result.get("class_reliability")

                if class_reliability is not None and not class_reliability.empty:
                    st.dataframe(class_reliability, use_container_width=True, hide_index=True)
                else:
                    st.info("Class-wise reliability data is not available.")

                st.subheader("4. Data Quality")
                calibration_quality = calibration_result.get("quality")

                if calibration_quality is not None:
                    st.json(calibration_quality)
                else:
                    st.info("Calibration data quality details are unavailable.")

                st.warning(
                    "This phase audits probability reliability only. "
                    "No calibration model has been fitted or deployed. "
                    "Do not treat these as calibrated trading probabilities."
                )

            except Exception as e:
                st.error("Phase 3.3 Probability Calibration failed.")
                st.exception(e)
                
            
            # ============================================================
            # PHASE 3.4 - MARKET REGIME DETECTION
            # ============================================================

            regime_result = {
                "status": "REGIME_ANALYSIS_NOT_RUN",
                "message": "Market regime analysis has not completed.",
                "data": pd.DataFrame(),
                "summary": pd.DataFrame(),
                "quality": {},
            }

            st.divider()
            st.header("Phase 3.4 · Market Regime Detection")

            try:
                with st.spinner("Detecting NIFTY market regimes..."):
                    regime_result = analyze_market_regimes(df)

                st.subheader("Market Regime Status")
                st.write(regime_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(regime_result.get("message", ""))

                regime_summary = regime_result.get("summary")
                regime_data = regime_result.get("data")

                st.subheader("Regime Distribution")

                if regime_summary is not None and not regime_summary.empty:
                    st.dataframe(
                        regime_summary,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No classified market regimes available yet.")

                st.subheader("Latest Market Regime")

                if regime_data is not None and not regime_data.empty:
                    latest_regime = regime_data.iloc[-1]

                    st.metric(
                        "Latest Regime",
                        str(latest_regime["market_regime"]),
                    )

                    st.write(
                        "Latest candle:",
                        str(latest_regime["timestamp"]),
                    )

                    st.write(
                        "Realized Volatility (20 bars):",
                        latest_regime["realized_vol_20"],
                    )

                    st.write(
                        "Efficiency Ratio (20 bars):",
                        latest_regime["efficiency_ratio_20"],
                    )

                    st.subheader("Recent Regime History")

                    st.dataframe(
                        regime_data[
                            [
                                "timestamp",
                                "close",
                                "realized_vol_20",
                                "efficiency_ratio_20",
                                "market_regime",
                            ]
                        ].tail(30),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.subheader("Regime Data Quality")
                st.json(regime_result.get("quality", {}))

                st.warning(
                    "Phase 3.4 is research-only. Regime labels are "
                    "experimental classifications, not trading signals."
                )

            except Exception as e:
                st.error("Phase 3.4 Market Regime Detection failed.")
                st.exception(e)

    

            # ============================================================
            # PHASE 3.4 - REGIME-WISE MODEL PERFORMANCE VALIDATION
            # ============================================================

            regime_validation = {
                "status": "REGIME_VALIDATION_NOT_RUN",
                "message": "Regime-wise validation has not completed.",
                "summary": pd.DataFrame(),
                "fold_metrics": pd.DataFrame(),
                "class_metrics": pd.DataFrame(),
                "quality": {},
            }

            st.divider()
            st.header("Phase 3.4 · Regime-wise Model Validation")

            try:
                with st.spinner("Analyzing model performance by market regime..."):
                    regime_validation = analyze_regime_performance(
                        improvement_result,
                        locals().get("regime_result"),
                    )

                st.subheader("Regime Validation Status")
                st.write(
                    regime_validation.get(
                        "status",
                        "STATUS UNAVAILABLE",
                    )
                )
                st.caption(
                    regime_validation.get("message", "")
                )

                st.subheader("1. Regime-wise Performance")

                regime_performance = regime_validation.get("summary")

                if regime_performance is not None and not regime_performance.empty:
                    st.dataframe(
                        regime_performance,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Regime-wise performance is not available.")

                st.subheader("2. Fold-wise Performance")

                regime_fold_metrics = regime_validation.get("fold_metrics")

                if regime_fold_metrics is not None and not regime_fold_metrics.empty:
                    st.dataframe(
                        regime_fold_metrics,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Fold-wise metrics are not available.")

                st.subheader("3. Class-wise Performance")

                regime_class_metrics = regime_validation.get("class_metrics")

                if regime_class_metrics is not None and not regime_class_metrics.empty:
                    st.dataframe(
                        regime_class_metrics,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Class-wise metrics are not available.")

                st.subheader("4. Regime Matching Quality")

                st.json(
                    regime_validation.get("quality", {})
                )

                st.warning(
                    "Research-only: regime-wise historical performance "
                    "does not prove future profitability or live trading readiness."
                )

            except Exception as e:
                st.error("Regime-wise Model Validation failed.")
                st.exception(e)

            
            # ============================================================
            # PHASE 3.5 - REGIME-WISE MODEL STABILITY & ROBUSTNESS
            # ============================================================

            st.divider()
            st.header("Phase 3.5 · Regime-wise Model Stability & Robustness")

            try:
                with st.spinner("Analyzing paired model stability across market regimes..."):
                    regime_stability_result = analyze_regime_stability(
                        locals().get("regime_validation"),
                        min_paired_folds=2,
                    )

                st.subheader("Stability Analysis Status")
                st.write(regime_stability_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(regime_stability_result.get("message", ""))

                st.subheader("1. Regime-wise Stability Summary")
                stability_summary = regime_stability_result.get("summary")

                if stability_summary is not None and not stability_summary.empty:
                    st.dataframe(
                        stability_summary.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No paired regime-wise stability summary is available.")

                st.subheader("2. Fold-by-Fold Model Comparison")
                stability_fold_comparison = regime_stability_result.get("fold_comparison")

                if stability_fold_comparison is not None and not stability_fold_comparison.empty:
                    st.dataframe(
                        stability_fold_comparison.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No paired fold comparisons are available.")

                st.subheader("3. Metric Stability")
                metric_stability = regime_stability_result.get("stability")

                if metric_stability is not None and not metric_stability.empty:
                    st.dataframe(
                        metric_stability.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Metric stability results are not available.")

                st.subheader("4. Stability Data Quality")
                st.json(regime_stability_result.get("quality", {}))

                st.warning(
                    "Phase 3.5 is research-only. Fold consistency and historical "
                    "model comparisons do not prove future accuracy, profitability, "
                    "or live trading readiness."
                )

            except Exception as e:
                st.error("Phase 3.5 Regime-wise Model Stability failed.")
                st.exception(e)

            # ============================================================
            # PHASE 3.6 - REGIME-AWARE MODEL GENERALIZATION
            # ============================================================

            st.divider()
            st.header("Phase 3.6 · Regime-Aware Model Generalization")
            st.caption(
                "Compares the latest chronological test fold with prior folds "
                "separately by model and market regime. Research only."
            )

            try:
                with st.spinner("Evaluating regime-aware model generalization..."):
                    generalization_result = analyze_regime_generalization(
                        regime_validation,
                        min_history_folds=2,
                    )

                st.subheader("Generalization Analysis Status")
                st.write(generalization_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(generalization_result.get("message", ""))

                st.subheader("1. Latest Fold vs Historical Median")
                generalization_summary = generalization_result.get("generalization_summary")

                if generalization_summary is not None and not generalization_summary.empty:
                    st.dataframe(
                        generalization_summary.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No generalization comparison is available.")

                st.subheader("2. Latest Fold Comparison")
                latest_fold_comparison = generalization_result.get("latest_fold_comparison")

                if latest_fold_comparison is not None and not latest_fold_comparison.empty:
                    st.dataframe(
                        latest_fold_comparison.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Latest-fold comparison data is not available.")

                st.subheader("3. Market Regime Coverage")
                regime_coverage = generalization_result.get("regime_coverage")

                if regime_coverage is not None and not regime_coverage.empty:
                    st.dataframe(
                        regime_coverage,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Regime coverage information is not available.")

                st.subheader("4. Generalization Data Quality")
                st.json(generalization_result.get("quality", {}))

                st.warning(
                    "Phase 3.6 is research-only. A latest-fold comparison with "
                    "historical medians does not establish future profitability, "
                    "predictive reliability, or live trading readiness."
                )

            except Exception as e:
                st.error("Phase 3.6 Regime-Aware Model Generalization failed.")
                st.exception(e)

            # ============================================================
            # PHASE 3.7 - REGIME TRANSITION & MODEL DRIFT AUDIT
            # ============================================================

            st.divider()
            st.header("Phase 3.7 · Regime Transition & Model Drift Audit")
            st.caption(
                "Descriptive review of observed market-regime transitions and "
                "first-to-latest chronological fold metric changes. Research only."
            )

            try:
                with st.spinner("Auditing regime transitions and model drift..."):
                    regime_drift_result = analyze_regime_drift(
                        regime_result,
                        regime_validation,
                        min_transition_events=5,
                    )

                st.subheader("Drift Audit Status")
                st.write(regime_drift_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(regime_drift_result.get("message", ""))

                st.subheader("1. Regime Transition Summary")
                transition_summary = regime_drift_result.get("transition_summary")
                if transition_summary is not None and not transition_summary.empty:
                    st.dataframe(
                        transition_summary,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No regime transition pairs are available.")

                st.subheader("2. Recent Regime Transition Events")
                transition_events = regime_drift_result.get("transition_events")
                if transition_events is not None and not transition_events.empty:
                    st.dataframe(
                        transition_events.tail(100),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No regime transition events are available.")

                st.subheader("3. Model Performance Drift by Regime")
                fold_drift = regime_drift_result.get("fold_drift")
                if fold_drift is not None and not fold_drift.empty:
                    st.dataframe(
                        fold_drift.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Insufficient fold history for drift comparison.")

                st.subheader("4. Drift Audit Data Quality")
                st.json(regime_drift_result.get("quality", {}))

                st.warning(
                    "Phase 3.7 is descriptive research only. Regime transition counts "
                    "do not establish causation, and first-to-latest fold changes do "
                    "not prove persistent model drift, future performance, or profitability."
                )

            except Exception as e:
                st.error("Phase 3.7 Regime Transition & Model Drift Audit failed.")
                st.exception(e)

            # ============================================================
            # PHASE 3.8 - INTEGRATED RESEARCH RELIABILITY ASSESSMENT
            # ============================================================

            st.divider()
            st.header("Phase 3.8 · Integrated Research Reliability Assessment")
            st.caption(
                "Consolidates Phase 3.1-3.7 audit statuses and output coverage. "
                "Research only; this is not trading-readiness certification."
            )

            try:
                with st.spinner("Consolidating research reliability assessments..."):
                    integrated_reliability = assess_research_reliability(
                        locals().get("phase3_result"),
                        locals().get("advanced_result"),
                        locals().get("calibration_result"),
                        regime_result,
                        regime_validation,
                        locals().get("regime_stability_result"),
                        locals().get("generalization_result"),
                        locals().get("regime_drift_result"),
                    )

                st.subheader("Integrated Assessment Status")
                st.write(integrated_reliability.get("status", "STATUS UNAVAILABLE"))
                st.caption(integrated_reliability.get("message", ""))

                st.subheader("1. Component-wise Research Assessment")
                component_assessment = integrated_reliability.get("component_assessment")
                if component_assessment is not None and not component_assessment.empty:
                    st.dataframe(
                        component_assessment,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning("No integrated component assessment is available.")

                st.subheader("2. Integrated Data Quality and Coverage")
                st.json(integrated_reliability.get("quality", {}))

                st.warning(
                    "Phase 3.8 consolidates reported module statuses and output coverage. "
                    "It does not independently reproduce every audit, prove zero data leakage, "
                    "establish a profitable edge, select option premiums, or authorize live trading. "
                    "Any LIMITED DATA, FAILED, or MISSING component requires investigation."
                )

            except Exception as e:
                st.error("Phase 3.8 Integrated Research Reliability Assessment failed.")
                st.exception(e)

            # ============================================================
            # PHASE 3.9 - STATISTICAL SIGNIFICANCE & UNCERTAINTY
            # ============================================================

            st.divider()
            st.header("Phase 3.9 · Statistical Significance & Uncertainty")
            st.caption(
                "Paired BASELINE vs CLASS_WEIGHTED fold comparisons with "
                "bootstrap uncertainty intervals and an exact sign test. Research only."
            )

            try:
                with st.spinner("Estimating paired-fold statistical uncertainty..."):
                    statistical_result = analyze_statistical_significance(
                        regime_validation,
                        min_paired_folds=5,
                        bootstrap_samples=2000,
                        random_seed=920,
                    )

                st.subheader("Statistical Analysis Status")
                st.write(statistical_result.get("status", "STATUS UNAVAILABLE"))
                st.caption(statistical_result.get("message", ""))

                st.subheader("1. Regime-wise Statistical Summary")
                statistical_summary = statistical_result.get("summary")
                if statistical_summary is not None and not statistical_summary.empty:
                    st.dataframe(
                        statistical_summary.round(5),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Insufficient paired-fold data for statistical summary.")

                st.subheader("2. Paired Fold Comparison")
                statistical_folds = statistical_result.get("fold_comparison")
                if statistical_folds is not None and not statistical_folds.empty:
                    st.dataframe(
                        statistical_folds.round(5),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No paired fold comparisons are available.")

                st.subheader("3. Statistical Data Quality")
                st.json(statistical_result.get("quality", {}))

                st.warning(
                    "Bootstrap intervals and sign-test p-values are descriptive fold-level "
                    "evidence. Fold dependence, repeated model selection, limited history, "
                    "and regime classification uncertainty can invalidate simple inferential "
                    "assumptions. This does not prove a profitable edge or authorize trading."
                )

            except Exception as e:
                st.error("Phase 3.9 Statistical Significance & Uncertainty failed.")
                st.exception(e)


            # ============================================================
            # PHASE 3.10 - FINAL RESEARCH READINESS & DECISION-ENGINE AUDIT
            # ============================================================

            st.divider()
            st.header("Phase 3.10 · Final Research Readiness & Decision-Engine Audit")
            st.caption(
                "Consolidates research outputs and checks prerequisites for the "
                "planned explainable NIFTY options decision engine. No live orders."
            )

            try:
                with st.spinner("Running final research readiness and prerequisite audit..."):
                    final_readiness = assess_final_readiness(
                        locals().get("phase3_result"),
                        locals().get("advanced_result"),
                        locals().get("calibration_result"),
                        locals().get("regime_result"),
                        locals().get("regime_validation"),
                        locals().get("regime_stability_result"),
                        locals().get("generalization_result"),
                        locals().get("regime_drift_result"),
                        locals().get("integrated_reliability"),
                        locals().get("statistical_result"),
                        market_data=valid_df,
                        option_chain_available=option_chain_available,
                        live_feed_available=False,
                        paper_execution_tested=False,
                    )

                st.subheader("Final Readiness Status")
                st.write(final_readiness.get("status", "STATUS UNAVAILABLE"))
                st.caption(final_readiness.get("message", ""))

                st.subheader("1. Research and Prerequisite Assessment")
                readiness_table = final_readiness.get("assessment")
                if readiness_table is not None and not readiness_table.empty:
                    st.dataframe(
                        readiness_table,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning("No readiness assessment rows are available.")

                st.subheader("2. Readiness Summary")
                st.json(final_readiness.get("summary", {}))

                st.warning(
                    "Phase 3.10 is a final research/readiness audit, not a live trading bot. "
                    "The Upstox option-chain panel provides a manually refreshed REST snapshot, "
                    "not a persistent WebSocket feed. Live-stream health and paper-execution "
                    "evidence are still unavailable. "
                    "Therefore live CALL/PUT, best strike/premium, entry, SL and targets are "
                    "not generated. Until those feeds and tests are integrated, the only safe "
                    "operational state is RESEARCH ONLY / NO TRADE."
                )

            except Exception as e:
                st.error("Phase 3.10 Final Readiness Audit failed.")
                st.exception(e)

            st.info(
                "Class weighting is an experiment. "
                "Only out-of-sample comparisons can establish "
                "whether it improves model performance."
            )
     

    st.info(
        "Walk-forward results are historical out-of-sample "
        "research metrics. They are not guaranteed future accuracy, "
        "calibrated probabilities, or trading recommendations."
    )


except Exception as e:

    st.error(
        f"Research Engine Error: {type(e).__name__}: {e}"
    )
