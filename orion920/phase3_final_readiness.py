"""
ORION-920 Phase 3.10
Final Research Readiness & Decision-Engine Requirements Audit.

This module deliberately does NOT generate live CE/PE orders or prices.
It evaluates research evidence and whether required live option data/execution
components are present. Missing prerequisites result in NOT READY.
"""
from __future__ import annotations

import pandas as pd


def _status_of(result):
    if not isinstance(result, dict):
        return "MISSING"
    status = str(result.get("status", "UNKNOWN")).upper()
    if "FAILED" in status or "ERROR" in status:
        return "FAILED"
    if "LIMITED" in status or "INSUFFICIENT" in status:
        return "LIMITED"
    if "COMPLETED" in status or "SUCCESS" in status:
        return "REPORTED"
    return status


def assess_final_readiness(
    phase31=None,
    phase32=None,
    phase33=None,
    regime_result=None,
    regime_validation=None,
    regime_stability=None,
    generalization=None,
    drift=None,
    integrated_reliability=None,
    statistical_significance=None,
    market_data=None,
    option_chain_available=False,
    live_feed_available=False,
    paper_execution_tested=False,
):
    """Return a conservative readiness audit, not a trading signal."""
    research_inputs = [
        ("Phase 3.1 Data alignment audit", phase31),
        ("Phase 3.2 Advanced validation", phase32),
        ("Phase 3.3 Probability calibration audit", phase33),
        ("Phase 3.4 Market regime detection", regime_result),
        ("Phase 3.4 Regime-wise validation", regime_validation),
        ("Phase 3.5 Regime stability", regime_stability),
        ("Phase 3.6 Generalization", generalization),
        ("Phase 3.7 Drift audit", drift),
        ("Phase 3.8 Integrated reliability", integrated_reliability),
        ("Phase 3.9 Statistical significance", statistical_significance),
    ]

    rows = []
    for name, result in research_inputs:
        status = _status_of(result)
        rows.append({
            "Component": name,
            "Reported Status": status,
            "Readiness": (
                "REVIEW REQUIRED" if status in {"MISSING", "FAILED", "LIMITED", "UNKNOWN"}
                else "OUTPUT REPORTED"
            ),
        })

    market_rows = 0
    has_ohlc = False
    if isinstance(market_data, pd.DataFrame):
        market_rows = len(market_data)
        has_ohlc = market_rows > 0 and all(
            col in market_data.columns for col in ["timestamp", "open", "high", "low", "close"]
        )

    prerequisites = [
        ("Historical NIFTY OHLC data", has_ohlc, "Required for historical research"),
        ("Live NIFTY feed with freshness checks", bool(live_feed_available), "Not evidenced by historical candles alone"),
        ("Live option chain with bid/ask, volume and OI", bool(option_chain_available), "Required for strike and premium selection"),
        ("Greeks and IV data with timestamp alignment", bool(option_chain_available), "Required for Delta/Gamma/Theta/Vega/IV filtering"),
        ("Paper execution and slippage test", bool(paper_execution_tested), "Required before any live-use consideration"),
    ]
    for name, passed, note in prerequisites:
        rows.append({
            "Component": name,
            "Reported Status": "AVAILABLE" if passed else "NOT AVAILABLE",
            "Readiness": "PREREQUISITE PRESENT" if passed else "BLOCKED",
        })

    report = pd.DataFrame(rows)
    blocked = int((report["Readiness"] == "BLOCKED").sum())
    review = int((report["Readiness"] == "REVIEW REQUIRED").sum())
    research_reported = sum(
        1 for _, result in research_inputs if _status_of(result) == "REPORTED"
    )

    # Conservative gate: research outputs may be reported, but a bot cannot be
    # called operational without verified live option data and paper testing.
    live_ready = blocked == 0 and review == 0
    status = "READINESS_GATE_PASSED" if live_ready else "NOT_LIVE_READY"
    summary = {
        "status": status,
        "research_components_reported": research_reported,
        "research_components_total": len(research_inputs),
        "blocked_prerequisites": blocked,
        "research_components_requiring_review": review,
        "historical_market_rows": market_rows,
        "historical_ohlc_available": bool(has_ohlc),
        "live_trading_enabled": False,
        "decision": "NO TRADE / RESEARCH ONLY",
        "reason": (
            "All declared prerequisites are present; independent validation is still required."
            if live_ready else
            "One or more live-data, option-chain, Greeks/IV, paper-execution, or research-audit prerequisites are missing or require review."
        ),
    }
    return {
        "status": status,
        "message": summary["reason"],
        "summary": summary,
        "assessment": report,
    }
  
