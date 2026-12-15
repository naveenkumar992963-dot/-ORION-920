"""ORION-920 AQRM Phase 3.7: Regime Transition & Model Drift Audit.
Research-only descriptive audit; no signals, orders, or model adaptation.
"""
import numpy as np
import pandas as pd

METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]
REGIMES = ["SIDEWAYS", "TRENDING", "HIGH_VOLATILITY", "LOW_VOLATILITY"]
MODELS = ["BASELINE", "CLASS_WEIGHTED"]


def _empty(status, message, quality=None):
    return {
        "status": status, "message": message,
        "transition_summary": pd.DataFrame(),
        "transition_events": pd.DataFrame(),
        "fold_drift": pd.DataFrame(),
        "quality": quality or {},
    }


def _prepare_regimes(regime_result):
    if not isinstance(regime_result, dict) or regime_result.get("status") != "REGIME_ANALYSIS_COMPLETED":
        raise ValueError("Phase 3.4 market regime analysis is not completed.")
    data = regime_result.get("data")
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("No classified regime observations are available.")
    required = ["timestamp", "market_regime"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Regime data columns missing: {missing}")
    out = data[required].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["market_regime"] = out["market_regime"].astype(str).str.upper().str.strip()
    out = out.dropna(subset=["timestamp"])
    out = out[out["market_regime"].isin(REGIMES)]
    return out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _transitions(data):
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    out = data.copy()
    out["previous_regime"] = out["market_regime"].shift(1)
    out["transition"] = out["previous_regime"].notna() & (out["market_regime"] != out["previous_regime"])
    events = out.loc[out["transition"], ["timestamp", "previous_regime", "market_regime"]].copy()
    if events.empty:
        return events, pd.DataFrame(columns=["previous_regime", "market_regime", "transitions"])
    summary = (events.groupby(["previous_regime", "market_regime"]).size()
               .rename("transitions").reset_index().sort_values("transitions", ascending=False))
    return events.reset_index(drop=True), summary.reset_index(drop=True)


def _fold_drift(regime_validation):
    if not isinstance(regime_validation, dict) or regime_validation.get("status") != "REGIME_VALIDATION_COMPLETED":
        raise ValueError("Phase 3.4 regime-wise model validation is not completed.")
    folds = regime_validation.get("fold_metrics")
    if not isinstance(folds, pd.DataFrame) or folds.empty:
        raise ValueError("No regime-wise fold metrics are available.")
    required = ["timeframe_minutes", "horizon_minutes", "model", "market_regime", "fold", "observations", *METRICS]
    missing = [c for c in required if c not in folds.columns]
    if missing:
        raise ValueError(f"Fold metric columns missing: {missing}")
    data = folds[required].copy()
    for col in ["timeframe_minutes", "horizon_minutes", "fold", "observations", *METRICS]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["model"] = data["model"].astype(str).str.upper().str.strip()
    data["market_regime"] = data["market_regime"].astype(str).str.upper().str.strip()
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["timeframe_minutes", "horizon_minutes", "fold", "observations"])
    data = data[data["model"].isin(MODELS) & data["market_regime"].isin(REGIMES) & (data["observations"] > 0)]
    rows = []
    keys = ["timeframe_minutes", "horizon_minutes", "model", "market_regime"]
    for key, group in data.groupby(keys):
        group = group.groupby("fold", as_index=False).agg({"observations": "sum", **{m: "mean" for m in METRICS}}).sort_values("fold")
        if len(group) < 2:
            continue
        first, latest = group.iloc[0], group.iloc[-1]
        row = dict(zip(keys, key))
        row.update({"first_fold": first["fold"], "latest_fold": latest["fold"],
                    "folds_observed": int(len(group)), "latest_observations": int(latest["observations"])})
        for metric in METRICS:
            row[f"first_{metric}"] = first[metric]
            row[f"latest_{metric}"] = latest[metric]
            row[f"drift_{metric}"] = latest[metric] - first[metric] if pd.notna(latest[metric]) and pd.notna(first[metric]) else np.nan
        rows.append(row)
    return pd.DataFrame(rows), int(len(data))


def analyze_regime_drift(regime_result, regime_validation, min_transition_events=5):
    """Describe observed regime changes and first-to-latest fold metric drift."""
    try:
        if not isinstance(min_transition_events, int) or min_transition_events < 1:
            raise ValueError("min_transition_events must be a positive integer.")
        regimes = _prepare_regimes(regime_result)
        events, transition_summary = _transitions(regimes)
        fold_drift, fold_rows = _fold_drift(regime_validation)
        enough = len(events) >= min_transition_events
        quality = {
            "classified_regime_rows": int(len(regimes)),
            "transition_event_count": int(len(events)),
            "minimum_transition_events_for_descriptive_review": min_transition_events,
            "transition_sample_sufficient": bool(enough),
            "fold_metric_input_rows": fold_rows,
            "fold_drift_groups": int(len(fold_drift)),
            "drift_definition": "latest available fold metric minus first available fold metric within each timeframe, horizon, model, and regime",
            "transition_analysis_is_descriptive_only": True,
            "no_causal_claim_or_live_adaptation": True,
            "research_only": True,
        }
        status = "REGIME_DRIFT_COMPLETED" if enough and not fold_drift.empty else "REGIME_DRIFT_LIMITED_DATA"
        message = ("Observed regime transitions and chronological fold-level metric drift summarized. "
                   "Transition counts do not imply causation; first-to-latest drift is sensitive to sample size.")
        return {"status": status, "message": message, "transition_summary": transition_summary,
                "transition_events": events, "fold_drift": fold_drift, "quality": quality}
    except Exception as exc:
        return _empty("REGIME_DRIFT_FAILED", str(exc), {"error": str(exc), "research_only": True})
      
