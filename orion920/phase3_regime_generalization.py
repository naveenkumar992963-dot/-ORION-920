"""
ORION-920 AQRM
Phase 3.6: Regime-Aware Model Generalization

Compares the latest chronological walk-forward test fold with prior folds,
separately by timeframe, horizon, model, and market regime.
Research-only. Does not create trading signals or place orders.
"""

import numpy as np
import pandas as pd

METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]
MODELS = ["BASELINE", "CLASS_WEIGHTED"]
REGIMES = ["SIDEWAYS", "TRENDING", "HIGH_VOLATILITY", "LOW_VOLATILITY"]
REQUIRED = [
    "timeframe_minutes", "horizon_minutes", "model", "market_regime",
    "fold", "observations", *METRICS,
]


def _empty(status, message, quality=None):
    return {
        "status": status,
        "message": message,
        "generalization_summary": pd.DataFrame(),
        "latest_fold_comparison": pd.DataFrame(),
        "regime_coverage": pd.DataFrame(),
        "quality": quality or {},
    }


def _prepare(regime_validation):
    if not isinstance(regime_validation, dict):
        raise ValueError("Phase 3.4 result must be a dictionary.")
    if regime_validation.get("status") != "REGIME_VALIDATION_COMPLETED":
        raise ValueError("Phase 3.4 regime validation is not completed.")

    folds = regime_validation.get("fold_metrics")
    if not isinstance(folds, pd.DataFrame) or folds.empty:
        raise ValueError("No regime-wise fold metrics are available.")

    missing = [c for c in REQUIRED if c not in folds.columns]
    if missing:
        raise ValueError(f"Required fold metric columns missing: {missing}")

    data = folds[REQUIRED].copy()
    numeric = ["timeframe_minutes", "horizon_minutes", "fold", "observations", *METRICS]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["model"] = data["model"].astype(str).str.upper().str.strip()
    data["market_regime"] = data["market_regime"].astype(str).str.upper().str.strip()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["timeframe_minutes", "horizon_minutes", "fold", "observations"])
    data = data[data["model"].isin(MODELS) & data["market_regime"].isin(REGIMES)]
    data = data[data["observations"] > 0]
    return data


def _build(data, min_history_folds):
    keys = ["timeframe_minutes", "horizon_minutes"]
    summary_rows, coverage_rows = [], []

    if data.empty:
        return pd.DataFrame(), pd.DataFrame()

    for (timeframe, horizon), block in data.groupby(keys):
        latest_fold = block["fold"].max()
        latest = block[block["fold"] == latest_fold]
        prior = block[block["fold"] < latest_fold]

        present_regimes = sorted(set(latest["market_regime"]))
        for regime in REGIMES:
            regime_latest = latest[latest["market_regime"] == regime]
            regime_prior = prior[prior["market_regime"] == regime]
            coverage_rows.append({
                "timeframe_minutes": timeframe,
                "horizon_minutes": horizon,
                "latest_fold": latest_fold,
                "market_regime": regime,
                "present_in_latest_fold": regime in present_regimes,
                "latest_fold_observations": int(regime_latest["observations"].sum()),
                "historical_folds_available": int(regime_prior["fold"].nunique()),
            })

            for model in MODELS:
                current = regime_latest[regime_latest["model"] == model]
                history = regime_prior[regime_prior["model"] == model]
                # Collapse duplicate rows within a fold defensively.
                current_metrics = current[METRICS].mean(numeric_only=True) if not current.empty else pd.Series(dtype=float)
                historical = history.groupby("fold")[METRICS].mean() if not history.empty else pd.DataFrame(columns=METRICS)
                row = {
                    "timeframe_minutes": timeframe,
                    "horizon_minutes": horizon,
                    "latest_fold": latest_fold,
                    "model": model,
                    "market_regime": regime,
                    "latest_observations": int(current["observations"].sum()) if not current.empty else 0,
                    "historical_folds": int(historical.shape[0]),
                    "latest_fold_available": not current.empty,
                    "sufficient_historical_folds": int(historical.shape[0]) >= min_history_folds,
                }
                for metric in METRICS:
                    latest_value = current_metrics.get(metric, np.nan)
                    historical_median = historical[metric].median() if metric in historical and not historical.empty else np.nan
                    row[f"latest_{metric}"] = latest_value
                    row[f"historical_median_{metric}"] = historical_median
                    row[f"generalization_gap_{metric}"] = (
                        latest_value - historical_median
                        if pd.notna(latest_value) and pd.notna(historical_median)
                        else np.nan
                    )
                summary_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(coverage_rows)


def analyze_regime_generalization(regime_validation, min_history_folds=2):
    """Compare the latest chronological test fold with preceding folds."""
    try:
        if not isinstance(min_history_folds, int) or min_history_folds < 1:
            raise ValueError("min_history_folds must be a positive integer.")
        data = _prepare(regime_validation)
        if data.empty:
            return _empty("REGIME_GENERALIZATION_INSUFFICIENT_DATA", "No usable fold metrics found.")

        summary, coverage = _build(data, min_history_folds)
        if summary.empty:
            return _empty("REGIME_GENERALIZATION_INSUFFICIENT_DATA", "No generalization comparisons could be built.")

        available = summary[summary["latest_fold_available"]]
        insufficient = int((available["historical_folds"] < min_history_folds).sum())
        missing_latest = int((~summary["latest_fold_available"]).sum())
        quality = {
            "input_fold_rows": int(len(data)),
            "timeframe_horizon_groups": int(data.groupby(["timeframe_minutes", "horizon_minutes"]).ngroups),
            "latest_fold_comparison_rows": int(len(available)),
            "rows_below_minimum_history_folds": insufficient,
            "rows_without_latest_fold_regime_model_data": missing_latest,
            "minimum_historical_folds_required": min_history_folds,
            "latest_fold_is_maximum_numeric_fold_within_each_timeframe_horizon": True,
            "historical_reference": "median of earlier chronological folds",
            "research_only": True,
            "no_live_execution": True,
        }
        status = "REGIME_GENERALIZATION_COMPLETED" if insufficient == 0 and missing_latest == 0 else "REGIME_GENERALIZATION_LIMITED_DATA"
        message = (
            "Latest chronological fold compared with prior folds by regime and model. "
            "A positive gap means the latest fold exceeded the historical median; "
            "a negative gap means it was lower."
        )
        return {
            "status": status,
            "message": message,
            "generalization_summary": summary,
            "latest_fold_comparison": summary.copy(),
            "regime_coverage": coverage,
            "quality": quality,
        }
    except Exception as exc:
        return _empty("REGIME_GENERALIZATION_FAILED", str(exc), {"error": str(exc), "research_only": True})
      
