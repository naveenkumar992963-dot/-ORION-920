"""
ORION-920
Phase 3.5: Regime-wise Model Stability & Robustness Analysis

Research-only analysis of BASELINE vs CLASS_WEIGHTED performance
across market regimes and walk-forward folds.
Consumes the output of analyze_regime_performance().
"""

import numpy as np
import pandas as pd

METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]
MODELS = ["BASELINE", "CLASS_WEIGHTED"]


def _empty_result(status, message, quality=None):
    return {
        "status": status,
        "message": message,
        "summary": pd.DataFrame(),
        "fold_comparison": pd.DataFrame(),
        "stability": pd.DataFrame(),
        "quality": quality or {},
    }


def _validate_fold_metrics(regime_validation):
    if not isinstance(regime_validation, dict):
        raise ValueError("Regime validation result must be a dictionary.")

    if regime_validation.get("status") != "REGIME_VALIDATION_COMPLETED":
        raise ValueError(
            "Phase 3.4 regime validation is not completed: "
            + str(regime_validation.get("message", "unknown status"))
        )

    folds = regime_validation.get("fold_metrics")
    if folds is None or folds.empty:
        raise ValueError("No regime-wise fold metrics are available.")

    required = [
        "timeframe_minutes", "horizon_minutes", "model",
        "market_regime", "fold", "observations", *METRICS,
    ]
    missing = [column for column in required if column not in folds.columns]
    if missing:
        raise ValueError(f"Fold metric columns missing: {missing}")

    data = folds[required].copy()
    for column in ["timeframe_minutes", "horizon_minutes", "fold", "observations", *METRICS]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["model"] = data["model"].astype(str).str.upper()
    data["market_regime"] = data["market_regime"].astype(str).str.upper()
    data = data.dropna(subset=[
        "timeframe_minutes", "horizon_minutes", "fold", "observations"
    ])
    data = data[data["model"].isin(MODELS) & (data["observations"] > 0)]
    data = data.replace([np.inf, -np.inf], np.nan)
    return data


def _compare_paired_folds(data):
    keys = ["timeframe_minutes", "horizon_minutes", "market_regime", "fold"]
    value_columns = ["observations", *METRICS]
    wide = data.pivot_table(
        index=keys,
        columns="model",
        values=value_columns,
        aggfunc="first",
    )

    rows = []
    for index, values in wide.iterrows():
        row = dict(zip(keys, index))
        baseline_n = values.get(("observations", "BASELINE"), np.nan)
        weighted_n = values.get(("observations", "CLASS_WEIGHTED"), np.nan)
        row["baseline_observations"] = baseline_n
        row["class_weighted_observations"] = weighted_n
        row["paired_sample_counts_match"] = bool(
            pd.notna(baseline_n) and pd.notna(weighted_n)
            and int(baseline_n) == int(weighted_n)
        )
        row["paired_models_available"] = bool(
            pd.notna(baseline_n) and pd.notna(weighted_n)
        )
        for metric in METRICS:
            base = values.get((metric, "BASELINE"), np.nan)
            weighted = values.get((metric, "CLASS_WEIGHTED"), np.nan)
            row[f"baseline_{metric}"] = base
            row[f"class_weighted_{metric}"] = weighted
            row[f"{metric}_difference"] = (
                weighted - base
                if pd.notna(weighted) and pd.notna(base)
                else np.nan
            )
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(keys).reset_index(drop=True)


def _build_stability_tables(paired):
    if paired.empty:
        return pd.DataFrame(), pd.DataFrame()

    group_keys = ["timeframe_minutes", "horizon_minutes", "market_regime"]
    summary_rows = []
    stability_rows = []

    for keys, group in paired.groupby(group_keys, dropna=False):
        base = dict(zip(group_keys, keys))
        complete = group[group["paired_models_available"]].copy()
        matched_counts = complete["paired_sample_counts_match"]
        summary = {**base,
            "folds_observed": int(len(group)),
            "paired_folds": int(len(complete)),
            "sample_count_matching_folds": int(matched_counts.sum()),
        }
        for metric in METRICS:
            delta = pd.to_numeric(complete[f"{metric}_difference"], errors="coerce").dropna()
            wins = int((delta > 0).sum())
            losses = int((delta < 0).sum())
            ties = int((delta == 0).sum())
            summary.update({
                f"{metric}_mean_difference": float(delta.mean()) if len(delta) else np.nan,
                f"{metric}_median_difference": float(delta.median()) if len(delta) else np.nan,
                f"{metric}_weighted_wins": wins,
                f"{metric}_baseline_wins": losses,
                f"{metric}_ties": ties,
                f"{metric}_weighted_win_rate_pct": (
                    wins / len(delta) * 100 if len(delta) else np.nan
                ),
            })
        summary_rows.append(summary)

        for metric in METRICS:
            delta = pd.to_numeric(complete[f"{metric}_difference"], errors="coerce").dropna()
            stability_rows.append({
                **base,
                "metric": metric,
                "paired_folds": int(len(delta)),
                "mean_difference": float(delta.mean()) if len(delta) else np.nan,
                "median_difference": float(delta.median()) if len(delta) else np.nan,
                "std_difference": float(delta.std(ddof=1)) if len(delta) > 1 else np.nan,
                "positive_folds": int((delta > 0).sum()),
                "negative_folds": int((delta < 0).sum()),
                "tie_folds": int((delta == 0).sum()),
                "direction_consistency_pct": (
                    max((delta > 0).sum(), (delta < 0).sum()) / len(delta) * 100
                    if len(delta) else np.nan
                ),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(stability_rows)


def analyze_regime_stability(regime_validation, min_paired_folds=2):
    """Analyze paired fold-level model differences within each regime."""
    try:
        if not isinstance(min_paired_folds, int) or min_paired_folds < 1:
            raise ValueError("min_paired_folds must be a positive integer.")

        data = _validate_fold_metrics(regime_validation)
        paired = _compare_paired_folds(data)
        summary, stability = _build_stability_tables(paired)

        if paired.empty:
            return _empty_result(
                "REGIME_STABILITY_INSUFFICIENT_DATA",
                "No paired BASELINE and CLASS_WEIGHTED fold comparisons were available.",
                {"input_fold_rows": int(len(data)), "paired_folds": 0, "research_only": True},
            )

        insufficient = int((summary["paired_folds"] < min_paired_folds).sum())
        quality = {
            "input_fold_rows": int(len(data)),
            "comparison_groups": int(len(summary)),
            "paired_fold_rows": int(paired["paired_models_available"].sum()),
            "groups_below_minimum_paired_folds": insufficient,
            "minimum_paired_folds_for_interpretation": min_paired_folds,
            "sample_count_mismatch_rows": int(
                (paired["paired_models_available"] & ~paired["paired_sample_counts_match"]).sum()
            ),
            "metrics": METRICS,
            "research_only": True,
            "no_future_data_or_live_execution": True,
        }

        status = (
            "REGIME_STABILITY_COMPLETED"
            if len(summary) and insufficient == 0
            else "REGIME_STABILITY_LIMITED_DATA"
        )
        message = (
            "Paired fold-level regime stability analysis completed. "
            "Interpret results cautiously; fold counts and sample sizes are shown."
        )
        return {
            "status": status,
            "message": message,
            "summary": summary,
            "fold_comparison": paired,
            "stability": stability,
            "quality": quality,
        }

    except Exception as exc:
        return _empty_result(
            "REGIME_STABILITY_FAILED",
            str(exc),
            {"error": str(exc), "research_only": True},
             )
      
