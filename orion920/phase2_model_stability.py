
from __future__ import annotations

import numpy as np
import pandas as pd


def analyze_model_stability(improvement_result):
    """
    Analyze fold-wise stability of baseline and
    class-weighted models.

    Research only. Does not generate trading signals.
    """

    empty = {
        "status": "No fold data available.",
        "stability": pd.DataFrame(),
        "comparison": pd.DataFrame(),
        "best_model": pd.DataFrame(),
    }

    if not isinstance(improvement_result, dict):
        return empty

    folds = improvement_result.get("fold_details")

    if folds is None or folds.empty:
        return empty

    required = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    missing = [
        col for col in required
        if col not in folds.columns
    ]

    if missing:
        empty["status"] = (
            f"Missing fold columns: {missing}"
        )
        return empty

    data = folds.copy()

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    for col in metric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=[
            "timeframe_minutes",
            "horizon_minutes",
            "model",
            *metric_columns,
        ]
    )

    if data.empty:
        return empty

    stability_rows = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in data.groupby(group_columns):

        row = {
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "model": keys[2],
            "fold_count": len(group),
        }

        for metric in metric_columns:
            values = group[metric].astype(float)

            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=0)
            row[f"{metric}_min"] = values.min()
            row[f"{metric}_max"] = values.max()

        balanced = group["balanced_accuracy"]

        row["folds_above_50_balanced_accuracy"] = int(
            (balanced > 0.50).sum()
        )

        row["folds_at_or_above_50_balanced_accuracy"] = int(
            (balanced >= 0.50).sum()
        )

        row["balanced_accuracy_consistency"] = (
            (balanced >= 0.50).mean()
        )

        stability_rows.append(row)

    stability = pd.DataFrame(stability_rows)

    comparison_rows = []

    for keys, group in stability.groupby(
        ["timeframe_minutes", "horizon_minutes"]
    ):

        baseline = group[
            group["model"] == "BASELINE"
        ]

        weighted = group[
            group["model"] == "CLASS_WEIGHTED"
        ]

        if baseline.empty or weighted.empty:
            continue

        base = baseline.iloc[0]
        improved = weighted.iloc[0]

        comparison_rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "baseline_balanced_accuracy_mean":
                base["balanced_accuracy_mean"],
            "weighted_balanced_accuracy_mean":
                improved["balanced_accuracy_mean"],
            "balanced_accuracy_difference":
                improved["balanced_accuracy_mean"]
                - base["balanced_accuracy_mean"],
            "baseline_macro_f1_mean":
                base["macro_f1_mean"],
            "weighted_macro_f1_mean":
                improved["macro_f1_mean"],
            "macro_f1_difference":
                improved["macro_f1_mean"]
                - base["macro_f1_mean"],
            "baseline_balanced_accuracy_std":
                base["balanced_accuracy_std"],
            "weighted_balanced_accuracy_std":
                improved["balanced_accuracy_std"],
        })

    comparison = pd.DataFrame(comparison_rows)

    best_rows = []

    for keys, group in stability.groupby(
        ["timeframe_minutes", "horizon_minutes"]
    ):

        ranked = group.sort_values(
            by=[
                "balanced_accuracy_mean",
                "macro_f1_mean",
                "balanced_accuracy_std",
            ],
            ascending=[False, False, True],
        )

        winner = ranked.iloc[0]

        best_rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "selected_model": winner["model"],
            "balanced_accuracy_mean":
                winner["balanced_accuracy_mean"],
            "macro_f1_mean": winner["macro_f1_mean"],
            "balanced_accuracy_std":
                winner["balanced_accuracy_std"],
            "fold_count": winner["fold_count"],
            "selection_note":
                "Research ranking only; not a trading recommendation.",
        })

    best_model = pd.DataFrame(best_rows)

    return {
        "status": "Model stability analysis completed.",
        "stability": stability,
        "comparison": comparison,
        "best_model": best_model,
    }
  
