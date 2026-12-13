
from __future__ import annotations

import numpy as np
import pandas as pd


def analyze_model_stability(improvement_result):
    """
    Analyze fold-wise model stability and audit
    baseline vs class-weighted model comparisons.

    Research only. Does not generate trading signals.
    """

    empty = {
        "status": "No fold data available.",
        "stability": pd.DataFrame(),
        "comparison": pd.DataFrame(),
        "best_model": pd.DataFrame(),
        "fold_audit": pd.DataFrame(),
    }

    if not isinstance(improvement_result, dict):
        return empty

    folds = improvement_result.get("fold_details")

    if (
        folds is None
        or not isinstance(folds, pd.DataFrame)
        or folds.empty
    ):
        return empty

    required = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "train_samples",
        "test_samples",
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

    numeric_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "train_samples",
        "test_samples",
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

    data["model"] = (
        data["model"].astype(str).str.strip()
    )

    data = data.dropna(
        subset=[
            *numeric_columns,
            "model",
        ]
    )

    data = data[
        data["model"].isin(
            ["BASELINE", "CLASS_WEIGHTED"]
        )
    ].copy()

    if data.empty:
        empty["status"] = (
            "No valid baseline or class-weighted fold rows."
        )
        return empty

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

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
            "fold_count": group["fold"].nunique(),
            "total_train_samples": int(
                group["train_samples"].sum()
            ),
            "total_test_samples": int(
                group["test_samples"].sum()
            ),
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

    # ------------------------------------------
    # BASELINE VS CLASS-WEIGHTED SUMMARY
    # ------------------------------------------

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

    # ------------------------------------------
    # EXPLORATORY MODEL RANKING
    # ------------------------------------------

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

    # ------------------------------------------
    # PHASE 2.8 · FOLD-LEVEL AUDIT
    # ------------------------------------------

    fold_keys = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]

    baseline = data[
        data["model"] == "BASELINE"
    ].copy()

    weighted = data[
        data["model"] == "CLASS_WEIGHTED"
    ].copy()

    baseline = baseline[
        fold_keys
        + [
            "train_sessions",
            "test_sessions",
            "train_samples",
            "test_samples",
            "observations",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]
    ].rename(columns={
        "train_sessions": "baseline_train_sessions",
        "test_sessions": "baseline_test_sessions",
        "train_samples": "baseline_train_samples",
        "test_samples": "baseline_test_samples",
        "observations": "baseline_observations",
        "accuracy": "baseline_accuracy",
        "balanced_accuracy": "baseline_balanced_accuracy",
        "macro_f1": "baseline_macro_f1",
    })

    weighted = weighted[
        fold_keys
        + [
            "train_sessions",
            "test_sessions",
            "train_samples",
            "test_samples",
            "observations",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]
    ].rename(columns={
        "train_sessions": "weighted_train_sessions",
        "test_sessions": "weighted_test_sessions",
        "train_samples": "weighted_train_samples",
        "test_samples": "weighted_test_samples",
        "observations": "weighted_observations",
        "accuracy": "weighted_accuracy",
        "balanced_accuracy": "weighted_balanced_accuracy",
        "macro_f1": "weighted_macro_f1",
    })

    fold_audit = baseline.merge(
        weighted,
        on=fold_keys,
        how="outer",
        indicator=True,
    )

    fold_audit["both_models_present"] = (
        fold_audit["_merge"] == "both"
    )

    fold_audit["sample_counts_match"] = (
        fold_audit["baseline_train_samples"].eq(
            fold_audit["weighted_train_samples"]
        )
        &
        fold_audit["baseline_test_samples"].eq(
            fold_audit["weighted_test_samples"]
        )
    )

    fold_audit["balanced_accuracy_difference"] = (
        fold_audit["weighted_balanced_accuracy"]
        - fold_audit["baseline_balanced_accuracy"]
    )

    fold_audit["accuracy_difference"] = (
        fold_audit["weighted_accuracy"]
        - fold_audit["baseline_accuracy"]
    )

    fold_audit["macro_f1_difference"] = (
        fold_audit["weighted_macro_f1"]
        - fold_audit["baseline_macro_f1"]
    )

    fold_audit["observations_match"] = (
        fold_audit["baseline_observations"].eq(
            fold_audit["weighted_observations"]
        )
    )

    fold_audit = fold_audit.drop(
        columns=["_merge"]
    )

    fold_audit = fold_audit.sort_values(
        by=fold_keys
    ).reset_index(drop=True)

    return {
        "status": "Model stability and fold audit completed.",
        "stability": stability,
        "comparison": comparison,
        "best_model": best_model,
        "fold_audit": fold_audit,
    }
    
