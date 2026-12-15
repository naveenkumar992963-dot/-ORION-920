"""ORION-920 Phase 3.9: Paired-fold statistical significance and uncertainty.

Uses paired BASELINE vs CLASS_WEIGHTED fold metrics. Bootstrap intervals and
an exact two-sided sign test describe fold-level evidence only; folds are not
necessarily independent and this is not proof of a tradable edge.
"""
import math
import numpy as np
import pandas as pd

METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
REQUIRED = {
    "timeframe_minutes", "horizon_minutes", "model", "market_regime",
    "fold", "observations", *METRICS,
}


def _sign_test_pvalue(differences):
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    non_ties = values[values != 0]
    n = len(non_ties)
    if n == 0:
        return 1.0
    wins = int((non_ties > 0).sum())
    tail = sum(math.comb(n, k) for k in range(min(wins, n - wins) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def analyze_statistical_significance(regime_validation, min_paired_folds=5,
                                     bootstrap_samples=2000, random_seed=920):
    """Compare paired model fold metrics and estimate descriptive uncertainty."""
    empty = pd.DataFrame()
    base = {"status": "STATISTICAL_ANALYSIS_FAILED", "message": "", 
            "summary": empty, "fold_comparison": empty, "quality": {}}
    if not isinstance(regime_validation, dict):
        base["message"] = "Regime validation result is missing or invalid."
        return base
    if "FAILED" in str(regime_validation.get("status", "")).upper():
        base["message"] = "Upstream regime validation failed; significance analysis skipped."
        return base
    folds = regime_validation.get("fold_metrics")
    if not isinstance(folds, pd.DataFrame) or folds.empty:
        base["status"] = "STATISTICAL_ANALYSIS_LIMITED_DATA"
        base["message"] = "No fold-level regime metrics are available."
        return base
    missing = REQUIRED - set(folds.columns)
    if missing:
        base["message"] = "Missing required columns: " + ", ".join(sorted(missing))
        return base

    data = folds.copy()
    data = data[data["model"].astype(str).isin(["BASELINE", "CLASS_WEIGHTED"])].copy()
    for col in ["observations", *METRICS]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["timeframe_minutes", "horizon_minutes", "market_regime", "fold", "model"])
    keys = ["timeframe_minutes", "horizon_minutes", "market_regime", "fold"]
    value_cols = ["observations", *METRICS]
    # Keep one row per model/fold only when unambiguous.
    data = data.groupby(keys + ["model"], as_index=False)[value_cols].mean()
    wide = data.pivot(index=keys, columns="model", values=value_cols)
    rows = []
    for idx, row in wide.iterrows():
        item = dict(zip(keys, idx if isinstance(idx, tuple) else (idx,)))
        for metric in value_cols:
            for model in ("BASELINE", "CLASS_WEIGHTED"):
                try:
                    item[f"{model.lower()}_{metric}"] = row[(metric, model)]
                except (KeyError, TypeError):
                    item[f"{model.lower()}_{metric}"] = np.nan
        rows.append(item)
    paired = pd.DataFrame(rows)
    if paired.empty or not {"baseline_accuracy", "class_weighted_accuracy"}.issubset(paired.columns):
        base["status"] = "STATISTICAL_ANALYSIS_LIMITED_DATA"
        base["message"] = "No paired BASELINE and CLASS_WEIGHTED folds were found."
        return base
    paired["sample_counts_match"] = np.isclose(
        paired["baseline_observations"], paired["class_weighted_observations"], equal_nan=False
    )
    for metric in METRICS:
        paired[f"{metric}_difference"] = paired[f"class_weighted_{metric}"] - paired[f"baseline_{metric}"]

    rng = np.random.default_rng(random_seed)
    summary_rows = []
    group_cols = ["timeframe_minutes", "horizon_minutes", "market_regime"]
    for group_key, group in paired.groupby(group_cols, dropna=False):
        record = dict(zip(group_cols, group_key if isinstance(group_key, tuple) else (group_key,)))
        for metric in METRICS:
            vals = group[f"{metric}_difference"].dropna().to_numpy(dtype=float)
            n = len(vals)
            record[f"{metric}_paired_folds"] = n
            record[f"{metric}_mean_difference"] = float(np.mean(vals)) if n else np.nan
            record[f"{metric}_median_difference"] = float(np.median(vals)) if n else np.nan
            record[f"{metric}_sign_test_pvalue"] = _sign_test_pvalue(vals) if n else np.nan
            if n >= min_paired_folds:
                samples = rng.choice(vals, size=(bootstrap_samples, n), replace=True).mean(axis=1)
                low, high = np.quantile(samples, [0.025, 0.975])
                record[f"{metric}_bootstrap_ci_95_low"] = float(low)
                record[f"{metric}_bootstrap_ci_95_high"] = float(high)
                record[f"{metric}_inference_status"] = "ESTIMATED_WITH_MINIMUM_FOLDS"
            else:
                record[f"{metric}_bootstrap_ci_95_low"] = np.nan
                record[f"{metric}_bootstrap_ci_95_high"] = np.nan
                record[f"{metric}_inference_status"] = "INSUFFICIENT_PAIRED_FOLDS"
        record["paired_folds"] = int(len(group))
        record["sample_counts_match_folds"] = int(group["sample_counts_match"].sum())
        summary_rows.append(record)
    summary = pd.DataFrame(summary_rows)
    sufficient = any((summary[f"{m}_paired_folds"] >= min_paired_folds).any() for m in METRICS)
    status = "STATISTICAL_ANALYSIS_COMPLETED" if sufficient else "STATISTICAL_ANALYSIS_LIMITED_DATA"
    message = ("Paired-fold uncertainty estimates generated where minimum fold counts were met."
               if sufficient else "Paired folds exist, but none meet the minimum count for bootstrap intervals.")
    quality = {
        "input_fold_rows": int(len(folds)),
        "paired_fold_rows": int(len(paired)),
        "groups": int(len(summary)),
        "minimum_paired_folds_for_interval": int(min_paired_folds),
        "bootstrap_samples": int(bootstrap_samples),
        "sample_count_match_folds": int(paired["sample_counts_match"].sum()),
        "sample_count_mismatch_folds": int((~paired["sample_counts_match"]).sum()),
        "p_values_are_descriptive_not_confirmatory": True,
        "fold_independence_assumed_by_simple_bootstrap": False,
        "research_only": True,
        "trading_readiness_certified": False,
    }
    return {"status": status, "message": message, "summary": summary,
            "fold_comparison": paired, "quality": quality}
                                       
