"""ORION-920 AQRM Phase 3.8: Integrated Research Reliability Assessment.

Consolidates the outputs of Phases 3.1-3.7 into an auditable status report.
This is a research-quality assessment only; it does not generate signals,
recommend trades, estimate profitability, or authorize live execution.
"""
import pandas as pd


def _status(result):
    if not isinstance(result, dict):
        return "MISSING", "Result object unavailable."
    status = str(result.get("status", "STATUS_UNAVAILABLE"))
    message = str(result.get("message", ""))
    return status, message


def _table_rows(result, key):
    if not isinstance(result, dict):
        return 0
    value = result.get(key)
    return int(len(value)) if isinstance(value, pd.DataFrame) else 0


def assess_research_reliability(
    phase3_audit,
    advanced_validation,
    calibration,
    regime_analysis,
    regime_validation,
    regime_stability,
    regime_generalization,
    regime_drift,
):
    """Build a consolidated, conservative status assessment from Phase 3.1-3.7."""
    inputs = [
        ("Phase 3.1 · Data Alignment Audit", phase3_audit, ["checks"], ["dataset"]),
        ("Phase 3.2 · Advanced Validation", advanced_validation,
         ["paired_comparison", "fold_metrics"], ["temporal_analysis", "uncertainty"]),
        ("Phase 3.3 · Probability Calibration", calibration,
         ["summary", "reliability", "class_reliability"], ["quality"]),
        ("Phase 3.4 · Market Regime Detection", regime_analysis,
         ["summary", "data"], ["quality"]),
        ("Phase 3.4 · Regime-wise Validation", regime_validation,
         ["summary", "fold_metrics", "class_metrics"], ["quality"]),
        ("Phase 3.5 · Regime Stability", regime_stability,
         ["summary", "fold_comparison", "stability"], ["quality"]),
        ("Phase 3.6 · Regime Generalization", regime_generalization,
         ["generalization_summary", "latest_fold_comparison", "regime_coverage"], ["quality"]),
        ("Phase 3.7 · Regime Drift", regime_drift,
         ["transition_summary", "transition_events", "fold_drift"], ["quality"]),
    ]
    rows = []
    completed = limited = failed = missing = 0
    total_output_rows = 0
    for name, result, primary_tables, secondary_tables in inputs:
        status, message = _status(result)
        normalized = status.upper()
        if result is None:
            category = "MISSING"
            missing += 1
        elif "FAILED" in normalized or normalized.endswith("ERROR"):
            category = "FAILED"
            failed += 1
        elif "LIMITED" in normalized or "INSUFFICIENT" in normalized:
            category = "LIMITED DATA"
            limited += 1
        elif "COMPLETED" in normalized or normalized in {"SUCCESS", "PASSED", "PASS"}:
            category = "COMPLETED"
            completed += 1
        else:
            category = "REVIEW STATUS"
            limited += 1
        counts = {}
        for key in primary_tables + secondary_tables:
            counts[key] = _table_rows(result, key)
        total_output_rows += sum(counts.values())
        rows.append({
            "research_component": name,
            "status": status,
            "assessment": category,
            "primary_output_rows": sum(counts[k] for k in primary_tables),
            "secondary_output_rows": sum(counts[k] for k in secondary_tables),
            "message": message,
        })

    table = pd.DataFrame(rows)
    # Conservative: a consolidated report is not a pass if any component is
    # missing, failed, or explicitly limited by its own validation logic.
    if failed or missing:
        overall = "RELIABILITY_REVIEW_REQUIRED"
    elif limited:
        overall = "RELIABILITY_LIMITED_DATA"
    else:
        overall = "RESEARCH_AUDITS_COMPLETED_NOT_TRADING_APPROVAL"

    quality = {
        "components_expected": len(inputs),
        "components_completed": completed,
        "components_limited_data_or_review": limited,
        "components_failed": failed,
        "components_missing": missing,
        "reported_output_rows_across_tables": int(total_output_rows),
        "assessment_rule": "Any missing or failed component requires review; any limited-data component prevents an unqualified completion status.",
        "research_only": True,
        "trading_readiness_certified": False,
        "live_signals_or_orders_enabled": False,
    }
    message = (
        "Phase 3.1-3.7 outputs consolidated. This assessment summarizes module statuses "
        "and available outputs; it does not independently revalidate source calculations, "
        "prove absence of leakage, establish profitability, or certify trading readiness."
    )
    return {
        "status": overall,
        "message": message,
        "component_assessment": table,
        "quality": quality,
    }
  
