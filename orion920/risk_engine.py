"""Capital-aware position risk calculations for ORION-920.

Calculations are estimates for manual review; lot size and actual fill/slippage
must be confirmed before placing any order.
"""
from __future__ import annotations

import math


def calculate_position_risk(
    capital: float,
    risk_percent: float,
    entry_price: float,
    stop_price: float,
    lot_size: int | None = None,
) -> dict:
    values = (capital, risk_percent, entry_price, stop_price)
    if any(not math.isfinite(float(v)) for v in values):
        raise ValueError("Risk inputs must be finite numbers.")
    if capital <= 0 or not 0 < risk_percent <= 5:
        raise ValueError("Capital must be positive and risk_percent must be in (0, 5].")
    if entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        raise ValueError("Require positive prices and stop_price below entry_price.")
    if lot_size is not None and int(lot_size) <= 0:
        raise ValueError("lot_size must be a positive integer.")
    budget = float(capital) * float(risk_percent) / 100.0
    per_unit = float(entry_price) - float(stop_price)
    max_units = int(budget // per_unit)
    lots = int(max_units // int(lot_size)) if lot_size else None
    quantity = lots * int(lot_size) if lots is not None else None
    return {
        "risk_budget": round(budget, 2),
        "risk_per_unit": round(per_unit, 2),
        "max_units_before_lot_rounding": max_units,
        "lot_size": int(lot_size) if lot_size else None,
        "max_lots": lots,
        "max_quantity": quantity,
        "estimated_risk_at_max_quantity": round(quantity * per_unit, 2) if quantity else None,
        "capital_at_risk_pct": round((quantity * per_unit / capital) * 100, 3) if quantity else None,
    }
