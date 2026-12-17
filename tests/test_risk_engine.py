import pytest

from orion920.risk_engine import calculate_position_risk


def test_risk_budget_and_lot_rounding():
    result = calculate_position_risk(32000, 2, 120, 108, lot_size=25)
    assert result["risk_budget"] == 640
    assert result["risk_per_unit"] == 12
    assert result["max_units_before_lot_rounding"] == 53
    assert result["max_lots"] == 2
    assert result["max_quantity"] == 50
    assert result["estimated_risk_at_max_quantity"] == 600


def test_rejects_stop_above_entry():
    with pytest.raises(ValueError):
        calculate_position_risk(32000, 2, 100, 101)
