import pytest

from orion920.trade_lock import evaluate_exit


@pytest.fixture
def trade():
    return {"stop_price": 90.0, "target1": 112.0}


def test_active_trade_waits_between_levels(trade):
    assert evaluate_exit(trade, 100.0, 2.0) is None


def test_stop_loss_closes_trade(trade):
    assert evaluate_exit(trade, 89.5, 1.0) == "STOP_LOSS"


def test_first_target_closes_trade(trade):
    assert evaluate_exit(trade, 112.0, 1.0) == "TARGET_1"


def test_stale_quote_never_closes_trade(trade):
    assert evaluate_exit(trade, 120.0, 16.0) is None
    assert evaluate_exit(trade, 80.0, 16.0) is None


def test_missing_quote_never_closes_trade(trade):
    assert evaluate_exit(trade, None, None) is None
