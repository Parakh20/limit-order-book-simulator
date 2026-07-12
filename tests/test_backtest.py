"""Tests for the backtest engine and metrics module."""
from __future__ import annotations

import pytest
from decimal import Decimal

from core.order import Order
from data.generator import OrderEvent
from strategies.random_strategy import RandomStrategy
from strategies.market_maker import AvellanedaStoikov
from backtest.engine import BacktestEngine, run_backtest
from backtest.metrics import compute_metrics, EquitySnapshot, FillRecord


# ------------------------------------------------------------------ #
# Equity snapshot helpers                                            #
# ------------------------------------------------------------------ #
def _make_snapshots(n: int = 20, start_equity: float = 100_000.0) -> list[EquitySnapshot]:
    return [
        EquitySnapshot(
            timestamp=float(i * 1000),
            cash=Decimal(str(start_equity - i * 10)),
            inventory=Decimal("0"),
            mid_price=Decimal("100"),
            total_equity=Decimal(str(start_equity - i * 10 + i * 10)),
        )
        for i in range(n)
    ]


def _flat_snapshots(n: int = 20, equity: float = 100_000.0) -> list[EquitySnapshot]:
    return [
        EquitySnapshot(
            timestamp=float(i * 1000),
            cash=Decimal(str(equity)),
            inventory=Decimal("0"),
            mid_price=Decimal("100"),
            total_equity=Decimal(str(equity)),
        )
        for i in range(n)
    ]


# ------------------------------------------------------------------ #
# Metrics                                                            #
# ------------------------------------------------------------------ #
def test_compute_metrics_no_fills():
    snapshots = _flat_snapshots()
    fills: list[FillRecord] = []
    metrics = compute_metrics(
        "test", snapshots, fills, n_submitted=0, n_cancelled=0,
        spread_captured=Decimal("0"),
    )
    assert metrics.n_fills == 0
    assert metrics.pnl_pct == pytest.approx(0.0, abs=0.01)


def test_compute_metrics_positive_pnl():
    snapshots = [
        EquitySnapshot(0.0, Decimal("100_000"), Decimal("0"), Decimal("100"), Decimal("100_000")),
        EquitySnapshot(1000.0, Decimal("101_000"), Decimal("0"), Decimal("100"), Decimal("101_000")),
    ]
    metrics = compute_metrics(
        "test", snapshots, [], n_submitted=10, n_cancelled=2,
        spread_captured=Decimal("500"),
    )
    assert float(metrics.total_pnl) == pytest.approx(1000.0)
    assert metrics.pnl_pct == pytest.approx(1.0)


def test_compute_metrics_fill_rate():
    snapshots = _flat_snapshots()
    fills = [
        FillRecord(0.0, "o1", "bid", Decimal("100"), Decimal("1"), Decimal("0"))
    ]
    metrics = compute_metrics(
        "test", snapshots, fills, n_submitted=10, n_cancelled=0,
        spread_captured=Decimal("0"),
    )
    assert metrics.fill_rate_pct == pytest.approx(10.0)


def test_compute_metrics_max_drawdown():
    # Equity goes up then down
    equities = [100_000, 105_000, 103_000, 98_000, 101_000]
    snapshots = [
        EquitySnapshot(float(i * 1000), Decimal(str(e)), Decimal("0"),
                       Decimal("100"), Decimal(str(e)))
        for i, e in enumerate(equities)
    ]
    metrics = compute_metrics(
        "test", snapshots, [], n_submitted=0, n_cancelled=0,
        spread_captured=Decimal("0"),
    )
    # Peak = 105_000, trough = 98_000 → drawdown = 7000/105000 ≈ 6.67%
    assert metrics.max_drawdown_pct == pytest.approx(6.67, rel=0.05)


def test_compute_metrics_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        compute_metrics("test", [], [], 0, 0, Decimal("0"))


# ------------------------------------------------------------------ #
# Backtest engine                                                    #
# ------------------------------------------------------------------ #
def _make_events(n: int = 50, base_price: float = 100.0) -> list[OrderEvent]:
    """Alternate limit bids and asks around a fixed price."""
    events = []
    for i in range(n):
        side = "bid" if i % 2 == 0 else "ask"
        offset = 0.5 if side == "bid" else -0.5
        events.append(
            OrderEvent(
                timestamp=float(i * 1000),
                side=side,
                order_type="limit",
                price=Decimal(str(base_price + offset)),
                quantity=Decimal("0.01"),
                trader_id="market",
            )
        )
    return events


def test_backtest_returns_result():
    strategy = RandomStrategy(trader_id="rand", seed=0, initial_cash=Decimal("100_000"))
    events = _make_events(30)
    result = run_backtest(strategy, events, step_interval_ms=500.0)
    assert result is not None
    assert result.n_steps == 30
    assert len(result.equity_curve) > 0


def test_backtest_equity_curve_not_empty():
    strategy = RandomStrategy(trader_id="rand", seed=1, initial_cash=Decimal("100_000"))
    events = _make_events(50)
    result = run_backtest(strategy, events)
    assert len(result.equity_curve) >= 1


def test_backtest_empty_events():
    strategy = RandomStrategy(trader_id="rand", seed=0, initial_cash=Decimal("100_000"))
    result = run_backtest(strategy, [])
    assert result.n_steps == 0


def test_backtest_metrics_accessible():
    strategy = RandomStrategy(trader_id="rand", seed=2, initial_cash=Decimal("50_000"))
    events = _make_events(100)
    result = run_backtest(strategy, events, step_interval_ms=100.0)
    m = result.metrics
    assert m.strategy_name == "rand"
    assert isinstance(m.sharpe_ratio, float)
    assert isinstance(m.max_drawdown_pct, float)


def test_backtest_avellaneda_stoikov():
    strategy = AvellanedaStoikov(
        trader_id="as_test",
        gamma=0.1, kappa=1.5,
        order_qty=Decimal("0.01"),
        session_duration_ms=50_000.0,
        tick_size=Decimal("0.50"),
        initial_cash=Decimal("100_000"),
    )
    events = _make_events(50, base_price=100.0)
    result = run_backtest(strategy, events, step_interval_ms=1000.0)
    assert result is not None
    assert result.n_steps == 50
