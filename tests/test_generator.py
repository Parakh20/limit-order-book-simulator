"""Tests for the synthetic data generator."""
from __future__ import annotations

import pytest
from decimal import Decimal

from data.generator import (
    GBMParams,
    MarketParams,
    OrderEvent,
    generate_default_stream,
    generate_tick_stream,
    _round_to_tick,
    _gbm_path,
)


def test_gbm_path_length():
    params = GBMParams(s0=100.0, seed=0)
    path = _gbm_path(params, 100)
    assert len(path) == 101  # n_steps + 1


def test_gbm_path_positive():
    params = GBMParams(s0=50_000.0, seed=42)
    path = _gbm_path(params, 500)
    assert all(p > 0 for p in path)


def test_round_to_tick_half():
    result = _round_to_tick(100.49, 0.5)
    assert result == Decimal("100.5")


def test_round_to_tick_cent():
    result = _round_to_tick(1.234, 0.01)
    assert result == Decimal("1.23")


def test_generate_tick_stream_returns_events():
    gbm = GBMParams(s0=100.0, seed=0)
    market = MarketParams(order_rate_per_second=5.0, tick_size=0.01)
    events = generate_tick_stream(gbm, market, duration_seconds=10.0)
    assert len(events) > 0


def test_events_sorted_by_timestamp():
    events = generate_default_stream(duration_seconds=60.0, seed=7)
    timestamps = [e.timestamp for e in events]
    assert timestamps == sorted(timestamps)


def test_events_have_valid_sides():
    events = generate_default_stream(duration_seconds=30.0, seed=1)
    for e in events:
        assert e.side in ("bid", "ask")


def test_events_have_valid_order_types():
    events = generate_default_stream(duration_seconds=30.0, seed=2)
    for e in events:
        assert e.order_type in ("limit", "market")


def test_market_orders_have_no_price():
    events = generate_default_stream(duration_seconds=60.0, seed=3)
    market_events = [e for e in events if e.order_type == "market"]
    for e in market_events:
        assert e.price is None


def test_limit_orders_have_positive_price():
    events = generate_default_stream(duration_seconds=60.0, seed=4)
    limit_events = [e for e in events if e.order_type == "limit"]
    for e in limit_events:
        assert e.price is not None and e.price > 0


def test_event_quantities_positive():
    events = generate_default_stream(duration_seconds=30.0, seed=5)
    for e in events:
        assert e.quantity > 0


def test_seeded_reproducibility():
    e1 = generate_default_stream(duration_seconds=60.0, seed=99)
    e2 = generate_default_stream(duration_seconds=60.0, seed=99)
    assert len(e1) == len(e2)
    for a, b in zip(e1[:10], e2[:10]):
        assert a.side == b.side
        assert a.order_type == b.order_type
        assert a.quantity == b.quantity
