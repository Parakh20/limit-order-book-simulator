"""Tests for core.order.Order."""

from decimal import Decimal

import pytest

from core.order import Order


def test_create_assigns_uuid_and_timestamp():
    # Arrange / Act
    order = Order.create("bid", "limit", quantity="2", price="100", trader_id="t1")

    # Assert
    assert len(order.order_id) == 32  # uuid4 hex
    assert order.timestamp > 0
    assert order.side == "bid"
    assert order.status == "open"
    assert order.trader_id == "t1"


def test_remaining_property():
    order = Order.create("ask", "limit", quantity="5", price="10")
    order.filled_qty = Decimal("2")
    assert order.remaining == Decimal("3")


def test_price_and_quantity_coerced_to_decimal():
    order = Order.create("bid", "limit", quantity=3, price=99.5)
    assert isinstance(order.price, Decimal)
    assert isinstance(order.quantity, Decimal)
    assert order.price == Decimal("99.5")


def test_invalid_side_raises():
    with pytest.raises(ValueError, match="side must be"):
        Order.create("buy", "limit", quantity="1", price="1")


def test_invalid_order_type_raises():
    with pytest.raises(ValueError, match="order_type must be"):
        Order.create("bid", "stop", quantity="1", price="1")


def test_non_positive_quantity_raises():
    with pytest.raises(ValueError, match="quantity must be > 0"):
        Order.create("bid", "limit", quantity="0", price="1")


def test_is_active_transitions():
    order = Order.create("bid", "limit", quantity="1", price="1")
    assert order.is_active
    order.status = "filled"
    assert not order.is_active
    order.status = "cancelled"
    assert not order.is_active
