"""Tests for core.trade."""

from decimal import Decimal

import pytest

from core.trade import Trade, TradeLog


def _trade(price="100", qty="1", side="bid"):
    return Trade.create(
        timestamp=1.0,
        price=Decimal(price),
        quantity=Decimal(qty),
        aggressor_side=side,
        maker_order_id="m",
        taker_order_id="t",
    )


def test_trade_create_assigns_id_and_notional():
    trade = _trade(price="100", qty="2")
    assert len(trade.trade_id) == 32
    assert trade.notional == Decimal("200")


def test_invalid_aggressor_side_raises():
    with pytest.raises(ValueError, match="aggressor_side"):
        _trade(side="buy")


def test_tradelog_add_and_len():
    log = TradeLog()
    assert len(log) == 0
    log.add(_trade())
    log.extend([_trade(), _trade()])
    assert len(log) == 3
    assert list(log)  # iterable


def test_tradelog_to_dataframe_has_float_columns():
    log = TradeLog()
    log.add(_trade(price="100.5", qty="1.5"))
    df = log.to_dataframe()
    assert list(df.columns) == [
        "trade_id",
        "timestamp",
        "price",
        "quantity",
        "aggressor_side",
        "maker_order_id",
        "taker_order_id",
    ]
    assert df.loc[0, "price"] == 100.5
    assert isinstance(df.loc[0, "price"], float)
