"""Tests for the OrderBook matching engine (the hardest-tested module)."""

from decimal import Decimal

import pytest

from core.order import Order
from core.order_book import OrderBook


@pytest.fixture
def book():
    return OrderBook(debug=True)


def lim(side, qty, price, trader="t", ts=None):
    return Order.create(side, "limit", qty, price, trader, timestamp=ts)


def mkt(side, qty, trader="t", ts=None):
    return Order.create(side, "market", qty, "0", trader, timestamp=ts)


# --------------------------------------------------------------------------- #
# Resting & best prices                                                       #
# --------------------------------------------------------------------------- #
def test_no_cross_resting(book):
    book.add_limit_order(lim("bid", "1", "99"))
    book.add_limit_order(lim("ask", "1", "101"))
    assert book.best_bid == Decimal("99")
    assert book.best_ask == Decimal("101")
    assert book.spread == Decimal("2")
    assert book.mid_price == Decimal("100")


def test_empty_book_properties(book):
    assert book.best_bid is None
    assert book.best_ask is None
    assert book.mid_price is None
    assert book.spread is None


# --------------------------------------------------------------------------- #
# Single match / crossed limit                                                #
# --------------------------------------------------------------------------- #
def test_single_match_full_fill(book):
    book.add_limit_order(lim("ask", "1", "100", "maker"))
    trades = book.add_limit_order(lim("bid", "1", "100", "taker"))
    assert len(trades) == 1
    assert trades[0].price == Decimal("100")
    assert trades[0].quantity == Decimal("1")
    assert trades[0].aggressor_side == "bid"
    # both sides gone
    assert book.best_ask is None
    assert book.best_bid is None


def test_crossed_limit_immediate_match(book):
    book.add_limit_order(lim("ask", "1", "100", "maker"))
    # aggressive bid priced above the ask still trades at the MAKER price
    trades = book.add_limit_order(lim("bid", "1", "105", "taker"))
    assert len(trades) == 1
    assert trades[0].price == Decimal("100")  # maker price, not 105


def test_trade_executes_at_maker_price_for_ask_aggressor(book):
    book.add_limit_order(lim("bid", "1", "100", "maker"))
    trades = book.add_limit_order(lim("ask", "1", "95", "taker"))
    assert trades[0].price == Decimal("100")
    assert trades[0].aggressor_side == "ask"


# --------------------------------------------------------------------------- #
# Partial fill across multiple levels                                         #
# --------------------------------------------------------------------------- #
def test_partial_fill_across_multiple_levels(book):
    book.add_limit_order(lim("ask", "1", "100", "m1"))
    book.add_limit_order(lim("ask", "1", "101", "m2"))
    book.add_limit_order(lim("ask", "1", "102", "m3"))
    # Buy 2.5 up to 101 -> fills 100 (1) + 101 (1), leaves 0.5 resting as bid
    taker = lim("bid", "2.5", "101", "taker")
    trades = book.add_limit_order(taker)
    assert len(trades) == 2
    assert [t.price for t in trades] == [Decimal("100"), Decimal("101")]
    assert taker.remaining == Decimal("0.5")
    assert book.best_bid == Decimal("101")  # remainder rested
    assert book.best_ask == Decimal("102")  # only m3 left


def test_partial_fill_leaves_remainder_on_maker(book):
    book.add_limit_order(lim("ask", "5", "100", "maker"))
    taker = lim("bid", "2", "100", "taker")
    trades = book.add_limit_order(taker)
    assert len(trades) == 1
    assert trades[0].quantity == Decimal("2")
    # maker still resting with 3 remaining
    assert book.level_quantity("ask", Decimal("100")) == Decimal("3")
    assert book.best_ask == Decimal("100")


# --------------------------------------------------------------------------- #
# Market orders                                                               #
# --------------------------------------------------------------------------- #
def test_market_order_walks_book(book):
    book.add_limit_order(lim("ask", "1", "100", "m1"))
    book.add_limit_order(lim("ask", "1", "101", "m2"))
    book.add_limit_order(lim("ask", "1", "102", "m3"))
    trades = book.add_market_order(mkt("bid", "2.5"))
    assert len(trades) == 3  # 1@100, 1@101, 0.5@102
    assert trades[0].price == Decimal("100")
    assert trades[2].price == Decimal("102")
    assert trades[2].quantity == Decimal("0.5")
    assert book.best_ask == Decimal("102")  # 0.5 left at 102


def test_empty_book_market_order_zero_fills(book):
    order = mkt("bid", "5")
    trades = book.add_market_order(order)
    assert trades == []
    assert order.status == "partial"
    assert order.remaining == Decimal("5")


def test_market_order_partial_when_book_exhausted(book):
    book.add_limit_order(lim("ask", "1", "100", "m1"))
    order = mkt("bid", "3")
    trades = book.add_market_order(order)
    assert len(trades) == 1
    assert order.remaining == Decimal("2")
    assert order.status == "partial"
    assert book.best_ask is None  # never rests


# --------------------------------------------------------------------------- #
# Price & time priority                                                       #
# --------------------------------------------------------------------------- #
def test_price_priority_best_first(book):
    # asks at 102 then 100; a buy should hit 100 first
    book.add_limit_order(lim("ask", "1", "102", "m_hi"))
    book.add_limit_order(lim("ask", "1", "100", "m_lo"))
    trades = book.add_market_order(mkt("bid", "1"))
    assert trades[0].price == Decimal("100")


def test_time_priority_fifo_within_level(book):
    first = lim("ask", "1", "100", "first", ts=1.0)
    second = lim("ask", "1", "100", "second", ts=2.0)
    book.add_limit_order(first)
    book.add_limit_order(second)
    trades = book.add_market_order(mkt("bid", "1"))
    # the earlier order (first) must be matched first
    assert trades[0].maker_order_id == first.order_id


# --------------------------------------------------------------------------- #
# Cancel                                                                       #
# --------------------------------------------------------------------------- #
def test_cancel_resting_order(book):
    o = lim("bid", "1", "99", "t")
    book.add_limit_order(o)
    assert book.cancel_order(o.order_id) is True
    assert book.best_bid is None
    assert o.status == "cancelled"


def test_cancel_missing_returns_false(book):
    assert book.cancel_order("does-not-exist") is False


def test_cancel_already_filled_returns_false(book):
    book.add_limit_order(lim("ask", "1", "100", "maker"))
    taker = lim("bid", "1", "100", "taker")
    book.add_limit_order(taker)
    # taker fully filled, never rested
    assert book.cancel_order(taker.order_id) is False


def test_cancel_twice_returns_false_second_time(book):
    o = lim("bid", "1", "99", "t")
    book.add_limit_order(o)
    assert book.cancel_order(o.order_id) is True
    assert book.cancel_order(o.order_id) is False


# --------------------------------------------------------------------------- #
# Modify                                                                       #
# --------------------------------------------------------------------------- #
def test_modify_reduce_keeps_priority(book):
    a = lim("bid", "5", "100", "a", ts=1.0)
    b = lim("bid", "5", "100", "b", ts=2.0)
    book.add_limit_order(a)
    book.add_limit_order(b)
    # reduce a from 5 -> 2; it should still match first
    assert book.modify_order(a.order_id, Decimal("2")) is True
    trades = book.add_market_order(mkt("ask", "1"))
    assert trades[0].maker_order_id == a.order_id
    assert a.quantity == Decimal("2")


def test_modify_increase_loses_priority(book):
    a = lim("bid", "5", "100", "a", ts=1.0)
    b = lim("bid", "5", "100", "b", ts=2.0)
    book.add_limit_order(a)
    book.add_limit_order(b)
    # increase a from 5 -> 10; it goes to the back, so b matches first
    assert book.modify_order(a.order_id, Decimal("10")) is True
    trades = book.add_market_order(mkt("ask", "1"))
    assert trades[0].maker_order_id == b.order_id


def test_modify_missing_returns_false(book):
    assert book.modify_order("nope", Decimal("1")) is False


def test_modify_below_filled_returns_false(book):
    book.add_limit_order(lim("ask", "5", "100", "maker"))
    maker = book.order_index[list(book.order_index)[0]]
    book.add_market_order(mkt("bid", "2"))  # maker now filled 2 of 5
    assert book.modify_order(maker.order_id, Decimal("1")) is False


# --------------------------------------------------------------------------- #
# Depth                                                                        #
# --------------------------------------------------------------------------- #
def test_bid_depth_cumulative(book):
    book.add_limit_order(lim("bid", "1", "99", "a"))
    book.add_limit_order(lim("bid", "2", "98", "b"))
    book.add_limit_order(lim("bid", "3", "97", "c"))
    depth = book.bid_depth(2)
    assert depth == [(Decimal("99"), Decimal("1")), (Decimal("98"), Decimal("3"))]


def test_ask_depth_cumulative(book):
    book.add_limit_order(lim("ask", "1", "100", "a"))
    book.add_limit_order(lim("ask", "2", "101", "b"))
    depth = book.ask_depth(5)
    assert depth == [(Decimal("100"), Decimal("1")), (Decimal("101"), Decimal("3"))]


def test_invariants_pass_on_complex_sequence(book):
    # A sequence of operations; debug=True checks invariants after each.
    book.add_limit_order(lim("bid", "2", "99", "a"))
    book.add_limit_order(lim("bid", "1", "98", "b"))
    book.add_limit_order(lim("ask", "1", "101", "c"))
    book.add_limit_order(lim("ask", "3", "102", "d"))
    book.add_market_order(mkt("bid", "2"))  # eats the 101 and 1 of 102
    book.add_limit_order(lim("bid", "1", "101", "e"))  # rests (no ask <= 101)
    assert book.best_ask == Decimal("102")
    # no exception => invariants held throughout
