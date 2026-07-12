"""Limit order book with price-time priority matching.

Design
------
* ``bids``/``asks`` are ``SortedDict`` mapping ``Decimal`` price -> ``deque`` of
  resting orders. The deque preserves time priority (FIFO) within a price level.
* Bids are consumed highest-price-first; asks lowest-price-first.
* ``order_index`` maps ``order_id -> Order`` for O(1) cancel / modify lookup.
* Trades execute at the resting MAKER's price.
* All arithmetic is ``Decimal`` — no float in the matching path.
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal

from sortedcontainers import SortedDict

from core.order import Order
from core.trade import Trade

DEFAULT_DEPTH = 5


class OrderBook:
    """A single-symbol limit order book."""

    def __init__(self, debug: bool = False) -> None:
        # price -> deque[Order]
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()
        self.order_index: dict[str, Order] = {}
        self.debug = debug
        self._clock: float = 0.0  # fallback timestamp for emitted trades

    # ------------------------------------------------------------------ #
    # Best prices / book state                                           #
    # ------------------------------------------------------------------ #
    @property
    def best_bid(self) -> Decimal | None:
        """Highest bid price, or None if no bids."""
        if not self.bids:
            return None
        return self.bids.keys()[-1]

    @property
    def best_ask(self) -> Decimal | None:
        """Lowest ask price, or None if no asks."""
        if not self.asks:
            return None
        return self.asks.keys()[0]

    @property
    def mid_price(self) -> Decimal | None:
        """Midpoint of best bid/ask, or None if either side is empty."""
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return (bb + ba) / Decimal("2")

    @property
    def spread(self) -> Decimal | None:
        """best_ask - best_bid, or None if either side empty."""
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return ba - bb

    def bid_depth(self, n: int = DEFAULT_DEPTH) -> list[tuple[Decimal, Decimal]]:
        """Top-n bid levels as (price, cumulative_qty), best first."""
        return self._depth(self.bids, n, reverse=True)

    def ask_depth(self, n: int = DEFAULT_DEPTH) -> list[tuple[Decimal, Decimal]]:
        """Top-n ask levels as (price, cumulative_qty), best first."""
        return self._depth(self.asks, n, reverse=False)

    @staticmethod
    def _depth(
        book: SortedDict, n: int, reverse: bool
    ) -> list[tuple[Decimal, Decimal]]:
        prices = list(book.keys())
        if reverse:
            prices = prices[::-1]
        out: list[tuple[Decimal, Decimal]] = []
        cumulative = Decimal("0")
        for price in prices[:n]:
            level_qty = sum((o.remaining for o in book[price]), Decimal("0"))
            cumulative += level_qty
            out.append((price, cumulative))
        return out

    def level_quantity(self, side: str, price: Decimal) -> Decimal:
        """Total resting quantity at a price level (0 if absent)."""
        book = self.bids if side == "bid" else self.asks
        if price not in book:
            return Decimal("0")
        return sum((o.remaining for o in book[price]), Decimal("0"))

    # ------------------------------------------------------------------ #
    # Order entry                                                        #
    # ------------------------------------------------------------------ #
    def add_limit_order(self, order: Order) -> list[Trade]:
        """Add a limit order, matching marketable quantity then resting the rest."""
        self._advance_clock(order.timestamp)
        if order.side == "bid":
            trades = self._match(order, self.asks, taker_is_bid=True)
        else:
            trades = self._match(order, self.bids, taker_is_bid=False)

        if order.remaining > 0:
            self._rest(order)
        else:
            order.status = "filled"

        if self.debug:
            self._check_invariants()
        return trades

    def add_market_order(self, order: Order) -> list[Trade]:
        """Match a market order against best available; never rests."""
        self._advance_clock(order.timestamp)
        if order.side == "bid":
            trades = self._match(order, self.asks, taker_is_bid=True, market=True)
        else:
            trades = self._match(order, self.bids, taker_is_bid=False, market=True)

        order.status = "filled" if order.remaining == 0 else "partial"
        # A market order never rests; leftover (empty book) is simply unfilled.
        if self.debug:
            self._check_invariants()
        return trades

    # ------------------------------------------------------------------ #
    # Matching core                                                      #
    # ------------------------------------------------------------------ #
    def _match(
        self,
        taker: Order,
        opposite: SortedDict,
        taker_is_bid: bool,
        market: bool = False,
    ) -> list[Trade]:
        """Match ``taker`` against the ``opposite`` book in price-time order."""
        trades: list[Trade] = []

        while taker.remaining > 0 and opposite:
            best_price = opposite.keys()[0] if taker_is_bid else opposite.keys()[-1]

            if not market:
                # Price limit check: bid crosses if limit >= ask; ask if limit <= bid.
                if taker_is_bid and taker.price < best_price:
                    break
                if not taker_is_bid and taker.price > best_price:
                    break

            level: deque[Order] = opposite[best_price]
            self._consume_level(taker, level, best_price, taker_is_bid, trades)

            if not level:  # level fully consumed
                del opposite[best_price]

        return trades

    def _consume_level(
        self,
        taker: Order,
        level: deque,
        price: Decimal,
        taker_is_bid: bool,
        trades: list[Trade],
    ) -> None:
        """Match the taker against resting orders at one price level (FIFO)."""
        while taker.remaining > 0 and level:
            maker: Order = level[0]
            fill_qty = min(taker.remaining, maker.remaining)

            maker.filled_qty += fill_qty
            taker.filled_qty += fill_qty

            trades.append(
                Trade.create(
                    timestamp=self._clock,
                    price=price,  # maker price
                    quantity=fill_qty,
                    aggressor_side="bid" if taker_is_bid else "ask",
                    maker_order_id=maker.order_id,
                    taker_order_id=taker.order_id,
                )
            )

            if maker.remaining == 0:
                maker.status = "filled"
                level.popleft()
                self.order_index.pop(maker.order_id, None)
            else:
                maker.status = "partial"

    def _rest(self, order: Order) -> None:
        """Place the remaining quantity of a limit order on the book."""
        book = self.bids if order.side == "bid" else self.asks
        if order.price not in book:
            book[order.price] = deque()
        book[order.price].append(order)
        order.status = "partial" if order.filled_qty > 0 else "open"
        self.order_index[order.order_id] = order

    # ------------------------------------------------------------------ #
    # Cancel / modify                                                    #
    # ------------------------------------------------------------------ #
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a resting order. Returns False if missing/filled/cancelled."""
        order = self.order_index.get(order_id)
        if order is None or not order.is_active:
            return False

        book = self.bids if order.side == "bid" else self.asks
        level = book.get(order.price)
        if level is not None:
            try:
                level.remove(order)
            except ValueError:
                pass
            if not level:
                del book[order.price]

        order.status = "cancelled"
        self.order_index.pop(order_id, None)
        if self.debug:
            self._check_invariants()
        return True

    def modify_order(self, order_id: str, new_qty: Decimal) -> bool:
        """Modify resting order quantity.

        Reducing keeps time priority (in-place). Increasing loses priority
        (cancel + reinsert at the back of the level). ``new_qty`` is the new
        TOTAL quantity and must exceed already-filled quantity.
        """
        new_qty = new_qty if isinstance(new_qty, Decimal) else Decimal(str(new_qty))
        order = self.order_index.get(order_id)
        if order is None or not order.is_active:
            return False
        if new_qty <= order.filled_qty:
            return False

        if new_qty <= order.quantity:
            # Reduce in place — preserves position in the FIFO deque.
            order.quantity = new_qty
            if self.debug:
                self._check_invariants()
            return True

        # Increase — re-queue at the back, losing time priority.
        book = self.bids if order.side == "bid" else self.asks
        level = book.get(order.price)
        if level is not None and order in level:
            level.remove(order)
            level.append(order)
        order.quantity = new_qty
        if self.debug:
            self._check_invariants()
        return True

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #
    def _advance_clock(self, ts: float) -> None:
        if ts and ts > self._clock:
            self._clock = ts
        else:
            self._clock += 1.0

    def _check_invariants(self) -> None:
        """Assert book consistency (only called when debug=True)."""
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            assert bb < ba, f"crossed book: best_bid {bb} >= best_ask {ba}"
        for book in (self.bids, self.asks):
            for price, level in book.items():
                assert level, f"empty price level left at {price}"
                for o in level:
                    assert o.remaining > 0, f"non-positive remaining: {o.order_id}"
                    assert o.order_id in self.order_index, "order missing from index"
        # Every indexed order must be resting somewhere.
        resting = {
            o.order_id
            for book in (self.bids, self.asks)
            for level in book.values()
            for o in level
        }
        assert set(self.order_index) == resting, "order_index out of sync"

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"OrderBook(best_bid={self.best_bid}, best_ask={self.best_ask}, "
            f"spread={self.spread}, n_orders={len(self.order_index)})"
        )


if __name__ == "__main__":  # pragma: no cover - demo
    book = OrderBook(debug=True)
    book.add_limit_order(Order.create("ask", "limit", "1", "101", "mm"))
    book.add_limit_order(Order.create("ask", "limit", "2", "102", "mm"))
    book.add_limit_order(Order.create("bid", "limit", "1", "99", "mm"))
    print("Book:", book)
    print("Ask depth:", book.ask_depth())
    taker = Order.create("bid", "limit", "2.5", "102", "taker")
    fills = book.add_limit_order(taker)
    print(f"Crossing bid filled {len(fills)} trades:")
    for f in fills:
        print(f"  {f.quantity} @ {f.price}")
    print("Book after:", book)
