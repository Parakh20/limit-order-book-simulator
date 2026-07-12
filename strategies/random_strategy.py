"""Random strategy: places bid/ask orders at random prices near the spread.

This is a naive baseline that has no directional view or inventory management.
Its P&L should be close to zero or negative (pays spread + market impact).
"""

from __future__ import annotations

import random
from decimal import Decimal
from typing import TYPE_CHECKING

from strategies.base import BaseStrategy, OrderIntent

if TYPE_CHECKING:
    from core.order_book import OrderBook


class RandomStrategy(BaseStrategy):
    """Quote random bid/ask prices within a configurable band around mid.

    Cancels all own orders each step and re-quotes randomly. Serves as a
    lower-bound baseline: any strategy that can't beat this is not useful.
    """

    def __init__(
        self,
        trader_id: str = "random",
        order_qty: Decimal = Decimal("0.01"),
        spread_bps: float = 20.0,   # total spread in bps
        tick_size: Decimal = Decimal("0.50"),
        seed: int = 42,
        initial_cash: Decimal = Decimal("100_000"),
    ) -> None:
        super().__init__(trader_id=trader_id, initial_cash=initial_cash)
        self.order_qty = order_qty
        self.spread_bps = spread_bps
        self.tick = tick_size
        self._rng = random.Random(seed)
        self._my_orders: dict[str, str] = {}

    def on_step(
        self,
        timestamp: float,
        book: "OrderBook",
        last_trade_price: Decimal | None,
    ) -> list[OrderIntent]:
        mid = book.mid_price
        if mid is None:
            return []

        intents: list[OrderIntent] = []

        # Cancel all existing quotes
        for order_id, side in list(self._my_orders.items()):
            intents.append(OrderIntent(intent_type="cancel", order_id=order_id, side=side))
        self._my_orders.clear()
        self.state.active_bid_ids.clear()
        self.state.active_ask_ids.clear()

        mid_f = float(mid)
        half_spread = mid_f * (self.spread_bps / 10_000.0) / 2.0
        tick_f = float(self.tick)

        # Random offsets within ±half_spread
        bid_offset = self._rng.uniform(0.5 * half_spread, 1.5 * half_spread)
        ask_offset = self._rng.uniform(0.5 * half_spread, 1.5 * half_spread)

        bid_raw = mid_f - bid_offset
        ask_raw = mid_f + ask_offset

        import math
        bid_price = Decimal(str(round(math.floor(bid_raw / tick_f) * tick_f, 10)))
        ask_price = Decimal(str(round(math.ceil(ask_raw / tick_f) * tick_f, 10)))

        if bid_price <= 0:
            bid_price = self.tick

        intents.append(
            OrderIntent(
                intent_type="submit_limit",
                side="bid",
                price=bid_price,
                quantity=self.order_qty,
            )
        )
        intents.append(
            OrderIntent(
                intent_type="submit_limit",
                side="ask",
                price=ask_price,
                quantity=self.order_qty,
            )
        )

        return intents

    def on_order_rested(self, order_id: str, side: str) -> None:
        super().on_order_rested(order_id, side)
        self._my_orders[order_id] = side

    def on_order_cancelled(self, order_id: str, side: str) -> None:
        super().on_order_cancelled(order_id, side)
        self._my_orders.pop(order_id, None)
