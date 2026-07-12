"""Momentum strategy: directional bet using short-term price momentum.

Buys (submits a market order) when recent mid-price returns are positive
and above a threshold; sells when negative. Holds flat otherwise.
Closes open inventory when momentum reverses.

This is the second baseline to compare against Avellaneda-Stoikov.
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from typing import TYPE_CHECKING

from strategies.base import BaseStrategy, OrderIntent

if TYPE_CHECKING:
    from core.order_book import OrderBook


class MomentumStrategy(BaseStrategy):
    """Simple price-momentum strategy.

    Uses a short EMA vs long EMA crossover to determine direction.
    Enters on crossover, exits on reverse crossover.
    Uses market orders to guarantee fills (at cost of spread).
    """

    def __init__(
        self,
        trader_id: str = "momentum",
        short_window: int = 10,    # fast EMA window
        long_window: int = 30,     # slow EMA window
        order_qty: Decimal = Decimal("0.01"),
        max_inventory: Decimal = Decimal("0.05"),  # position limit
        threshold_bps: float = 2.0,  # min signal strength in bps
        initial_cash: Decimal = Decimal("100_000"),
    ) -> None:
        super().__init__(trader_id=trader_id, initial_cash=initial_cash)
        self.short_window = short_window
        self.long_window = long_window
        self.order_qty = order_qty
        self.max_inventory = max_inventory
        self.threshold = threshold_bps / 10_000.0

        self._mids: deque[float] = deque(maxlen=long_window + 1)
        self._position: Decimal = Decimal("0")  # +ve = long, -ve = short

    # ------------------------------------------------------------------ #
    # EMA helpers                                                        #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _ema(values: list[float], window: int) -> float:
        """Exponential moving average of the last `window` values."""
        if not values:
            return 0.0
        alpha = 2.0 / (window + 1.0)
        ema = values[0]
        for v in values[1:]:
            ema = alpha * v + (1.0 - alpha) * ema
        return ema

    # ------------------------------------------------------------------ #
    # Main step                                                          #
    # ------------------------------------------------------------------ #
    def on_step(
        self,
        timestamp: float,
        book: "OrderBook",
        last_trade_price: Decimal | None,
    ) -> list[OrderIntent]:
        mid = book.mid_price
        if mid is None:
            return []

        self._mids.append(float(mid))

        if len(self._mids) < self.long_window:
            return []  # need enough history

        mids_list = list(self._mids)
        ema_short = self._ema(mids_list[-self.short_window:], self.short_window)
        ema_long = self._ema(mids_list[-self.long_window:], self.long_window)

        if ema_long == 0:
            return []

        signal = (ema_short - ema_long) / ema_long  # fractional

        intents: list[OrderIntent] = []

        if signal > self.threshold and self._position < self.max_inventory:
            # Bullish — buy market order
            intents.append(
                OrderIntent(
                    intent_type="submit_market",
                    side="bid",
                    quantity=self.order_qty,
                )
            )
        elif signal < -self.threshold and self._position > -self.max_inventory:
            # Bearish — sell market order
            intents.append(
                OrderIntent(
                    intent_type="submit_market",
                    side="ask",
                    quantity=self.order_qty,
                )
            )
        elif abs(signal) < self.threshold * 0.5 and self._position != 0:
            # Signal has faded — close position
            if self._position > 0:
                intents.append(
                    OrderIntent(
                        intent_type="submit_market",
                        side="ask",
                        quantity=min(self.order_qty, self._position),
                    )
                )
            else:
                intents.append(
                    OrderIntent(
                        intent_type="submit_market",
                        side="bid",
                        quantity=min(self.order_qty, -self._position),
                    )
                )

        return intents

    def on_fill(
        self,
        order_id: str,
        side: str,
        fill_price: Decimal,
        fill_qty: Decimal,
    ) -> None:
        super().on_fill(order_id, side, fill_price, fill_qty)
        if side == "bid":
            self._position += fill_qty
        else:
            self._position -= fill_qty
