"""Avellaneda-Stoikov market-making strategy.

Reference: Avellaneda & Stoikov (2008), "High-frequency trading in a limit
order book", Quantitative Finance 8(3), pp. 217-224.

The strategy quotes a bid and ask around an inventory-adjusted reservation
price, using the closed-form A-S formula to set the optimal spread.

Reservation price:  r = s - q * γ * σ² * (T - t)
Optimal spread:     δ = γ * σ² * (T - t) + (2/γ) * ln(1 + γ/κ)

Where:
    s   = current mid price
    q   = current inventory (signed, positive = long)
    γ   = risk-aversion coefficient
    σ   = mid-price volatility (rolling estimate)
    T-t = time remaining in trading session (fraction)
    κ   = order arrival intensity parameter
"""

from __future__ import annotations

import math
from collections import deque
from decimal import Decimal, ROUND_DOWN, ROUND_UP
from typing import TYPE_CHECKING

from strategies.base import BaseStrategy, OrderIntent

if TYPE_CHECKING:
    from core.order_book import OrderBook


class AvellanedaStoikov(BaseStrategy):
    """Avellaneda-Stoikov optimal market-making strategy.

    Maintains exactly one bid quote and one ask quote at all times,
    cancelling and re-quoting on each step when the spread/prices shift.
    """

    def __init__(
        self,
        trader_id: str = "as_mm",
        gamma: float = 0.1,            # risk aversion
        kappa: float = 1.5,            # order arrival intensity
        order_qty: Decimal = Decimal("0.01"),   # quote size
        session_duration_ms: float = 3_600_000.0,  # 1-hour session
        vol_window: int = 50,          # steps for rolling σ estimate
        tick_size: Decimal = Decimal("0.50"),
        max_inventory: Decimal = Decimal("10.0"),  # hard inventory limit
        initial_cash: Decimal = Decimal("100_000"),
    ) -> None:
        super().__init__(trader_id=trader_id, initial_cash=initial_cash)
        self.gamma = gamma
        self.kappa = kappa
        self.order_qty = order_qty
        self.session_duration_ms = session_duration_ms
        self.vol_window = vol_window
        self.tick = tick_size
        self.max_inventory = max_inventory

        self._start_ts: float | None = None
        self._mid_history: deque[float] = deque(maxlen=vol_window + 1)
        self._step = 0

        # Track our own resting order ids → side mapping
        self._my_orders: dict[str, str] = {}  # order_id -> side

    # ------------------------------------------------------------------ #
    # Volatility estimate                                                #
    # ------------------------------------------------------------------ #
    def _rolling_sigma(self) -> float:
        """Per-step σ from recent mid-price log-returns (annualised)."""
        mids = list(self._mid_history)
        if len(mids) < 2:
            return 0.001  # default tiny vol
        log_returns = [
            math.log(mids[i] / mids[i - 1])
            for i in range(1, len(mids))
            if mids[i - 1] > 0
        ]
        if not log_returns:
            return 0.001
        variance = sum(r ** 2 for r in log_returns) / len(log_returns)
        sigma_per_step = math.sqrt(variance)
        # Annualise: assume each step is 1 second, 252 trading days * 6.5h
        annual_steps = 252 * 6.5 * 3600
        return sigma_per_step * math.sqrt(annual_steps)

    # ------------------------------------------------------------------ #
    # A-S quote computation                                              #
    # ------------------------------------------------------------------ #
    def _compute_quotes(
        self, mid: float, q: float, sigma: float, time_frac: float
    ) -> tuple[Decimal, Decimal]:
        """Return (bid_price, ask_price) per A-S formula."""
        gamma = self.gamma
        kappa = self.kappa
        T_t = max(time_frac, 1e-6)  # avoid division by zero near session end

        reservation = mid - q * gamma * sigma ** 2 * T_t
        spread = gamma * sigma ** 2 * T_t + (2.0 / gamma) * math.log(1.0 + gamma / kappa)

        bid_raw = reservation - spread / 2.0
        ask_raw = reservation + spread / 2.0

        tick = float(self.tick)
        bid = Decimal(str(math.floor(bid_raw / tick) * tick))
        ask = Decimal(str(math.ceil(ask_raw / tick) * tick))

        # Ensure at least one tick of spread
        if ask <= bid:
            ask = bid + self.tick

        return bid, ask

    # ------------------------------------------------------------------ #
    # Main step                                                          #
    # ------------------------------------------------------------------ #
    def on_step(
        self,
        timestamp: float,
        book: "OrderBook",
        last_trade_price: Decimal | None,
    ) -> list[OrderIntent]:
        if self._start_ts is None:
            self._start_ts = timestamp
        self._step += 1

        mid = book.mid_price
        if mid is None:
            return []

        mid_f = float(mid)
        self._mid_history.append(mid_f)

        time_elapsed = timestamp - self._start_ts
        time_frac = max(0.0, 1.0 - time_elapsed / self.session_duration_ms)

        sigma = self._rolling_sigma()
        q = float(self.state.inventory)

        bid_price, ask_price = self._compute_quotes(mid_f, q, sigma, time_frac)

        intents: list[OrderIntent] = []

        # Cancel all existing quotes to re-quote
        for order_id, side in list(self._my_orders.items()):
            intents.append(OrderIntent(intent_type="cancel", order_id=order_id, side=side))

        self._my_orders.clear()
        self.state.active_bid_ids.clear()
        self.state.active_ask_ids.clear()

        # Inventory skew: don't quote a side that would worsen inventory
        abs_inv = abs(float(self.state.inventory))
        quote_bid = not (q >= float(self.max_inventory))
        quote_ask = not (q <= -float(self.max_inventory))

        if quote_bid and bid_price > 0:
            intents.append(
                OrderIntent(
                    intent_type="submit_limit",
                    side="bid",
                    price=bid_price,
                    quantity=self.order_qty,
                )
            )

        if quote_ask:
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
