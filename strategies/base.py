"""Base class for all trading strategies.

A strategy receives market state (order book snapshot + recent trades)
at each step and returns a list of order intentions (submit/cancel).
The backtest engine translates intentions into actual OrderBook operations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.order_book import OrderBook

VALID_INTENTS = ("submit_limit", "submit_market", "cancel")


@dataclass
class OrderIntent:
    """An instruction from the strategy to the backtest engine."""

    intent_type: str  # 'submit_limit' | 'submit_market' | 'cancel'
    side: str = ""        # 'bid' | 'ask' (required for submit)
    price: Decimal | None = None  # required for submit_limit
    quantity: Decimal | None = None  # required for submit
    order_id: str = ""    # required for cancel

    def __post_init__(self) -> None:
        if self.intent_type not in VALID_INTENTS:
            raise ValueError(f"Unknown intent_type {self.intent_type!r}")


@dataclass
class StrategyState:
    """Mutable state the strategy can update each step."""

    cash: Decimal = field(default_factory=lambda: Decimal("1_000_000"))
    inventory: Decimal = field(default_factory=lambda: Decimal("0"))
    realized_pnl: Decimal = field(default_factory=lambda: Decimal("0"))
    # Track active resting order IDs per side
    active_bid_ids: list[str] = field(default_factory=list)
    active_ask_ids: list[str] = field(default_factory=list)


class BaseStrategy(ABC):
    """Abstract base class for all strategies."""

    def __init__(self, trader_id: str, initial_cash: Decimal = Decimal("1_000_000")) -> None:
        self.trader_id = trader_id
        self.state = StrategyState(cash=initial_cash)

    # ------------------------------------------------------------------ #
    # Required interface                                                  #
    # ------------------------------------------------------------------ #
    @abstractmethod
    def on_step(
        self,
        timestamp: float,
        book: "OrderBook",
        last_trade_price: Decimal | None,
    ) -> list[OrderIntent]:
        """Called on each simulation step.

        Args:
            timestamp: Current simulation timestamp in ms.
            book: Current order book state (read-only intent).
            last_trade_price: Price of the most recent trade, or None.

        Returns:
            List of OrderIntents to execute this step.
        """

    # ------------------------------------------------------------------ #
    # Called by engine to update strategy state post-fill               #
    # ------------------------------------------------------------------ #
    def on_fill(
        self,
        order_id: str,
        side: str,
        fill_price: Decimal,
        fill_qty: Decimal,
    ) -> None:
        """Called by the engine whenever one of our orders is filled."""
        notional = fill_price * fill_qty
        if side == "bid":
            self.state.cash -= notional
            self.state.inventory += fill_qty
        else:
            self.state.cash += notional
            self.state.inventory -= fill_qty

    def on_order_rested(self, order_id: str, side: str) -> None:
        """Called when a submitted limit order successfully rests."""
        if side == "bid":
            self.state.active_bid_ids.append(order_id)
        else:
            self.state.active_ask_ids.append(order_id)

    def on_order_cancelled(self, order_id: str, side: str) -> None:
        """Called when one of our orders is cancelled."""
        if side == "bid" and order_id in self.state.active_bid_ids:
            self.state.active_bid_ids.remove(order_id)
        elif side == "ask" and order_id in self.state.active_ask_ids:
            self.state.active_ask_ids.remove(order_id)

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #
    def unrealized_pnl(self, mid_price: Decimal) -> Decimal:
        """Mark-to-market unrealized P&L at the current mid price."""
        return self.state.inventory * mid_price

    def total_equity(self, mid_price: Decimal) -> Decimal:
        """Cash + mark-to-market inventory value."""
        return self.state.cash + self.unrealized_pnl(mid_price)
