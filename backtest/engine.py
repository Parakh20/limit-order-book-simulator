"""Backtest engine: replays a synthetic order stream through an order book
while running a strategy at each step.

Architecture
-----------
1. The engine initialises a fresh ``OrderBook`` and the strategy.
2. It processes ``OrderEvent`` objects in timestamp order:
   a. Before each external event, calls ``strategy.on_step()`` to get intents.
   b. Executes all intents (submit/cancel strategy orders).
   c. Processes the external market event (external order flow).
   d. After any fill that touches a strategy order, calls ``strategy.on_fill()``.
   e. Records an ``EquitySnapshot`` after each event.
3. At the end, runs ``compute_metrics()`` and returns a ``BacktestResult``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

from core.order import Order
from core.order_book import OrderBook
from core.trade import Trade
from backtest.metrics import (
    BacktestMetrics,
    EquitySnapshot,
    FillRecord,
    compute_metrics,
)
from strategies.base import BaseStrategy, OrderIntent

if TYPE_CHECKING:
    from data.generator import OrderEvent


@dataclass
class BacktestResult:
    """Full output of a single backtest run."""

    strategy_name: str
    metrics: BacktestMetrics
    equity_curve: list[EquitySnapshot]
    fills: list[FillRecord]
    trade_log: list[Trade]
    n_steps: int


class BacktestEngine:
    """Replay-based backtest engine.

    Args:
        strategy: Initialized strategy instance.
        record_every: Record equity snapshot every N events (1 = every event).
        step_interval_ms: Minimum ms between strategy ``on_step`` calls.
            Keeps strategy call frequency bounded for large streams.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        record_every: int = 10,
        step_interval_ms: float = 1000.0,  # call strategy once per second
    ) -> None:
        self.strategy = strategy
        self.record_every = record_every
        self.step_interval_ms = step_interval_ms

        self._book = OrderBook()
        self._equity_curve: list[EquitySnapshot] = []
        self._fills: list[FillRecord] = []
        self._all_trades: list[Trade] = []
        self._n_submitted = 0
        self._n_cancelled = 0
        self._spread_captured = Decimal("0")
        self._last_step_ts: float = -1e18
        self._last_trade_price: Decimal | None = None
        # Map strategy order_id -> side (for fill routing)
        self._strategy_order_ids: dict[str, str] = {}

    def run(self, events: list["OrderEvent"]) -> BacktestResult:
        """Run the backtest over the event stream."""
        for idx, event in enumerate(events):
            ts = event.timestamp

            # Call strategy periodically (not on every tick to reduce churn)
            if ts - self._last_step_ts >= self.step_interval_ms:
                intents = self.strategy.on_step(ts, self._book, self._last_trade_price)
                self._execute_intents(ts, intents)
                self._last_step_ts = ts

            # Process the external market event
            trades = self._process_external_event(event)
            self._all_trades.extend(trades)

            if trades:
                self._last_trade_price = trades[-1].price

            # Record equity snapshot
            if idx % self.record_every == 0:
                self._record_equity(ts)

        # Final snapshot (always recorded, so an empty event stream still
        # yields a one-point equity curve instead of crashing compute_metrics)
        self._record_equity(events[-1].timestamp if events else 0.0)

        metrics = compute_metrics(
            strategy_name=self.strategy.trader_id,
            equity_curve=self._equity_curve,
            fills=self._fills,
            n_submitted=self._n_submitted,
            n_cancelled=self._n_cancelled,
            spread_captured=self._spread_captured,
        )

        return BacktestResult(
            strategy_name=self.strategy.trader_id,
            metrics=metrics,
            equity_curve=self._equity_curve,
            fills=self._fills,
            trade_log=self._all_trades,
            n_steps=len(events),
        )

    # ------------------------------------------------------------------ #
    # Intent execution                                                   #
    # ------------------------------------------------------------------ #
    def _execute_intents(self, ts: float, intents: list[OrderIntent]) -> None:
        for intent in intents:
            if intent.intent_type == "submit_limit":
                self._submit_limit(ts, intent)
            elif intent.intent_type == "submit_market":
                self._submit_market(ts, intent)
            elif intent.intent_type == "cancel":
                self._cancel_intent(intent)

    def _submit_limit(self, ts: float, intent: OrderIntent) -> None:
        assert intent.price is not None and intent.quantity is not None
        order = Order.create(
            side=intent.side,
            order_type="limit",
            quantity=intent.quantity,
            price=intent.price,
            trader_id=self.strategy.trader_id,
            timestamp=ts,
        )
        self._n_submitted += 1
        trades = self._book.add_limit_order(order)
        self._route_fills(order, trades, ts)

        if order.is_active:
            self.strategy.on_order_rested(order.order_id, order.side)
            self._strategy_order_ids[order.order_id] = order.side

    def _submit_market(self, ts: float, intent: OrderIntent) -> None:
        assert intent.quantity is not None
        order = Order.create(
            side=intent.side,
            order_type="market",
            quantity=intent.quantity,
            price=Decimal("0"),
            trader_id=self.strategy.trader_id,
            timestamp=ts,
        )
        self._n_submitted += 1
        trades = self._book.add_market_order(order)
        self._route_fills(order, trades, ts)

    def _cancel_intent(self, intent: OrderIntent) -> None:
        if not intent.order_id:
            return
        success = self._book.cancel_order(intent.order_id)
        if success:
            self._n_cancelled += 1
            side = self._strategy_order_ids.pop(intent.order_id, intent.side)
            self.strategy.on_order_cancelled(intent.order_id, side)

    # ------------------------------------------------------------------ #
    # External event processing                                          #
    # ------------------------------------------------------------------ #
    def _process_external_event(self, event: "OrderEvent") -> list[Trade]:
        order = Order.create(
            side=event.side,
            order_type=event.order_type,
            quantity=event.quantity,
            price=event.price if event.price is not None else Decimal("0"),
            trader_id=event.trader_id,
            timestamp=event.timestamp,
        )

        if event.order_type == "market":
            trades = self._book.add_market_order(order)
        else:
            trades = self._book.add_limit_order(order)

        # Check if any trade filled a strategy resting order (maker fill)
        for trade in trades:
            if trade.maker_order_id in self._strategy_order_ids:
                side = self._strategy_order_ids[trade.maker_order_id]
                self.strategy.on_fill(
                    order_id=trade.maker_order_id,
                    side=side,
                    fill_price=trade.price,
                    fill_qty=trade.quantity,
                )
                self._record_fill(trade, side, ts=event.timestamp, is_maker=True)
                # If fully filled, remove from tracking
                if trade.maker_order_id not in self._book.order_index:
                    self._strategy_order_ids.pop(trade.maker_order_id, None)

        return trades

    # ------------------------------------------------------------------ #
    # Fill routing (for strategy-submitted orders that immediately trade) #
    # ------------------------------------------------------------------ #
    def _route_fills(self, strategy_order: Order, trades: list[Trade], ts: float) -> None:
        for trade in trades:
            # When strategy is taker
            if trade.taker_order_id == strategy_order.order_id:
                self.strategy.on_fill(
                    order_id=strategy_order.order_id,
                    side=strategy_order.side,
                    fill_price=trade.price,
                    fill_qty=trade.quantity,
                )
                self._record_fill(trade, strategy_order.side, ts=ts, is_maker=False)

    def _record_fill(
        self, trade: Trade, strategy_side: str, ts: float, is_maker: bool
    ) -> None:
        # Estimate spread captured (maker gets positive half-spread)
        mid = self._book.mid_price or trade.price
        spread_half = abs(mid - trade.price)
        spread_contribution = spread_half if is_maker else -spread_half
        self._spread_captured += spread_contribution

        self._fills.append(
            FillRecord(
                timestamp=ts,
                order_id=trade.maker_order_id if is_maker else trade.taker_order_id,
                side=strategy_side,
                price=trade.price,
                quantity=trade.quantity,
                pnl_contribution=spread_contribution * trade.quantity,
            )
        )

    # ------------------------------------------------------------------ #
    # Equity snapshot                                                    #
    # ------------------------------------------------------------------ #
    def _record_equity(self, ts: float) -> None:
        mid = self._book.mid_price or self._last_trade_price or Decimal("0")
        cash = self.strategy.state.cash
        inv = self.strategy.state.inventory
        equity = cash + inv * mid
        self._equity_curve.append(
            EquitySnapshot(
                timestamp=ts,
                cash=cash,
                inventory=inv,
                mid_price=mid,
                total_equity=equity,
            )
        )


def run_backtest(
    strategy: BaseStrategy,
    events: list["OrderEvent"],
    record_every: int = 10,
    step_interval_ms: float = 1000.0,
) -> BacktestResult:
    """Convenience function: create engine, run, return result."""
    engine = BacktestEngine(
        strategy=strategy,
        record_every=record_every,
        step_interval_ms=step_interval_ms,
    )
    return engine.run(events)
