"""Synthetic market data generator for backtesting.

Generates realistic tick-by-tick order flow using Geometric Brownian Motion
for the mid-price, with configurable bid-ask spread, order arrival rates,
and order size distributions.

Output: a sequence of OrderEvent dicts that the backtest engine replays
through the order book, mimicking a real exchange feed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterator, Literal

import numpy as np

OrderSide = Literal["bid", "ask"]
OrderType = Literal["limit", "market"]


@dataclass
class OrderEvent:
    """A single synthetic order event for replay."""

    timestamp: float  # epoch ms
    side: OrderSide
    order_type: OrderType
    price: Decimal | None  # None for market orders
    quantity: Decimal
    trader_id: str

    def __post_init__(self) -> None:
        if self.order_type == "limit" and self.price is None:
            raise ValueError("limit orders require a price")


@dataclass
class GBMParams:
    """Geometric Brownian Motion parameters for mid-price simulation."""

    s0: float = 100.0          # initial mid price
    mu: float = 0.0            # annual drift
    sigma: float = 0.30        # annual volatility
    dt_seconds: float = 1.0    # time step in seconds
    seed: int | None = None    # RNG seed for reproducibility


@dataclass
class MarketParams:
    """Parameters controlling simulated order flow."""

    spread_bps: float = 5.0           # typical bid-ask spread in basis points
    tick_size: float = 0.01           # minimum price increment
    order_rate_per_second: float = 5.0  # avg orders per second
    cancel_prob: float = 0.20         # probability an event is a cancel
    market_order_prob: float = 0.10   # probability of market vs limit
    # Order size: log-normal with these params
    size_mean: float = 1.0
    size_std: float = 0.5
    # Fraction of order flow from "informed" vs "noise" traders
    informed_fraction: float = 0.10


def _gbm_path(params: GBMParams, n_steps: int) -> np.ndarray:
    """Generate a GBM mid-price path of length n_steps + 1."""
    rng = np.random.default_rng(params.seed)
    annual_seconds = 252 * 6.5 * 3600
    dt_year = params.dt_seconds / annual_seconds
    drift = (params.mu - 0.5 * params.sigma ** 2) * dt_year
    vol = params.sigma * math.sqrt(dt_year)
    log_returns = drift + vol * rng.standard_normal(n_steps)
    log_prices = np.concatenate([[math.log(params.s0)], np.cumsum(log_returns)])
    return np.exp(log_prices)


def _round_to_tick(price: float, tick: float) -> Decimal:
    """Round price to nearest tick."""
    rounded = round(price / tick) * tick
    # Determine decimal places from tick size
    tick_str = f"{tick:.10f}".rstrip("0")
    if "." in tick_str:
        decimals = len(tick_str.split(".")[1])
    else:
        decimals = 0
    return Decimal(f"{rounded:.{decimals}f}")


def generate_tick_stream(
    gbm: GBMParams,
    market: MarketParams,
    duration_seconds: float = 3600.0,
    start_timestamp_ms: float = 0.0,
) -> list[OrderEvent]:
    """Generate a synthetic stream of order events.

    Args:
        gbm: GBM parameters for mid-price evolution.
        market: Market microstructure parameters.
        duration_seconds: Simulation duration in seconds.
        start_timestamp_ms: Starting timestamp in epoch milliseconds.

    Returns:
        Time-sorted list of OrderEvent objects.
    """
    rng = random.Random(gbm.seed)
    np_rng = np.random.default_rng(gbm.seed)

    n_steps = max(1, int(duration_seconds / gbm.dt_seconds))
    mid_prices = _gbm_path(gbm, n_steps)

    half_spread = (market.spread_bps / 10_000.0) * gbm.s0 / 2.0
    tick = market.tick_size

    events: list[OrderEvent] = []
    t_ms = start_timestamp_ms

    for step, mid in enumerate(mid_prices[:-1]):
        # Determine how many orders arrive in this time step
        n_orders = np_rng.poisson(market.order_rate_per_second * gbm.dt_seconds)

        for _ in range(n_orders):
            # Timing jitter within the step
            jitter = rng.random() * gbm.dt_seconds * 1000.0
            ts = t_ms + jitter

            is_cancel = rng.random() < market.cancel_prob
            is_market = rng.random() < market.market_order_prob

            side: OrderSide = "bid" if rng.random() < 0.5 else "ask"

            # Informed traders skew direction based on next price move
            if rng.random() < market.informed_fraction:
                next_mid = mid_prices[step + 1]
                side = "bid" if next_mid > mid else "ask"

            # Order size: log-normal
            raw_size = rng.lognormvariate(
                math.log(max(market.size_mean, 1e-9)),
                market.size_std,
            )
            qty = Decimal(str(round(max(raw_size, 0.01), 2)))

            if is_cancel:
                # Represent cancel as a zero-qty event (the engine handles it)
                # Actually skip cancel events in generator; engine manages its own cancels
                continue

            if is_market:
                events.append(
                    OrderEvent(
                        timestamp=ts,
                        side=side,
                        order_type="market",
                        price=None,
                        quantity=qty,
                        trader_id="market_flow",
                    )
                )
            else:
                # Limit order price: near the inside spread with some noise
                spread_noise = rng.gauss(0.0, half_spread * 0.5)
                if side == "bid":
                    raw_price = mid - half_spread + spread_noise
                else:
                    raw_price = mid + half_spread + spread_noise
                price = _round_to_tick(max(raw_price, tick), tick)
                events.append(
                    OrderEvent(
                        timestamp=ts,
                        side=side,
                        order_type="limit",
                        price=price,
                        quantity=qty,
                        trader_id="limit_flow",
                    )
                )

        t_ms += gbm.dt_seconds * 1000.0

    events.sort(key=lambda e: e.timestamp)
    return events


def generate_default_stream(
    duration_seconds: float = 3600.0,
    seed: int = 42,
) -> list[OrderEvent]:
    """Convenience factory with default BTC-like parameters."""
    gbm = GBMParams(s0=50_000.0, mu=0.0, sigma=0.80, dt_seconds=1.0, seed=seed)
    market = MarketParams(
        spread_bps=2.0,
        tick_size=0.50,
        order_rate_per_second=8.0,
        cancel_prob=0.15,
        market_order_prob=0.08,
        size_mean=0.02,
        size_std=0.5,
        informed_fraction=0.10,
    )
    return generate_tick_stream(gbm, market, duration_seconds=duration_seconds)


if __name__ == "__main__":  # pragma: no cover - demo
    stream = generate_default_stream(duration_seconds=60.0, seed=0)
    print(f"Generated {len(stream)} order events in 60 seconds.")
    for ev in stream[:5]:
        print(f"  {ev.timestamp:.1f}ms  {ev.side} {ev.order_type}  "
              f"qty={ev.quantity}  price={ev.price}")
