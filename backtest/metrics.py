"""Backtest metrics: P&L, Sharpe, fill rate, inventory statistics.

All metrics are computed from a completed BacktestResult and can be
computed offline without re-running the simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Sequence


@dataclass
class EquitySnapshot:
    """Point-in-time equity observation."""

    timestamp: float
    cash: Decimal
    inventory: Decimal
    mid_price: Decimal
    total_equity: Decimal  # cash + inventory * mid


@dataclass
class FillRecord:
    """A recorded fill for one of the strategy's orders."""

    timestamp: float
    order_id: str
    side: str  # 'bid' | 'ask'
    price: Decimal
    quantity: Decimal
    pnl_contribution: Decimal  # estimated contribution (for maker: spread earned)


@dataclass
class BacktestMetrics:
    """Summary metrics computed from a backtest run."""

    strategy_name: str

    # P&L
    initial_equity: Decimal
    final_equity: Decimal
    total_pnl: Decimal
    pnl_pct: float

    # Risk
    sharpe_ratio: float      # annualised
    sortino_ratio: float     # annualised, downside only
    max_drawdown_pct: float  # peak-to-trough equity drawdown
    volatility_pct: float    # annualised equity return vol

    # Activity
    n_fills: int
    fill_rate_pct: float     # fills / total submitted orders
    n_submitted: int
    n_cancelled: int

    # Inventory
    mean_abs_inventory: float
    max_abs_inventory: float
    inventory_at_end: Decimal

    # Spread capture (market-maker specific)
    spread_captured: Decimal  # total spread revenue

    def __str__(self) -> str:
        return (
            f"=== {self.strategy_name} ===\n"
            f"P&L:           ${float(self.total_pnl):+,.2f}  ({self.pnl_pct:+.2f}%)\n"
            f"Sharpe:        {self.sharpe_ratio:.3f}\n"
            f"Sortino:       {self.sortino_ratio:.3f}\n"
            f"Max Drawdown:  {self.max_drawdown_pct:.2f}%\n"
            f"Volatility:    {self.volatility_pct:.2f}%\n"
            f"Fills:         {self.n_fills} ({self.fill_rate_pct:.1f}% fill rate)\n"
            f"Inventory:     mean_abs={self.mean_abs_inventory:.4f}  "
            f"max_abs={self.max_abs_inventory:.4f}  "
            f"final={float(self.inventory_at_end):.4f}\n"
            f"Spread cap.:   ${float(self.spread_captured):+,.4f}\n"
        )


def compute_metrics(
    strategy_name: str,
    equity_curve: list[EquitySnapshot],
    fills: list[FillRecord],
    n_submitted: int,
    n_cancelled: int,
    spread_captured: Decimal,
    steps_per_year: float = 252 * 6.5 * 3600,  # 1-second steps
) -> BacktestMetrics:
    """Compute all backtest metrics from a list of equity snapshots."""

    if not equity_curve:
        raise ValueError("equity_curve is empty")

    initial = equity_curve[0].total_equity
    final = equity_curve[-1].total_equity
    pnl = final - initial
    pnl_pct = float(pnl / initial * 100) if initial != 0 else 0.0

    # Step-level equity returns
    equities = [float(s.total_equity) for s in equity_curve]
    if len(equities) > 1:
        returns = [
            (equities[i] - equities[i - 1]) / max(abs(equities[i - 1]), 1e-9)
            for i in range(1, len(equities))
        ]
    else:
        returns = [0.0]

    mean_ret = sum(returns) / len(returns)
    variance = sum((r - mean_ret) ** 2 for r in returns) / max(len(returns) - 1, 1)
    std_ret = math.sqrt(variance)

    ann_factor = math.sqrt(steps_per_year)
    sharpe = (mean_ret / std_ret * ann_factor) if std_ret > 0 else 0.0

    downside_sq = sum(min(r, 0.0) ** 2 for r in returns)
    downside_std = math.sqrt(downside_sq / max(len(returns), 1))
    sortino = (mean_ret / downside_std * ann_factor) if downside_std > 0 else 0.0

    vol_pct = std_ret * ann_factor * 100.0

    # Max drawdown
    peak = equities[0]
    max_dd = 0.0
    for e in equities:
        if e > peak:
            peak = e
        dd = (peak - e) / max(abs(peak), 1e-9) * 100.0
        if dd > max_dd:
            max_dd = dd

    # Fill rate
    fill_rate = (len(fills) / n_submitted * 100.0) if n_submitted > 0 else 0.0

    # Inventory stats
    inventories = [abs(float(s.inventory)) for s in equity_curve]
    mean_inv = sum(inventories) / len(inventories) if inventories else 0.0
    max_inv = max(inventories) if inventories else 0.0
    final_inv = equity_curve[-1].inventory

    return BacktestMetrics(
        strategy_name=strategy_name,
        initial_equity=initial,
        final_equity=final,
        total_pnl=pnl,
        pnl_pct=pnl_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=max_dd,
        volatility_pct=vol_pct,
        n_fills=len(fills),
        fill_rate_pct=fill_rate,
        n_submitted=n_submitted,
        n_cancelled=n_cancelled,
        mean_abs_inventory=mean_inv,
        max_abs_inventory=max_inv,
        inventory_at_end=final_inv,
        spread_captured=spread_captured,
    )
