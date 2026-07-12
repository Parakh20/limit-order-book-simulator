"""Run the full backtest: generate data, run all strategies, save CSV results and plots.

Usage:
    python -m scripts.run_backtest [--duration 3600] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from decimal import Decimal
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.generator import GBMParams, MarketParams, generate_tick_stream
from strategies.market_maker import AvellanedaStoikov
from strategies.random_strategy import RandomStrategy
from strategies.momentum_strategy import MomentumStrategy
from backtest.engine import run_backtest, BacktestResult
from visualisation.plots import (
    plot_equity_curve,
    plot_strategy_comparison,
    plot_fill_distribution,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_all(duration_seconds: float = 3600.0, seed: int = 42) -> list[BacktestResult]:
    """Generate data and run all three strategies."""
    print(f"Generating {duration_seconds:.0f}s of synthetic tick data (seed={seed})...")
    gbm = GBMParams(s0=50_000.0, mu=0.0, sigma=0.80, dt_seconds=1.0, seed=seed)
    market = MarketParams(
        spread_bps=2.0,
        tick_size=0.50,
        order_rate_per_second=8.0,
        cancel_prob=0.10,
        market_order_prob=0.08,
        size_mean=0.02,
        size_std=0.5,
        informed_fraction=0.10,
    )
    events = generate_tick_stream(gbm, market, duration_seconds=duration_seconds)
    print(f"  Generated {len(events):,} order events.")

    strategies = [
        AvellanedaStoikov(
            trader_id="avellaneda_stoikov",
            gamma=0.1,
            kappa=1.5,
            order_qty=Decimal("0.01"),
            session_duration_ms=duration_seconds * 1000.0,
            tick_size=Decimal("0.50"),
            initial_cash=Decimal("100_000"),
        ),
        RandomStrategy(
            trader_id="random_mm",
            order_qty=Decimal("0.01"),
            spread_bps=20.0,
            tick_size=Decimal("0.50"),
            seed=seed,
            initial_cash=Decimal("100_000"),
        ),
        MomentumStrategy(
            trader_id="momentum",
            short_window=10,
            long_window=30,
            order_qty=Decimal("0.01"),
            initial_cash=Decimal("100_000"),
        ),
    ]

    results = []
    for strategy in strategies:
        print(f"  Running strategy: {strategy.trader_id}...")
        t0 = time.perf_counter()
        result = run_backtest(
            strategy=strategy,
            events=events,
            record_every=20,
            step_interval_ms=1000.0,
        )
        elapsed = time.perf_counter() - t0
        m = result.metrics
        print(
            f"    Done in {elapsed:.1f}s | P&L: ${float(m.total_pnl):+,.2f} "
            f"| Sharpe: {m.sharpe_ratio:.3f} | Fills: {m.n_fills}"
        )
        results.append(result)

    return results


def save_summary_csv(results: list[BacktestResult]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "backtest_summary.csv"
    fields = [
        "strategy", "initial_equity", "final_equity", "total_pnl", "pnl_pct",
        "sharpe_ratio", "sortino_ratio", "max_drawdown_pct", "volatility_pct",
        "n_fills", "fill_rate_pct", "n_submitted", "n_cancelled",
        "mean_abs_inventory", "max_abs_inventory", "spread_captured",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            m = r.metrics
            writer.writerow({
                "strategy": m.strategy_name,
                "initial_equity": float(m.initial_equity),
                "final_equity": float(m.final_equity),
                "total_pnl": float(m.total_pnl),
                "pnl_pct": m.pnl_pct,
                "sharpe_ratio": m.sharpe_ratio,
                "sortino_ratio": m.sortino_ratio,
                "max_drawdown_pct": m.max_drawdown_pct,
                "volatility_pct": m.volatility_pct,
                "n_fills": m.n_fills,
                "fill_rate_pct": m.fill_rate_pct,
                "n_submitted": m.n_submitted,
                "n_cancelled": m.n_cancelled,
                "mean_abs_inventory": m.mean_abs_inventory,
                "max_abs_inventory": m.max_abs_inventory,
                "spread_captured": float(m.spread_captured),
            })
    print(f"Saved summary CSV → {path}")
    return path


def generate_plots(results: list[BacktestResult]) -> None:
    print("Generating plots...")
    for result in results:
        plot_equity_curve(result.equity_curve, result.strategy_name)
        plot_fill_distribution(result)
    plot_strategy_comparison(results)
    print(f"Plots saved to {RESULTS_DIR}/plots/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=3600.0,
                        help="Simulation duration in seconds (default: 3600)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    results = run_all(duration_seconds=args.duration, seed=args.seed)
    save_summary_csv(results)
    generate_plots(results)

    print("\n=== Final Results ===")
    for r in results:
        print(r.metrics)


if __name__ == "__main__":
    main()
