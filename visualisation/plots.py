"""Visualisation utilities: order book depth charts + strategy P&L plots.

Produces publication-quality matplotlib/plotly figures from BacktestResult
objects. All functions save PNGs to results/plots/ and return the figure.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

if TYPE_CHECKING:
    from backtest.engine import BacktestResult
    from backtest.metrics import BacktestMetrics, EquitySnapshot
    from core.order_book import OrderBook

PLOT_DIR = Path(__file__).resolve().parent.parent / "results" / "plots"
STYLE = "dark_background"

# Colour palette
COLORS = {
    "bid": "#00C896",   # emerald green
    "ask": "#FF4D6D",   # rose red
    "equity": "#7EB8F7",  # sky blue
    "pnl": "#FFD166",    # amber
    "inventory": "#B4A7E5",  # soft purple
    "neutral": "#9E9E9E",
}


def _save(fig: plt.Figure, name: str) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ------------------------------------------------------------------ #
# Order book depth chart                                             #
# ------------------------------------------------------------------ #
def plot_order_book_depth(
    book: "OrderBook",
    n_levels: int = 20,
    title: str = "Order Book Depth",
) -> plt.Figure:
    """Cumulative depth chart: bids on the left, asks on the right."""
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))

        bids = book.bid_depth(n_levels)  # [(price, cumqty), ...]
        asks = book.ask_depth(n_levels)

        if bids:
            bid_prices = [float(p) for p, _ in bids]
            bid_qtys = [float(q) for _, q in bids]
            ax.barh(bid_prices, bid_qtys, height=float(book.spread or Decimal("0.5")) * 0.8,
                    color=COLORS["bid"], alpha=0.7, label="Bids")

        if asks:
            ask_prices = [float(p) for p, _ in asks]
            ask_qtys = [float(q) for _, q in asks]
            ax.barh(ask_prices, [-q for q in ask_qtys],
                    height=float(book.spread or Decimal("0.5")) * 0.8,
                    color=COLORS["ask"], alpha=0.7, label="Asks")

        if book.mid_price:
            ax.axhline(float(book.mid_price), color="white", linestyle="--",
                       linewidth=1, label=f"Mid {float(book.mid_price):,.2f}")

        ax.set_xlabel("Cumulative Quantity", color="white")
        ax.set_ylabel("Price", color="white")
        ax.set_title(title, color="white", fontsize=14)
        ax.legend(loc="upper right")
        ax.tick_params(colors="white")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(x):.2f}"))
        fig.patch.set_facecolor("#1E1E2E")
        ax.set_facecolor("#1E1E2E")

    return _save(fig, "order_book_depth")


# ------------------------------------------------------------------ #
# Equity curve                                                       #
# ------------------------------------------------------------------ #
def plot_equity_curve(
    equity_curve: list["EquitySnapshot"],
    strategy_name: str,
) -> plt.Figure:
    """Plot total equity over time."""
    with plt.style.context(STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1]})

        ts = [s.timestamp / 1000.0 for s in equity_curve]  # seconds
        equity = [float(s.total_equity) for s in equity_curve]
        inventory = [float(s.inventory) for s in equity_curve]
        initial = equity[0] if equity else 1.0

        # Equity
        ax1.plot(ts, equity, color=COLORS["equity"], linewidth=1.5,
                 label="Total Equity")
        ax1.axhline(initial, color=COLORS["neutral"], linestyle=":", linewidth=1,
                    label=f"Initial ${initial:,.0f}")
        ax1.fill_between(ts, initial, equity,
                          where=[e >= initial for e in equity],
                          alpha=0.15, color=COLORS["equity"])
        ax1.fill_between(ts, initial, equity,
                          where=[e < initial for e in equity],
                          alpha=0.15, color=COLORS["ask"])
        ax1.set_ylabel("Equity ($)", color="white")
        ax1.set_title(f"{strategy_name} — Equity & Inventory", color="white", fontsize=14)
        ax1.legend(loc="upper left")
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

        # Inventory
        ax2.fill_between(ts, 0, inventory, color=COLORS["inventory"], alpha=0.7)
        ax2.axhline(0, color="white", linewidth=0.5)
        ax2.set_xlabel("Time (seconds)", color="white")
        ax2.set_ylabel("Inventory", color="white")

        for ax in (ax1, ax2):
            ax.tick_params(colors="white")
            ax.set_facecolor("#1E1E2E")
        fig.patch.set_facecolor("#1E1E2E")
        fig.tight_layout()

    return _save(fig, f"equity_{strategy_name.replace(' ', '_')}")


# ------------------------------------------------------------------ #
# Strategy comparison                                                #
# ------------------------------------------------------------------ #
def plot_strategy_comparison(results: list["BacktestResult"]) -> plt.Figure:
    """Bar chart comparing key metrics across strategies."""
    names = [r.strategy_name for r in results]
    pnls = [float(r.metrics.total_pnl) for r in results]
    sharpes = [r.metrics.sharpe_ratio for r in results]
    fill_rates = [r.metrics.fill_rate_pct for r in results]
    max_dds = [r.metrics.max_drawdown_pct for r in results]

    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle("Strategy Comparison", color="white", fontsize=16)

        bar_colors = [COLORS["equity"], COLORS["pnl"], COLORS["inventory"],
                      COLORS["bid"]][:len(names)]

        datasets = [
            (axes[0, 0], "Total P&L ($)", pnls, True),
            (axes[0, 1], "Sharpe Ratio", sharpes, False),
            (axes[1, 0], "Fill Rate (%)", fill_rates, False),
            (axes[1, 1], "Max Drawdown (%)", max_dds, True),
        ]

        for ax, label, data, invert_color in datasets:
            colors = []
            for v in data:
                if invert_color:
                    colors.append(COLORS["equity"] if v >= 0 else COLORS["ask"])
                else:
                    colors.append(COLORS["equity"])
            bars = ax.bar(names, data, color=colors, alpha=0.85, edgecolor="none")
            ax.set_title(label, color="white")
            ax.tick_params(colors="white")
            ax.set_facecolor("#1E1E2E")
            ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)

            for bar, v in zip(bars, data):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (max(abs(d) for d in data) * 0.02 if data else 0.01),
                    f"{v:.2f}",
                    ha="center", va="bottom", color="white", fontsize=9,
                )

        fig.patch.set_facecolor("#1E1E2E")
        fig.tight_layout()

    return _save(fig, "strategy_comparison")


# ------------------------------------------------------------------ #
# Fill distribution                                                  #
# ------------------------------------------------------------------ #
def plot_fill_distribution(result: "BacktestResult") -> plt.Figure:
    """Histogram of fill prices vs mid-price at fill time."""
    fills = result.fills
    if not fills:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No fills", ha="center", va="center", color="white")
        return _save(fig, f"fills_{result.strategy_name}")

    with plt.style.context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        bid_prices = [float(f.price) for f in fills if f.side == "bid"]
        ask_prices = [float(f.price) for f in fills if f.side == "ask"]
        bid_qtys = [float(f.quantity) for f in fills if f.side == "bid"]
        ask_qtys = [float(f.quantity) for f in fills if f.side == "ask"]

        if bid_prices:
            ax1.hist(bid_prices, bins=30, color=COLORS["bid"], alpha=0.7, label="Bid fills")
        if ask_prices:
            ax1.hist(ask_prices, bins=30, color=COLORS["ask"], alpha=0.7, label="Ask fills")
        ax1.set_title(f"{result.strategy_name} — Fill Price Distribution", color="white")
        ax1.set_xlabel("Fill Price", color="white")
        ax1.set_ylabel("Count", color="white")
        ax1.legend()
        ax1.tick_params(colors="white")
        ax1.set_facecolor("#1E1E2E")

        # Cumulative fill volume over time
        ts = [f.timestamp / 1000.0 for f in fills]
        cum_vol = list(np.cumsum([float(f.quantity) for f in fills]))
        ax2.plot(ts, cum_vol, color=COLORS["equity"], linewidth=1.5)
        ax2.set_title("Cumulative Fill Volume", color="white")
        ax2.set_xlabel("Time (seconds)", color="white")
        ax2.set_ylabel("Cumulative Quantity", color="white")
        ax2.tick_params(colors="white")
        ax2.set_facecolor("#1E1E2E")

        fig.patch.set_facecolor("#1E1E2E")
        fig.tight_layout()

    return _save(fig, f"fills_{result.strategy_name.replace(' ', '_')}")
