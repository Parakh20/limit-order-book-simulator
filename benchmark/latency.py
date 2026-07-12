"""Throughput/latency benchmark for the core matching engine.

Measures three operations at increasing scale (N in {1e3, 1e4, 1e5}):

* insertion  -- resting (non-crossing) limit orders spread across price levels
* matching   -- crossing limit orders that immediately trade against a
                pre-populated book (worst-case matching-path cost)
* cancel     -- cancelling N previously-resting orders

Each operation is timed individually (not just "N orders in T seconds") so
we get real per-op latency percentiles, not just an average throughput
number that could hide tail latency.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from core.order import Order
from core.order_book import OrderBook

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
SCALES = (1_000, 10_000, 100_000)
BASE_PRICE = Decimal("100.00")
TICK = Decimal("0.01")


@dataclass
class BenchResult:
    operation: str
    n_orders: int
    mean_us: float
    p50_us: float
    p99_us: float
    throughput_ops_sec: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile of an already-sorted list."""
    if not sorted_values:
        return 0.0
    idx = min(int(len(sorted_values) * pct), len(sorted_values) - 1)
    return sorted_values[idx]


def _summarize(operation: str, n_orders: int, durations_s: list[float]) -> BenchResult:
    durations_us = sorted(d * 1_000_000 for d in durations_s)
    total_s = sum(durations_s)
    return BenchResult(
        operation=operation,
        n_orders=n_orders,
        mean_us=sum(durations_us) / len(durations_us),
        p50_us=_percentile(durations_us, 0.50),
        p99_us=_percentile(durations_us, 0.99),
        throughput_ops_sec=n_orders / total_s if total_s > 0 else float("inf"),
    )


def benchmark_insertion(n: int) -> BenchResult:
    """Resting (non-crossing) limit orders: half bids below mid, half asks above.

    Spread across many distinct price levels so this exercises SortedDict
    insertion (new price levels), not just repeated appends to one deque.
    """
    book = OrderBook()
    durations: list[float] = []
    for i in range(n):
        if i % 2 == 0:
            side, price = "bid", BASE_PRICE - TICK * (i % 500 + 1)
        else:
            side, price = "ask", BASE_PRICE + TICK * (i % 500 + 1)
        order = Order.create(side, "limit", quantity="1", price=price, trader_id="bench")
        start = time.perf_counter()
        book.add_limit_order(order)
        durations.append(time.perf_counter() - start)
    return _summarize("insertion", n, durations)


def benchmark_matching(n: int) -> BenchResult:
    """Crossing limit orders that trade immediately against a resting book.

    Pre-populates one resting ask per incoming bid so every order in the
    timed loop causes exactly one trade (the worst case for the matching
    walk, as opposed to resting orders which only touch one price level).
    """
    book = OrderBook()
    for i in range(n):
        ask = Order.create("ask", "limit", quantity="1", price=BASE_PRICE + TICK * (i % 500), trader_id="maker")
        book.add_limit_order(ask)

    durations: list[float] = []
    for i in range(n):
        bid = Order.create("bid", "limit", quantity="1", price=BASE_PRICE + TICK * (i % 500), trader_id="taker")
        start = time.perf_counter()
        book.add_limit_order(bid)
        durations.append(time.perf_counter() - start)
    return _summarize("matching", n, durations)


def benchmark_cancel(n: int) -> BenchResult:
    """Cancel N previously-resting orders (O(1) order_index lookup + deque removal)."""
    book = OrderBook()
    order_ids = []
    for i in range(n):
        side = "bid" if i % 2 == 0 else "ask"
        price = BASE_PRICE - TICK * (i % 500 + 1) if side == "bid" else BASE_PRICE + TICK * (i % 500 + 1)
        order = Order.create(side, "limit", quantity="1", price=price, trader_id="bench")
        book.add_limit_order(order)
        order_ids.append(order.order_id)

    durations: list[float] = []
    for order_id in order_ids:
        start = time.perf_counter()
        book.cancel_order(order_id)
        durations.append(time.perf_counter() - start)
    return _summarize("cancel", n, durations)


def run_all() -> list[BenchResult]:
    results: list[BenchResult] = []
    for n in SCALES:
        for bench_fn in (benchmark_insertion, benchmark_matching, benchmark_cancel):
            result = bench_fn(n)
            print(
                f"[{result.operation}] N={n:>7,}  "
                f"mean={result.mean_us:8.3f}us  p50={result.p50_us:8.3f}us  "
                f"p99={result.p99_us:8.3f}us  throughput={result.throughput_ops_sec:,.0f} ops/sec"
            )
            results.append(result)
    return results


def save_results(results: list[BenchResult]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "benchmark_latency.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["operation", "n_orders", "mean_us", "p50_us", "p99_us", "throughput_ops_sec"])
        for r in results:
            writer.writerow([r.operation, r.n_orders, r.mean_us, r.p50_us, r.p99_us, r.throughput_ops_sec])
    print(f"Saved benchmark results to {out_path}")
    return out_path


if __name__ == "__main__":
    all_results = run_all()
    save_results(all_results)
