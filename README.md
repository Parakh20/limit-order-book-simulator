# limit order book simulator

A single-symbol limit order book matching engine in Python, extended with
a complete backtesting pipeline for market-making and directional strategies.

## What's implemented

### Core matching engine
- `core/order.py`, `core/order_book.py`, `core/trade.py` — the matching engine:
  `SortedDict[Decimal, deque[Order]]` price levels (O(log n) best-price access,
  O(1) FIFO within a level), an `order_index` dict for O(1) cancel/modify,
  price-time priority matching for both limit and market orders, and
  `modify_order` semantics that correctly preserve time priority on quantity
  decrease but forfeit it on quantity increase. All arithmetic is `Decimal`
  — no floats in the matching path.

### Synthetic data generation
- `data/generator.py` — GBM-driven tick data generator: configurable drift,
  volatility, bid-ask spread, order arrival rate (Poisson), informed/noise
  trader mix. Produces `OrderEvent` objects for backtest replay.

### Strategies
- `strategies/market_maker.py` — **Avellaneda-Stoikov** (2008) optimal
  market-making strategy: inventory-adjusted reservation price, closed-form
  optimal spread formula, rolling σ estimate, hard inventory limits.
- `strategies/random_strategy.py` — Random baseline: quotes random bid/ask
  around mid, no inventory management.
- `strategies/momentum_strategy.py` — EMA crossover momentum baseline:
  market orders on fast/slow EMA signal.

### Backtest engine
- `backtest/engine.py` — Event-driven replay engine: feeds the external tick
  stream through the LOB while the strategy quotes at configurable intervals.
  Correctly routes maker fills (external taker hits strategy resting order)
  and taker fills (strategy's market order hits book).
- `backtest/metrics.py` — Computes Sharpe, Sortino, max drawdown, fill rate,
  inventory statistics, and spread captured from equity curve snapshots.

### Visualisation & dashboard
- `visualisation/plots.py` — Dark-themed matplotlib charts: order book depth,
  equity curves, strategy comparison bar charts, fill distributions.
- `dashboard/app.py` — Streamlit app: saved-results view and live simulation
  mode with configurable GBM/strategy parameters.

### Core benchmark
- `benchmark/latency.py` — throughput/latency benchmark for the matching
  engine at N ∈ {1,000 / 10,000 / 100,000} orders.

## Core engine benchmark results

Measured on 13th Gen Intel i5-13500H; see `results/benchmark_latency.csv`.

| Operation | N | Mean latency | p99 latency | Throughput |
|---|---|---|---|---|
| insertion | 100,000 | 1.66 μs | 2.86 μs | ~602,000 ops/sec |
| matching (crossing) | 100,000 | 3.20 μs | 5.29 μs | ~313,000 ops/sec |
| cancel | 100,000 | 0.31 μs | 0.65 μs | ~3,194,000 ops/sec |

## Tests

37 tests, 96% coverage on core matching engine. Run with:

```bash
pytest --cov=core --cov=benchmark
```

## Setup & run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run core engine benchmark
python -m benchmark.latency

# Run full backtest (generates results/backtest_summary.csv + plots)
python -m scripts.run_backtest --duration 3600

# Launch Streamlit dashboard
streamlit run dashboard/app.py
```

## Architecture

```
core/             # matching engine (order, order_book, trade)
data/             # synthetic tick data generator (GBM + Poisson arrival)
strategies/       # base, Avellaneda-Stoikov, random, momentum
backtest/         # engine + metrics (Sharpe, Sortino, fill rate, etc.)
visualisation/    # matplotlib charts
dashboard/        # Streamlit app
benchmark/        # latency micro-benchmark
scripts/          # run_backtest.py entry point
results/          # benchmark_latency.csv, backtest_summary.csv, plots/
```
