# Limit Order Book Simulator

[![CI](https://github.com/Parakh20/limit-order-book-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/Parakh20/limit-order-book-simulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A single-symbol limit order book (LOB) matching engine in Python, plus an
event-driven backtesting pipeline for market-making and directional
strategies and a Streamlit dashboard.

## Features

**Matching engine** (`core/`)
- Price levels stored as `SortedDict[Decimal, deque[Order]]`: O(log n) access
  to the best price and O(1) FIFO within a level.
- An `order_index` dict gives O(1) cancel and modify.
- Price-time priority for limit and market orders.
- `modify_order` keeps time priority when quantity decreases and gives it up
  when quantity increases.
- All arithmetic uses `Decimal`. There are no floats in the matching path.

**Synthetic market data** (`data/generator.py`)
- A GBM mid-price with configurable drift and volatility, plus bid-ask spread.
- Poisson order arrivals and a mix of informed and noise traders.

**Strategies** (`strategies/`)
- **Avellaneda-Stoikov (2008)** market maker: inventory-adjusted reservation
  price, closed-form optimal spread, rolling sigma estimate, and hard
  inventory limits.
- **Random** market-making baseline that quotes around the mid with no
  inventory control.
- **EMA-crossover momentum** baseline that sends market orders on
  fast/slow EMA signals.

**Backtesting** (`backtest/`)
- An event-driven replay engine that feeds the tick stream through the LOB and
  calls the strategy at a configurable interval.
- It routes both maker fills (an external taker hits a strategy order) and
  taker fills (a strategy market order).
- Metrics: P&L, annualized Sharpe and Sortino, max drawdown, fill rate,
  inventory statistics and spread captured.

**Visualisation** (`visualisation/plots.py`, `dashboard/app.py`)
- matplotlib equity, fill and strategy-comparison charts.
- A Streamlit dashboard with a saved-results view and a live-simulation mode
  with adjustable parameters.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/Parakh20/limit-order-book-simulator.git
cd limit-order-book-simulator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest                                          # 74 tests
python -m scripts.run_backtest --duration 3600  # full backtest: writes results/*.csv + results/plots/
python -m benchmark.latency                     # matching-engine latency benchmark: writes results/benchmark_latency.csv
streamlit run dashboard/app.py                  # dashboard
```

`run_backtest` takes `--duration` (simulated seconds, default 3600) and
`--seed`. Each run regenerates the files under `results/`.

## Tests

```bash
pytest --cov=core --cov=backtest --cov=strategies --cov-report=term-missing
```

There are 74 tests covering orders, the order book, trades, the data
generator, strategies, the backtest engine and the latency benchmark. Line
coverage is 88% over `core/`, `backtest/` and `strategies/`, and 98% for
`core/order_book.py`. CI runs the suite plus a short backtest on every push.

## Benchmark results

Measured with `python -m benchmark.latency` on a 13th Gen Intel Core
i5-13500H. The raw numbers are in
[`results/benchmark_latency.csv`](results/benchmark_latency.csv).

| Operation | N | Mean latency | p99 latency | Throughput |
|---|---|---|---|---|
| insertion | 100,000 | 1.66 µs | 2.86 µs | ~602,000 ops/sec |
| matching (crossing) | 100,000 | 3.20 µs | 5.29 µs | ~313,000 ops/sec |
| cancel | 100,000 | 0.31 µs | 0.65 µs | ~3,194,000 ops/sec |

Latency depends heavily on machine load. On a heavily loaded machine, means
can be several times higher.

## Backtest output

`results/backtest_summary.csv` and `results/plots/` hold the output of a
committed sample run of all three strategies.

![Strategy comparison](results/plots/strategy_comparison.png)

The strategies are reference implementations on synthetic data. They are not
tuned for profit, and none of them is profitable in the sample run. Sharpe and
Sortino are annualized from short, high-frequency equity snapshots, so their
magnitudes are not meaningful for a one-hour run. Use them to compare
strategies with each other.

## Project structure

```
core/             matching engine: order, order_book, trade
data/             synthetic tick generator (GBM + Poisson arrivals)
strategies/       base class, Avellaneda-Stoikov, random, momentum
backtest/         replay engine + metrics
visualisation/    matplotlib charts
dashboard/        Streamlit app
benchmark/        matching-engine latency benchmark
scripts/          run_backtest.py entry point
tests/            pytest suite
results/          benchmark CSV, backtest summary CSV, plots
docs/plans/       original implementation plan (design notes)
```

## License

[MIT](LICENSE) © 2026 Parakh Sharma
