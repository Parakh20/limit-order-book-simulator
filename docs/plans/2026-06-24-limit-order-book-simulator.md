# Implementation Plan — Limit Order Book Simulator

Date: 2026-06-24
Author: autonomous quant-dev
Repo: `limit_order_book_simulator/`

## Goal

A production-quality limit order book (LOB) matching engine in Python with
price-time priority, `Decimal` precision, O(log n) price levels, O(1) cancel;
plus real Binance data ingestion (with deterministic synthetic fallback),
market-making (Avellaneda-Stoikov) + momentum + random strategies, a backtest
engine with fees/PnL, metrics, matplotlib visualisations, a latency benchmark
harness, and a Streamlit dashboard.

## Engineering rules

- Strict TDD: failing test (RED) -> minimal impl (GREEN) -> refactor -> commit.
- `decimal.Decimal` for ALL price/qty arithmetic in the engine. No float in matching.
- `sortedcontainers.SortedDict` for price levels. O(1) cancel via `order_index` dict.
- Small focused files. Each module runnable via `if __name__ == "__main__":`.
- Conventional commits. No attribution lines. Commit working increments frequently.
- Tests never hit the network (use synthetic data).
- Target 80%+ coverage on core engine logic.

## Environment

- venv at `.venv/` (PEP 668 blocks system pip). Use `.venv/bin/pip`, `.venv/bin/python`.
- Deps: numpy, pandas, matplotlib, requests (system has them but pin in venv),
  sortedcontainers, pyarrow, plotly, streamlit, pytest, pytest-cov.

---

## STEP 0 — Bootstrap  ✅ tracked here

- [x] Inspect repo + toolchain.
- [x] Create `.venv`.
- [x] Scaffold directory tree + `__init__.py` files.
- [x] Write `.gitignore`.
- [x] Write this plan.
- [ ] `requirements.txt` with pinned versions from venv.
- [ ] Commit: `docs: add implementation plan and project scaffold`.

## STEP 1 — core/order.py (`Order`)

- [ ] RED: test Order construction, `remaining` property, side/type validation.
- [ ] GREEN: `Order` dataclass — fields per spec, `__post_init__` validation,
      `remaining` property, factory `Order.create(...)` assigning uuid4 hex id.
- [ ] Smoke: `python -m core.order`.
- [ ] Commit: `feat: add Order dataclass with validation`.

## STEP 2 — core/trade.py (`Trade`, `TradeLog`)

- [ ] RED: test Trade fields; TradeLog add + to_dataframe.
- [ ] GREEN: `Trade` dataclass; `TradeLog` wrapper (`add`, `to_dataframe`, `__len__`).
- [ ] Smoke + commit: `feat: add Trade and TradeLog`.

## STEP 3 — core/order_book.py (`OrderBook`) — hardest

- [ ] RED tests (one per behaviour):
      single match; partial fill across multiple levels; market order walks book;
      no-cross resting; price priority; time priority FIFO; cancel missing/filled
      -> False; modify reduce keeps priority; modify increase loses priority;
      empty-book market order -> 0 fills; crossed limit -> immediate match;
      best_bid/ask/mid/spread; bid_depth/ask_depth; invariant checker.
- [ ] GREEN: implement `OrderBook`:
      - `bids`/`asks` SortedDict(price->deque[Order]); `order_index` dict.
      - `add_limit_order`, `add_market_order`, `cancel_order`, `modify_order`.
      - properties `best_bid/best_ask/mid_price/spread`, `bid_depth/ask_depth`.
      - `_check_invariants` guarded by `debug` flag.
      - Trades emitted at MAKER price; FIFO within level; clean empty levels.
- [ ] Refactor for clarity; keep file <800 lines (split helpers if needed).
- [ ] Smoke + commit: `feat: add OrderBook matching engine (price-time priority)`.

## STEP 4 — core/exchange.py (`Exchange`)

- [ ] RED: submit routes limit/market, appends to TradeLog, monotonic ts.
- [ ] GREEN: `Exchange` wrapping one OrderBook + TradeLog.
- [ ] Smoke + commit: `feat: add Exchange wrapper`.

## STEP 5 — data layer (fetcher + replayer)

- [ ] RED: synthetic trades schema deterministic with seed; replayer ordering.
- [ ] GREEN:
      - `data/fetcher.py`: `fetch_depth_snapshot`, `fetch_agg_trades`,
        `fetch_klines` (requests + status check + backoff, parquet cache via
        pyarrow); `generate_synthetic_trades` (seeded GBM, same schema).
      - `data/replayer.py`: `TickReplayer` yielding events in ts order;
        speed config (instant for backtests).
- [ ] Smoke: fetch real Binance depth once (best-effort, network); synthetic always.
- [ ] Commit: `feat: add Binance fetcher (synthetic fallback) and tick replayer`.

## STEP 6 — strategies

- [ ] RED: base ABC contract; MM quotes around reservation price; momentum signal;
      random determinism.
- [ ] GREEN:
      - `base_strategy.py`: `Strategy` ABC + `LOBState` dataclass.
      - `market_maker.py`: `InventoryAwareMarketMaker` (A-S r & delta, skew,
        rolling sigma, Decimal quantize to tick).
      - `momentum.py`: `MomentumTaker`.
      - `random_strategy.py`: `RandomStrategy` (seeded).
- [ ] Smoke + commit: `feat: add strategies (A-S market maker, momentum, random)`.

## STEP 7 — backtest engine + metrics

- [ ] RED: engine runs a tiny tick stream, applies fees, tracks PnL/inventory;
      metrics pure functions (Sharpe, drawdown, fill rate, spread captured...).
- [ ] GREEN:
      - `backtest/engine.py`: `BacktestEngine.run`, `BacktestResult` (DataFrame log).
        Maker rebate -0.01%, taker fee +0.04% per fill.
      - `backtest/metrics.py`: realized/unrealized/total PnL, Sharpe, max drawdown,
        fill rate, avg spread captured, inventory stats, % time at max inv,
        quote uptime, adverse selection.
- [ ] Smoke + commit: `feat: add backtest engine and metrics`.

## STEP 8 — visualisation/plots.py

- [ ] Functions returning matplotlib Figure + `save(path)`:
      depth snapshot; PnL+inventory; spread captured/quoted/market;
      inventory with breach zones; fill rate by offset; benchmark bar chart.
- [ ] Smoke (Agg backend) + commit: `feat: add matplotlib visualisations`.

## STEP 9 — benchmark/latency.py

- [ ] `timeit` + `tracemalloc`: insertion throughput N in {1e3,1e4,1e5};
      matching throughput; cancel throughput (O(1) validation);
      full-sim ticks/sec on ~1 day synthetic. Save `results/benchmark.json`.
- [ ] Smoke + commit: `feat: add latency/throughput benchmark harness`.

## STEP 10 — dashboard/app.py + README + final run

- [ ] Streamlit app: depth chart, price+quotes overlay, live metrics, speed
      control, run-backtest button, results tab. `--smoke` import/construct check.
- [ ] README: what/architecture/setup/usage + real backtest & benchmark numbers.
- [ ] Final: full pytest + coverage, run benchmark, run a backtest, capture numbers
      into README and `results/`.
- [ ] Commit: `feat: add Streamlit dashboard`, `docs: README with results`,
      `chore: capture backtest + benchmark results`.

---

## Risk register

- Network flakiness on Binance -> synthetic fallback keeps pipeline deterministic.
- Decimal/float boundary bugs -> convert to float only at viz/metrics edge.
- A-S parameter scaling -> use rolling sigma + sane defaults; validate quotes sane.
- matplotlib in headless env -> force `Agg` backend in plots + tests.
- Streamlit import cost -> `--smoke` path avoids launching server.
