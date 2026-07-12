"""Streamlit dashboard for the Limit Order Book Simulator.

Provides two views:
1. **Live Simulation** — run a fresh backtest from configurable parameters
   and display results in real-time.
2. **Saved Results** — load the pre-computed backtest_summary.csv and show
   comparison metrics and charts.

Run with:
    streamlit run dashboard/app.py
from the project root (with .venv activated).
"""

from __future__ import annotations

import csv
import sys
import time
from decimal import Decimal
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# ------------------------------------------------------------------ #
# Page config                                                         #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="LOB Simulator — Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ #
# Custom CSS                                                          #
# ------------------------------------------------------------------ #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border: 1px solid #444;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1rem;
    }
    .strategy-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .positive { color: #00C896; }
    .negative { color: #FF4D6D; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ #
# Sidebar                                                            #
# ------------------------------------------------------------------ #
with st.sidebar:
    st.title("⚙️ Configuration")
    mode = st.radio("Mode", ["📂 Saved Results", "▶️ Run Simulation"], index=0)

    st.divider()

    if mode == "▶️ Run Simulation":
        st.subheader("Simulation Parameters")
        duration = st.slider("Duration (seconds)", 60, 7200, 1800, 60)
        seed = st.number_input("RNG Seed", value=42, step=1)
        gbm_s0 = st.number_input("Initial Price ($)", value=50000.0, step=1000.0)
        gbm_sigma = st.slider("Annual Volatility (%)", 10, 200, 80, 5) / 100.0
        spread_bps = st.slider("Market Spread (bps)", 1, 50, 2)
        order_rate = st.slider("Order Rate (per sec)", 1, 20, 8)

        st.divider()
        st.subheader("A-S Strategy")
        gamma = st.slider("Risk Aversion (γ)", 0.01, 1.0, 0.1, 0.01)
        kappa = st.slider("Arrival Intensity (κ)", 0.5, 5.0, 1.5, 0.1)

        run_btn = st.button("🚀 Run Backtest", type="primary", use_container_width=True)
    else:
        run_btn = False

# ------------------------------------------------------------------ #
# Main content                                                       #
# ------------------------------------------------------------------ #
st.title("📈 Limit Order Book Simulator")
st.markdown("*Price-time priority LOB engine + Avellaneda-Stoikov market-making strategy*")

if mode == "📂 Saved Results":
    # -------- Load saved results --------
    summary_path = RESULTS_DIR / "backtest_summary.csv"
    if not summary_path.exists():
        st.info(
            "No saved results found. Run:\n\n"
            "```bash\npython -m scripts.run_backtest\n```\n\n"
            "Or switch to **▶️ Run Simulation** mode in the sidebar."
        )
        st.stop()

    df = pd.read_csv(summary_path)

    st.subheader("Strategy Comparison")

    # Metric cards
    cols = st.columns(len(df))
    strategy_colors = {"avellaneda_stoikov": "#7EB8F7", "random_mm": "#FFD166", "momentum": "#B4A7E5"}
    for col, row in zip(cols, df.itertuples()):
        color = strategy_colors.get(row.strategy, "#9E9E9E")
        pnl = float(row.total_pnl)
        pnl_str = f"${pnl:+,.2f}"
        pnl_color = "#00C896" if pnl >= 0 else "#FF4D6D"
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                <b style="color:{color}">{row.strategy.replace('_', ' ').title()}</b><br/>
                <span style="font-size:1.6rem;color:{pnl_color};font-weight:700">{pnl_str}</span><br/>
                <span style="font-size:0.85rem;color:#aaa">Total P&L</span><br/><br/>
                <b>Sharpe</b>: {row.sharpe_ratio:.3f} &nbsp; <b>Max DD</b>: {row.max_drawdown_pct:.1f}%<br/>
                <b>Fills</b>: {int(row.n_fills):,} ({row.fill_rate_pct:.1f}% fill rate)<br/>
                <b>Max Inv</b>: {row.max_abs_inventory:.4f}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # Bar chart comparison
    fig_bar = go.Figure()
    metrics_to_plot = ["sharpe_ratio", "pnl_pct", "fill_rate_pct", "max_drawdown_pct"]
    metric_labels = {
        "sharpe_ratio": "Sharpe Ratio",
        "pnl_pct": "P&L (%)",
        "fill_rate_pct": "Fill Rate (%)",
        "max_drawdown_pct": "Max Drawdown (%)",
    }
    tab_names = [metric_labels[m] for m in metrics_to_plot]
    tabs = st.tabs(tab_names)

    for tab, metric in zip(tabs, metrics_to_plot):
        with tab:
            colors_list = [strategy_colors.get(s, "#9E9E9E") for s in df["strategy"]]
            fig = go.Figure(
                go.Bar(
                    x=df["strategy"].str.replace("_", " ").str.title(),
                    y=df[metric],
                    marker_color=colors_list,
                    marker_line_width=0,
                    text=[f"{v:.3f}" for v in df[metric]],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title=metric_labels[metric],
                plot_bgcolor="#1E1E2E",
                paper_bgcolor="#1E1E2E",
                font=dict(color="white"),
                xaxis=dict(gridcolor="#333"),
                yaxis=dict(gridcolor="#333"),
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

    # Data table
    st.subheader("Full Metrics Table")
    display_cols = [
        "strategy", "total_pnl", "pnl_pct", "sharpe_ratio", "sortino_ratio",
        "max_drawdown_pct", "n_fills", "fill_rate_pct", "spread_captured",
        "mean_abs_inventory", "max_abs_inventory",
    ]
    display_df = df[display_cols].copy()
    display_df.columns = [c.replace("_", " ").title() for c in display_cols]
    st.dataframe(display_df.style.format({
        "Total Pnl": "${:+,.2f}",
        "Pnl Pct": "{:.2f}%",
        "Sharpe Ratio": "{:.3f}",
        "Sortino Ratio": "{:.3f}",
        "Max Drawdown Pct": "{:.1f}%",
        "Fill Rate Pct": "{:.1f}%",
        "Spread Captured": "${:+,.4f}",
    }), use_container_width=True)

    # Plots from disk
    plot_dir = RESULTS_DIR / "plots"
    if plot_dir.exists():
        st.subheader("Generated Plots")
        plots = sorted(plot_dir.glob("*.png"))
        if plots:
            plot_tabs = st.tabs([p.stem.replace("_", " ").title() for p in plots])
            for tab, plot_path in zip(plot_tabs, plots):
                with tab:
                    st.image(str(plot_path), use_container_width=True)

elif mode == "▶️ Run Simulation" and run_btn:
    with st.spinner("Running backtest simulation..."):
        try:
            from data.generator import GBMParams, MarketParams, generate_tick_stream
            from strategies.market_maker import AvellanedaStoikov
            from strategies.random_strategy import RandomStrategy
            from strategies.momentum_strategy import MomentumStrategy
            from backtest.engine import run_backtest

            st.info(f"Generating {duration}s of synthetic data...")
            gbm = GBMParams(s0=gbm_s0, mu=0.0, sigma=gbm_sigma, dt_seconds=1.0, seed=seed)
            market = MarketParams(
                spread_bps=float(spread_bps),
                tick_size=0.50,
                order_rate_per_second=float(order_rate),
                cancel_prob=0.10,
                market_order_prob=0.08,
                size_mean=0.02,
                size_std=0.5,
                informed_fraction=0.10,
            )
            events = generate_tick_stream(gbm, market, duration_seconds=float(duration))
            st.success(f"Generated {len(events):,} order events.")

            strategies_to_run = [
                AvellanedaStoikov(
                    trader_id="avellaneda_stoikov",
                    gamma=gamma, kappa=kappa,
                    order_qty=Decimal("0.01"),
                    session_duration_ms=float(duration) * 1000.0,
                    tick_size=Decimal("0.50"),
                    initial_cash=Decimal("100_000"),
                ),
                RandomStrategy(
                    trader_id="random_mm",
                    order_qty=Decimal("0.01"), spread_bps=20.0,
                    tick_size=Decimal("0.50"), seed=seed,
                    initial_cash=Decimal("100_000"),
                ),
                MomentumStrategy(
                    trader_id="momentum",
                    order_qty=Decimal("0.01"),
                    initial_cash=Decimal("100_000"),
                ),
            ]

            results = []
            progress = st.progress(0)
            for i, strategy in enumerate(strategies_to_run):
                st.write(f"Running {strategy.trader_id}...")
                result = run_backtest(strategy=strategy, events=events,
                                      record_every=20, step_interval_ms=1000.0)
                results.append(result)
                progress.progress((i + 1) / len(strategies_to_run))

            st.success("✅ Backtest complete!")

            # Display results
            cols = st.columns(len(results))
            for col, result in zip(cols, results):
                m = result.metrics
                pnl_color = "green" if float(m.total_pnl) >= 0 else "red"
                with col:
                    st.metric(
                        label=m.strategy_name.replace("_", " ").title(),
                        value=f"${float(m.total_pnl):+,.2f}",
                        delta=f"Sharpe {m.sharpe_ratio:.3f}",
                    )

            # Equity curves
            st.subheader("Equity Curves")
            strategy_colors = {
                "avellaneda_stoikov": "#7EB8F7",
                "random_mm": "#FFD166",
                "momentum": "#B4A7E5",
            }
            fig = go.Figure()
            for result in results:
                ts = [s.timestamp / 1000.0 for s in result.equity_curve]
                eq = [float(s.total_equity) for s in result.equity_curve]
                fig.add_trace(go.Scatter(
                    x=ts, y=eq,
                    mode="lines",
                    name=result.strategy_name.replace("_", " ").title(),
                    line=dict(color=strategy_colors.get(result.strategy_name, "#9E9E9E"), width=2),
                ))
            fig.update_layout(
                title="Strategy Equity Curves",
                xaxis_title="Time (seconds)",
                yaxis_title="Equity ($)",
                plot_bgcolor="#1E1E2E",
                paper_bgcolor="#1E1E2E",
                font=dict(color="white"),
                xaxis=dict(gridcolor="#333"),
                yaxis=dict(gridcolor="#333"),
                height=500,
                legend=dict(bgcolor="#1E1E2E"),
            )
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Backtest failed: {e}")
            import traceback
            st.code(traceback.format_exc())

else:
    if mode == "▶️ Run Simulation":
        st.info("👈 Configure parameters in the sidebar and click **Run Backtest**.")
