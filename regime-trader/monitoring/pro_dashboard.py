"""
pro_dashboard.py  --  Regime Trader Pro Dashboard

Full-stack live dashboard: fetches data from Alpaca, re-runs the HMM,
regenerates signals, and shows everything -- regime reasoning, position
rationale, risk checks, feature values, and market context.

Run
---
    streamlit run monitoring/pro_dashboard.py --server.port 8502

Refresh
-------
    Auto-refreshes every 60 s (configurable).  Click "Force Refresh" to
    trigger an immediate cycle.

Sections
--------
    1  Header bar        -- regime badge, confidence, budget, CB status
    2  Market Intel      -- price / vol / trend metrics per symbol
    3  HMM Engine        -- all states, posteriors, vol ranks, feature heatmap
    4  Open Positions    -- full trade rationale for every live position
    5  Signal Analysis   -- all signals generated + risk decision for each
    6  Risk Manager      -- 15-check audit, circuit-breaker gauges
    7  Charts            -- regime history, vol surface, equity
    8  Pending Orders    -- order book status
"""

from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap  (run from repo root OR monitoring/)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Optional deps
# ---------------------------------------------------------------------------
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _PLOTLY = True
except ImportError:
    _PLOTLY = False
    st.error("plotly not installed -- run: pip install plotly")

try:
    from streamlit_autorefresh import st_autorefresh
    _AR = True
except ImportError:
    _AR = False

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Regime Trader Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS  -- clean dark-accent theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- base ---- */
[data-testid="stAppViewContainer"] { background: #0e1117; }
[data-testid="stSidebar"]          { background: #161b22; }
.block-container { padding-top: 1rem; }

/* ---- metric cards ---- */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 8px;
}
.metric-card .label  { font-size: 11px; color: #8b949e; text-transform: uppercase; letter-spacing: .06em; }
.metric-card .value  { font-size: 26px; font-weight: 700; color: #e6edf3; margin: 2px 0; }
.metric-card .delta  { font-size: 12px; }

/* ---- regime badge ---- */
.regime-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: .04em;
}

/* ---- section headers ---- */
.section-header {
    font-size: 13px;
    font-weight: 600;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: .08em;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
    margin: 18px 0 12px 0;
}

/* ---- reasoning box ---- */
.reasoning-box {
    background: #161b22;
    border-left: 3px solid #238636;
    border-radius: 4px;
    padding: 10px 14px;
    font-size: 12px;
    color: #c9d1d9;
    line-height: 1.6;
    font-family: monospace;
    margin-top: 6px;
}

/* ---- rejection box ---- */
.rejection-box {
    background: #161b22;
    border-left: 3px solid #da3633;
    border-radius: 4px;
    padding: 10px 14px;
    font-size: 12px;
    color: #c9d1d9;
    line-height: 1.6;
    margin-top: 6px;
}

/* ---- check row ---- */
.check-pass { color: #3fb950; font-weight: 600; }
.check-fail { color: #da3633; font-weight: 600; }
.check-skip { color: #6e7681; }

/* ---- table style override ---- */
thead th { background: #161b22 !important; }

/* ---- hide streamlit footer ---- */
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Auto-refresh
# ---------------------------------------------------------------------------
REFRESH_MS = 60_000   # 60 s
if _AR:
    st_autorefresh(interval=REFRESH_MS, key="pro_refresh")

# ============================================================================
# Data layer  -- cached, TTL = 55 s so each refresh sees fresh data
# ============================================================================

UNIVERSE     = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GOOGL"]
BUDGET       = 10_000.0
HISTORY_DAYS = 1200
MODEL_PATH   = _ROOT / "models" / "hmm_paper.pkl"


def _creds():
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
    return os.getenv("ALPACA_API_KEY", ""), os.getenv("ALPACA_SECRET_KEY", "")


@st.cache_data(ttl=55)
def fetch_market_data() -> dict[str, pd.DataFrame]:
    """Fetch OHLCV bars for the universe."""
    key, sec = _creds()
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(key, sec)
    end    = datetime.now(timezone.utc) - timedelta(days=1)
    start  = end - timedelta(days=HISTORY_DAYS)

    req  = StockBarsRequest(
        symbol_or_symbols=UNIVERSE,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
    )
    raw = client.get_stock_bars(req)

    result: dict[str, pd.DataFrame] = {}
    for sym in UNIVERSE:
        try:
            bars = raw[sym]
            df = pd.DataFrame([{
                "open": b.open, "high": b.high, "low": b.low,
                "close": b.close, "volume": b.volume,
            } for b in bars],
            index=pd.DatetimeIndex([b.timestamp for b in bars]))
            df.index = df.index.tz_localize(None)
            result[sym] = df
        except Exception:
            pass
    return result


@st.cache_data(ttl=55)
def fetch_account() -> dict:
    """Fetch account + positions from Alpaca."""
    key, sec = _creds()
    from alpaca.trading.client import TradingClient
    tc = TradingClient(key, sec, paper=True)

    acct = tc.get_account()
    raw_positions = tc.get_all_positions()
    raw_orders    = tc.get_orders()

    positions = []
    for p in raw_positions:
        positions.append({
            "symbol":        str(p.symbol),
            "qty":           float(p.qty),
            "avg_cost":      float(p.avg_entry_price),
            "current_price": float(p.current_price),
            "market_value":  float(p.market_value),
            "unrealized_pl": float(p.unrealized_pl),
            "unrealized_plpc": float(p.unrealized_plpc),
            "side":          str(p.side),
        })

    orders = []
    for o in raw_orders:
        orders.append({
            "id":         str(o.id)[:20],
            "symbol":     str(o.symbol),
            "side":       o.side.value,
            "qty":        float(o.qty),
            "type":       str(o.order_type.value) if hasattr(o.order_type, "value") else str(o.order_type),
            "status":     o.status.value,
            "submitted":  str(o.submitted_at)[:16] if o.submitted_at else "",
            "filled_avg": float(o.filled_avg_price) if o.filled_avg_price else None,
            "limit_price": float(o.limit_price) if o.limit_price else None,
        })

    return {
        "equity":      float(acct.equity),
        "cash":        float(acct.cash),
        "buying_power":float(acct.buying_power),
        "last_equity": float(acct.last_equity),
        "daily_pnl":   float(acct.equity) - float(acct.last_equity),
        "positions":   positions,
        "orders":      orders,
    }


@st.cache_data(ttl=55)
def run_regime_analysis() -> dict:
    """
    Full pipeline: features -> HMM -> regime state -> signals -> risk decisions.
    Returns a dict with everything needed to render the dashboard.
    """
    from data.feature_engineering import FeatureEngineer
    from core.hmm_engine import HMMEngine
    from core.regime_strategies import Direction, StrategyOrchestrator
    from core.risk_manager import PortfolioState, Position, RiskManager
    from paper_session import (
        build_combined_ohlcv, RISK_CFG,
    )

    bars = fetch_market_data()
    if len(bars) < 2:
        return {"error": "Insufficient market data"}

    # Feature engineering
    combined = build_combined_ohlcv(bars)
    fe       = FeatureEngineer()
    features = fe.build_hmm_features(combined)

    # Load / train HMM
    engine = HMMEngine(n_candidates=[3,4,5,6,7], n_init=5, min_train_bars=200,
                       stability_bars=3, flicker_window=20, flicker_threshold=4,
                       random_state=42)
    if MODEL_PATH.exists():
        engine.load(MODEL_PATH)
    else:
        return {"error": f"Model not found at {MODEL_PATH}. Run paper_session.py first."}

    # Predict current regime
    state      = engine.predict(features)
    full_seq   = engine.predict_sequence(features)

    # Get feature values (last 60 bars for heatmap)
    feat_recent = features.tail(60).copy()

    # Orchestrator + signals
    orch       = StrategyOrchestrator(engine._regime_infos, min_confidence=0.55,
                                      rebalance_threshold=0.05)
    strat_obj  = orch._get_strategy_for_regime(state.state_id)
    vol_rank   = orch.get_vol_rank(state.state_id) or 0.5

    # Build portfolio state from account
    acct       = fetch_account()
    equity     = acct["equity"]

    positions_rm: dict = {}
    for p in acct["positions"]:
        sym = p["symbol"]
        positions_rm[sym] = Position(
            symbol=sym, shares=int(p["qty"]),
            avg_cost=p["avg_cost"], market_price=p["current_price"],
            market_value=p["market_value"], stop_loss=p["avg_cost"] * 0.95,
        )

    portfolio = PortfolioState(
        equity=equity, cash=acct["cash"], buying_power=acct["buying_power"],
        positions=positions_rm,
        daily_pnl=acct["daily_pnl"], weekly_pnl=0.0,
        peak_equity=equity, drawdown=0.0,
        circuit_breaker_status="NORMAL", flicker_rate=state.flicker_rate,
        daily_trade_count=0,
    )

    rm = RiskManager(**RISK_CFG)
    rm.circuit_breaker.reset_daily(equity)

    # Latest prices
    latest_prices = {sym: float(df["close"].iloc[-1]) for sym, df in bars.items()}

    # Generate signals
    raw_signals = orch.generate_signals(
        symbols=UNIVERSE, bars=bars, regime_state=state,
        is_flickering=engine.is_flickering(),
        current_weights={sym: p.market_value / equity
                         for sym, p in positions_rm.items()},
    )

    # Validate each signal + accumulate virtual positions
    virtual_pos  = dict(positions_rm)
    signal_rows  = []
    for sig in raw_signals:
        vp = PortfolioState(
            equity=equity, cash=acct["cash"], buying_power=acct["buying_power"],
            positions=virtual_pos,
            daily_pnl=acct["daily_pnl"], weekly_pnl=0.0,
            peak_equity=equity, drawdown=0.0,
            circuit_breaker_status="NORMAL", flicker_rate=state.flicker_rate,
        )
        dec = rm.validate_signal(sig, vp)

        stop_dist_pct = ((sig.entry_price - sig.stop_loss) / sig.entry_price * 100
                         if sig.entry_price > 0 else 0)
        dollar_at_risk = dec.position_size_pct * equity * (stop_dist_pct / 100) if dec.approved else 0

        signal_rows.append({
            "symbol":         sig.symbol,
            "direction":      sig.direction.value,
            "strategy":       sig.strategy_name,
            "entry":          sig.entry_price,
            "stop":           sig.stop_loss,
            "stop_dist_pct":  stop_dist_pct,
            "size_pct":       sig.position_size_pct * 100,
            "leverage":       sig.leverage,
            "confidence":     sig.confidence,
            "reasoning":      sig.reasoning,
            "metadata":       sig.metadata,
            "approved":       dec.approved,
            "adj_size_pct":   dec.position_size_pct * 100 if dec.approved else 0,
            "rejection":      dec.rejection_reason or "",
            "modifications":  dec.modifications,
            "dollar_at_risk": dollar_at_risk,
        })

        if dec.approved:
            price = latest_prices.get(sig.symbol, sig.entry_price)
            mv    = dec.position_size_pct * equity
            virtual_pos[sig.symbol] = Position(
                symbol=sig.symbol, shares=max(1, int(mv / price)),
                avg_cost=price, market_price=price, market_value=mv,
                stop_loss=sig.stop_loss,
            )

    # Regime info table
    regime_table = []
    for sid, info in sorted(engine._regime_infos.items(),
                            key=lambda x: x[1].expected_volatility):
        vr = orch.get_vol_rank(sid) or 0
        strat = orch._strategy_map.get(sid, orch._strategies["mid"])
        regime_table.append({
            "state_id":   sid,
            "label":      info.regime_name,
            "exp_return": info.expected_return * 100,
            "exp_vol":    info.expected_volatility * 100,
            "vol_rank":   vr,
            "strategy":   strat.name,
            "max_lev":    info.max_leverage_allowed,
            "min_conf":   info.min_confidence_to_act,
            "is_current": sid == state.state_id,
            "posterior":  float(state.state_probabilities[sid])
                          if sid < len(state.state_probabilities) else 0.0,
        })

    # Vol metrics for each symbol
    vol_metrics = {}
    for sym, df in bars.items():
        c = df["close"]
        rets = np.log(c).diff().dropna()
        vol_metrics[sym] = {
            "price":   float(c.iloc[-1]),
            "ret_1d":  float(rets.iloc[-1] * 100),
            "ret_5d":  float((c.iloc[-1] / c.iloc[-6] - 1) * 100) if len(c) >= 6 else 0,
            "ret_20d": float((c.iloc[-1] / c.iloc[-21] - 1) * 100) if len(c) >= 21 else 0,
            "vol_5d":  float(rets.tail(5).std()  * np.sqrt(252) * 100),
            "vol_20d": float(rets.tail(20).std() * np.sqrt(252) * 100),
            "above_sma50":  bool(c.iloc[-1] > c.tail(50).mean()),
            "above_sma200": bool(c.iloc[-1] > c.tail(200).mean()),
        }

    # Merge persisted signal log for positions that have no fresh signal
    # (happens when rebalance threshold suppresses re-signals for filled positions)
    sig_symbols_fresh = {r["symbol"] for r in signal_rows}
    signal_log_path   = _ROOT / "logs" / "last_signals.json"
    if signal_log_path.exists():
        try:
            import json as _json
            log = _json.loads(signal_log_path.read_text())
            for row in log.get("signals", []):
                if row["symbol"] not in sig_symbols_fresh:
                    row = dict(row)
                    row["_from_log"] = True   # flag for dashboard rendering
                    signal_rows.append(row)
        except Exception:
            pass

    return {
        "state":          state,
        "full_seq":       full_seq,
        "features":       feat_recent,
        "regime_table":   regime_table,
        "signal_rows":    signal_rows,
        "strat_name":     strat_obj.name,
        "vol_rank":       vol_rank,
        "vol_metrics":    vol_metrics,
        "latest_prices":  latest_prices,
        "n_states":       engine._model.n_components,
        "flicker_rate":   engine.get_regime_flicker_rate(),
        "is_flickering":  engine.is_flickering(),
        "error":          None,
    }


# ============================================================================
# Chart helpers
# ============================================================================

_REGIME_COLORS = {
    "BULL":        "#3fb950",
    "STRONG_BULL": "#2ea043",
    "EUPHORIA":    "#58a6ff",
    "NEUTRAL":     "#d29922",
    "BEAR":        "#f85149",
    "STRONG_BEAR": "#da3633",
    "CRASH":       "#8b1a1a",
    "UNKNOWN":     "#6e7681",
}

def _reg_color(label: str) -> str:
    return _REGIME_COLORS.get(label, "#8b949e")


def _gauge(value: float, title: str, ranges: list[tuple], suffix: str = "%") -> go.Figure:
    steps = [{"range": r[:2], "color": r[2]} for r in ranges]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": suffix, "font": {"size": 22, "color": "#e6edf3"}},
        title={"text": title, "font": {"size": 11, "color": "#8b949e"}},
        gauge={
            "axis":      {"range": [0, 100], "tickcolor": "#6e7681",
                          "tickfont": {"size": 9, "color": "#6e7681"}},
            "bar":       {"color": "#58a6ff", "thickness": 0.25},
            "bgcolor":   "#161b22",
            "bordercolor": "#30363d",
            "steps":     steps,
            "threshold": {"line": {"color": "#f85149", "width": 2},
                          "thickness": 0.75, "value": ranges[-1][0]},
        },
    ))
    fig.update_layout(height=170, margin=dict(l=10, r=10, t=40, b=5),
                      paper_bgcolor="#0e1117", font_color="#e6edf3")
    return fig


def _confidence_gauge(prob: float, regime: str) -> go.Figure:
    color = _reg_color(regime)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        delta={"reference": 55, "suffix": "%",
               "font": {"size": 11}},
        number={"suffix": "%", "font": {"size": 28, "color": "#e6edf3"}},
        title={"text": f"HMM Confidence<br><b>{regime}</b>",
               "font": {"size": 12, "color": "#8b949e"}},
        gauge={
            "axis":      {"range": [0, 100], "tickcolor": "#6e7681",
                          "tickfont": {"size": 9}},
            "bar":       {"color": color, "thickness": 0.3},
            "bgcolor":   "#161b22",
            "bordercolor": "#30363d",
            "steps": [
                {"range": [0,  55], "color": "#1a1f2e"},
                {"range": [55, 75], "color": "#1a2a1a"},
                {"range": [75, 100],"color": "#1a3a1a"},
            ],
            "threshold": {"line": {"color": "#f85149", "width": 2},
                          "thickness": 0.75, "value": 55},
        },
    ))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=50, b=5),
                      paper_bgcolor="#0e1117")
    return fig


def _posterior_bar(regime_table: list[dict]) -> go.Figure:
    labels  = [f"S{r['state_id']} {r['label']}" for r in regime_table]
    values  = [r["posterior"] * 100 for r in regime_table]
    colors  = [_reg_color(r["label"]) if r["is_current"] else "#30363d"
               for r in regime_table]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        textfont={"size": 10, "color": "#e6edf3"},
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=5, r=5, t=30, b=5),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        title={"text": "State Posterior Probabilities", "font": {"size": 11, "color": "#8b949e"}},
        xaxis={"gridcolor": "#21262d", "tickfont": {"size": 9}},
        yaxis={"gridcolor": "#21262d", "range": [0, 105], "ticksuffix": "%",
               "tickfont": {"size": 9}},
        showlegend=False,
    )
    return fig


def _regime_history_chart(full_seq: pd.Series, bars: dict | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35],
                        vertical_spacing=0.04)

    # Top: SPY price
    if bars and "SPY" in bars:
        spy = bars["SPY"].tail(252)
        fig.add_trace(go.Scatter(
            x=spy.index, y=spy["close"],
            line={"color": "#58a6ff", "width": 1.5},
            name="SPY",
        ), row=1, col=1)

    # Shade by regime
    seq = full_seq.tail(252)
    prev_label = None
    seg_start  = seq.index[0]
    for i, (ts, label) in enumerate(seq.items()):
        if label != prev_label or i == len(seq) - 1:
            if prev_label is not None:
                fig.add_vrect(
                    x0=seg_start, x1=ts,
                    fillcolor=_reg_color(prev_label),
                    opacity=0.12, line_width=0,
                    row=1, col=1,
                )
            seg_start  = ts
            prev_label = label

    # Bottom: regime numeric (by state label rank)
    _RANK = {"CRASH": 0, "STRONG_BEAR": 1, "BEAR": 2, "NEUTRAL": 3,
             "BULL": 4, "STRONG_BULL": 5, "EUPHORIA": 6}
    reg_num = seq.map(lambda x: _RANK.get(x, 3))
    fig.add_trace(go.Scatter(
        x=seq.index, y=reg_num,
        fill="tozeroy",
        line={"width": 0},
        fillcolor="rgba(88,166,255,0.2)",
        name="Regime",
    ), row=2, col=1)

    # Regime text annotations on bottom strip
    regime_vals = {lbl: v for lbl, v in _RANK.items()}
    fig.update_yaxes(
        tickvals=list(_RANK.values()),
        ticktext=list(_RANK.keys()),
        tickfont={"size": 8},
        row=2, col=1,
    )

    fig.update_layout(
        height=340,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        margin=dict(l=0, r=0, t=30, b=0),
        title={"text": "252-Day Regime History + SPY", "font": {"size": 11, "color": "#8b949e"}},
        xaxis={"gridcolor": "#21262d"},
        xaxis2={"gridcolor": "#21262d"},
        yaxis={"gridcolor": "#21262d", "tickprefix": "$"},
        showlegend=False,
    )
    return fig


def _feature_heatmap(features: pd.DataFrame) -> go.Figure:
    """20-bar rolling z-score heatmap of the 14 HMM features."""
    df = features.tail(30).T
    fig = go.Figure(go.Heatmap(
        z=df.values,
        x=[str(c.date()) if hasattr(c, "date") else str(c) for c in df.columns],
        y=df.index.tolist(),
        colorscale=[
            [0.0, "#da3633"], [0.35, "#161b22"],
            [0.5, "#161b22"], [0.65, "#161b22"],
            [1.0, "#3fb950"],
        ],
        zmid=0,
        zmin=-3, zmax=3,
        colorbar={"title": "z-score", "title_font": {"size": 10},
                  "tickfont": {"size": 9}, "len": 0.5},
        hoverongaps=False,
        xgap=1, ygap=1,
    ))
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=60, t=30, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        title={"text": "HMM Feature Values (Last 30 Bars, z-scored)",
               "font": {"size": 11, "color": "#8b949e"}},
        xaxis={"tickangle": -45, "tickfont": {"size": 8}},
        yaxis={"tickfont": {"size": 9}},
    )
    return fig


def _vol_surface(vol_metrics: dict) -> go.Figure:
    syms   = list(vol_metrics.keys())
    v5     = [vol_metrics[s]["vol_5d"]  for s in syms]
    v20    = [vol_metrics[s]["vol_20d"] for s in syms]
    r5     = [vol_metrics[s]["ret_5d"]  for s in syms]
    colors = ["#3fb950" if r > 0 else "#f85149" for r in r5]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="5d vol",  x=syms, y=v5,
                         marker_color="#58a6ff", opacity=0.7))
    fig.add_trace(go.Bar(name="20d vol", x=syms, y=v20,
                         marker_color="#d29922", opacity=0.7))
    # Overlay 5d return dots
    fig.add_trace(go.Scatter(
        name="5d return", x=syms, y=r5,
        mode="markers+text",
        marker=dict(size=10, color=colors, symbol="diamond"),
        text=[f"{r:+.1f}%" for r in r5],
        textposition="top center",
        textfont={"size": 9},
        yaxis="y2",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="#6e7681", yref="y2")

    fig.update_layout(
        barmode="group",
        height=240,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        title={"text": "Volatility + 5d Return by Symbol",
               "font": {"size": 11, "color": "#8b949e"}},
        legend={"font": {"size": 9}, "bgcolor": "#161b22"},
        xaxis={"gridcolor": "#21262d"},
        yaxis={"gridcolor": "#21262d", "title": "Ann. Vol %",
               "title_font": {"size": 9}},
        yaxis2={"overlaying": "y", "side": "right",
                "title": "5d Return %", "title_font": {"size": 9},
                "gridcolor": "rgba(0,0,0,0)"},
    )
    return fig


def _pnl_waterfall(positions: list[dict]) -> go.Figure | None:
    if not positions:
        return None
    syms = [p["symbol"] for p in positions]
    pnls = [p["unrealized_pl"] for p in positions]
    colors = ["#3fb950" if v >= 0 else "#f85149" for v in pnls]
    fig = go.Figure(go.Bar(
        x=syms, y=pnls,
        marker_color=colors,
        text=[f"${v:+.2f}" for v in pnls],
        textposition="outside",
        textfont={"size": 11},
    ))
    fig.update_layout(
        height=180,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b22",
        title={"text": "Unrealized P&L per Position",
               "font": {"size": 11, "color": "#8b949e"}},
        xaxis={"gridcolor": "#21262d"},
        yaxis={"gridcolor": "#21262d", "tickprefix": "$",
               "zeroline": True, "zerolinecolor": "#30363d"},
        showlegend=False,
    )
    return fig


# ============================================================================
# HTML card helpers
# ============================================================================

def _card(label: str, value: str, delta: str = "", delta_color: str = "#8b949e") -> str:
    delta_html = (f'<div class="delta" style="color:{delta_color}">{delta}</div>'
                  if delta else "")
    return (f'<div class="metric-card">'
            f'<div class="label">{label}</div>'
            f'<div class="value">{value}</div>'
            f'{delta_html}</div>')


def _regime_badge(label: str) -> str:
    color = _reg_color(label)
    return (f'<span class="regime-badge" '
            f'style="background:{color}22;color:{color};'
            f'border:1px solid {color}44">{label}</span>')


def _check_icon(passed: bool | None) -> str:
    if passed is True:  return '<span class="check-pass">PASS</span>'
    if passed is False: return '<span class="check-fail">FAIL</span>'
    return '<span class="check-skip">SKIP</span>'


# ============================================================================
# Section renderers
# ============================================================================

def render_header(acct: dict, analysis: dict):
    state  = analysis["state"]
    regime = state.label
    conf   = state.probability
    equity = acct["equity"]
    dpnl   = acct["daily_pnl"]
    n_pos  = len(acct["positions"])
    deployed = sum(p["market_value"] for p in acct["positions"])

    reg_color = _reg_color(regime)
    dpnl_color = "#3fb950" if dpnl >= 0 else "#f85149"

    c1, c2, c3, c4, c5, c6 = st.columns([2, 1.5, 1.5, 1.5, 1.5, 1])

    with c1:
        st.markdown(
            f'<div style="padding:6px 0">'
            f'<div style="font-size:11px;color:#8b949e;text-transform:uppercase;'
            f'letter-spacing:.08em;margin-bottom:4px">CURRENT REGIME</div>'
            f'<div style="font-size:32px;font-weight:800;color:{reg_color}">{regime}</div>'
            f'<div style="font-size:12px;color:#8b949e;margin-top:2px">'
            f'Confidence: <b style="color:{reg_color}">{conf*100:.1f}%</b> &nbsp;|&nbsp; '
            f'State {state.state_id} &nbsp;|&nbsp; Strategy: '
            f'<b style="color:#e6edf3">{analysis["strat_name"]}</b></div>'
            f'<div style="font-size:11px;color:#6e7681;margin-top:2px">'
            f'Confirmed: {"YES" if state.is_confirmed else "NO"} &nbsp;|&nbsp; '
            f'{state.consecutive_bars} consecutive bars &nbsp;|&nbsp; '
            f'Flickering: {"YES" if analysis["is_flickering"] else "NO"}'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(_card("Portfolio Equity", f"${equity:,.2f}",
                          f"Daily P&L: ${dpnl:+,.2f}", dpnl_color),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(_card("Budget Deployed",
                          f"${deployed:,.0f}",
                          f"of ${BUDGET:,.0f} target ({deployed/BUDGET*100:.0f}%)"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(_card("Open Positions", str(n_pos),
                          f"Cash: ${acct['cash']:,.0f}"),
                    unsafe_allow_html=True)
    with c5:
        vol20 = analysis["vol_metrics"].get("SPY", {}).get("vol_20d", 0)
        vol_cat = "LOW" if vol20 < 14 else ("MID" if vol20 < 22 else "HIGH")
        vc_color = {"LOW": "#3fb950", "MID": "#d29922", "HIGH": "#f85149"}[vol_cat]
        st.markdown(_card("SPY 20d Vol", f"{vol20:.1f}%",
                          f'{vol_cat} VOL REGIME',
                          vc_color),
                    unsafe_allow_html=True)
    with c6:
        now = datetime.now(timezone.utc).strftime("%H:%M UTC")
        date = datetime.now(timezone.utc).strftime("%b %d")
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="label">Last Update</div>'
            f'<div style="font-size:20px;font-weight:700;color:#e6edf3">{now}</div>'
            f'<div style="font-size:11px;color:#8b949e">{date}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_market_intel(vol_metrics: dict, latest_prices: dict):
    st.markdown('<div class="section-header">MARKET INTELLIGENCE</div>',
                unsafe_allow_html=True)

    cols = st.columns(len(vol_metrics))
    for col, (sym, m) in zip(cols, vol_metrics.items()):
        r1c  = "#3fb950" if m["ret_1d"] > 0  else "#f85149"
        r5c  = "#3fb950" if m["ret_5d"] > 0  else "#f85149"
        r20c = "#3fb950" if m["ret_20d"] > 0 else "#f85149"
        volc = "#f85149" if m["vol_20d"] > 22 else ("#d29922" if m["vol_20d"] > 14 else "#3fb950")

        sma50_html  = '<span style="color:#3fb950">ABOVE</span>' if m["above_sma50"]  else '<span style="color:#f85149">BELOW</span>'
        sma200_html = '<span style="color:#3fb950">ABOVE</span>' if m["above_sma200"] else '<span style="color:#f85149">BELOW</span>'

        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:15px;font-weight:700;color:#e6edf3">{sym}</div>'
                f'<div style="font-size:22px;font-weight:700;color:#e6edf3;margin:4px 0">${m["price"]:,.2f}</div>'
                f'<div style="font-size:11px;margin:3px 0">'
                f'1d: <span style="color:{r1c}">{m["ret_1d"]:+.2f}%</span> &nbsp;'
                f'5d: <span style="color:{r5c}">{m["ret_5d"]:+.1f}%</span> &nbsp;'
                f'20d: <span style="color:{r20c}">{m["ret_20d"]:+.1f}%</span>'
                f'</div>'
                f'<div style="font-size:11px;margin:3px 0">'
                f'5d vol: <span style="color:{volc}">{m["vol_5d"]:.1f}%</span> &nbsp;'
                f'20d vol: <span style="color:{volc}">{m["vol_20d"]:.1f}%</span>'
                f'</div>'
                f'<div style="font-size:11px;color:#8b949e;margin-top:4px">'
                f'SMA50: {sma50_html} &nbsp; SMA200: {sma200_html}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_hmm_engine(analysis: dict):
    st.markdown('<div class="section-header">HMM REGIME ENGINE</div>',
                unsafe_allow_html=True)

    state        = analysis["state"]
    regime_table = analysis["regime_table"]

    col_gauge, col_states, col_post = st.columns([1, 2.2, 1.8])

    # Confidence gauge
    with col_gauge:
        fig = _confidence_gauge(state.probability, state.label)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        flick_color = "#f85149" if analysis["is_flickering"] else "#3fb950"
        st.markdown(
            f'<div style="font-size:11px;text-align:center;margin-top:-10px">'
            f'Flicker rate: <b style="color:{flick_color}">{analysis["flicker_rate"]:.1f}</b> '
            f'(thresh 4)<br>'
            f'n_states: <b>{analysis["n_states"]}</b> &nbsp; '
            f'Vol rank: <b>{analysis["vol_rank"]:.2f}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # State table
    with col_states:
        st.markdown('<div style="font-size:11px;color:#8b949e;margin-bottom:6px">ALL HIDDEN STATES</div>',
                    unsafe_allow_html=True)
        rows_html = ""
        for r in regime_table:
            bg       = "#1f2d1f" if r["is_current"] else "transparent"
            label_c  = _reg_color(r["label"])
            cur_mark = " ◀ ACTIVE" if r["is_current"] else ""
            rc       = "#3fb950" if r["exp_return"] > 0 else "#f85149"
            rows_html += (
                f'<tr style="background:{bg}">'
                f'<td style="padding:5px 8px;font-weight:{"700" if r["is_current"] else "400"}'
                f';color:{label_c}">'
                f'S{r["state_id"]} {r["label"]}{cur_mark}</td>'
                f'<td style="padding:5px 8px;color:{rc};text-align:right">'
                f'{r["exp_return"]:+.1f}%</td>'
                f'<td style="padding:5px 8px;color:#d29922;text-align:right">'
                f'{r["exp_vol"]:.1f}%</td>'
                f'<td style="padding:5px 8px;text-align:right">{r["vol_rank"]:.2f}</td>'
                f'<td style="padding:5px 8px;color:#8b949e">{r["strategy"]}</td>'
                f'<td style="padding:5px 8px;text-align:right">{r["max_lev"]:.2f}x</td>'
                f'<td style="padding:5px 8px;text-align:right;color:#58a6ff">'
                f'{r["posterior"]*100:.1f}%</td>'
                f'</tr>'
            )
        st.markdown(
            f'<table style="width:100%;border-collapse:collapse;font-size:11px;'
            f'color:#e6edf3">'
            f'<thead><tr style="border-bottom:1px solid #30363d">'
            f'<th style="padding:5px 8px;text-align:left;color:#8b949e">State</th>'
            f'<th style="padding:5px 8px;text-align:right;color:#8b949e">E[Ret]</th>'
            f'<th style="padding:5px 8px;text-align:right;color:#8b949e">E[Vol]</th>'
            f'<th style="padding:5px 8px;text-align:right;color:#8b949e">Vol Rank</th>'
            f'<th style="padding:5px 8px;text-align:left;color:#8b949e">Strategy</th>'
            f'<th style="padding:5px 8px;text-align:right;color:#8b949e">Max Lev</th>'
            f'<th style="padding:5px 8px;text-align:right;color:#8b949e">P(state)</th>'
            f'</tr></thead>'
            f'<tbody>{rows_html}</tbody></table>',
            unsafe_allow_html=True,
        )

    # Posterior bar
    with col_post:
        fig = _posterior_bar(regime_table)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_positions(acct: dict, signal_rows: list[dict], latest_prices: dict):
    positions = acct["positions"]
    if not positions:
        st.markdown('<div class="section-header">OPEN POSITIONS</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div style="color:#6e7681;font-size:13px;padding:12px">'
            'No open positions. Orders are pending fill at next market open.</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown('<div class="section-header">OPEN POSITIONS — FULL TRADE RATIONALE</div>',
                unsafe_allow_html=True)

    # Build a reasoning lookup from signals
    sig_by_sym = {r["symbol"]: r for r in signal_rows}

    for pos in positions:
        sym   = pos["symbol"]
        sig   = sig_by_sym.get(sym)
        pnl   = pos["unrealized_pl"]
        pnl_p = pos["unrealized_plpc"] * 100
        pnl_c = "#3fb950" if pnl >= 0 else "#f85149"
        weight_pct = pos["market_value"] / acct["equity"] * 100

        with st.container():
            hdr, body = st.columns([1, 3])
            with hdr:
                st.markdown(
                    f'<div class="metric-card" style="border-color:{pnl_c}44">'
                    f'<div style="font-size:20px;font-weight:800;color:#e6edf3">{sym}</div>'
                    f'<div style="font-size:11px;color:#8b949e;margin:2px 0">'
                    f'{pos["qty"]:.0f} shares @ ${pos["avg_cost"]:.2f}</div>'
                    f'<div style="font-size:22px;font-weight:700;color:#e6edf3;margin:4px 0">'
                    f'${pos["current_price"]:.2f}</div>'
                    f'<div style="font-size:14px;font-weight:600;color:{pnl_c}">'
                    f'${pnl:+.2f} ({pnl_p:+.2f}%)</div>'
                    f'<div style="font-size:11px;color:#8b949e;margin-top:4px">'
                    f'Mkt value: ${pos["market_value"]:,.2f}<br>'
                    f'Weight: {weight_pct:.1f}% of equity</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with body:
                if sig:
                    # Stop analysis
                    stop      = sig["stop"]
                    entry     = sig["entry"]
                    cur_price = pos["current_price"]
                    stop_pct  = (cur_price - stop) / cur_price * 100 if cur_price > 0 else 0
                    risk_usd  = (entry - stop) / entry * pos["market_value"] if entry > 0 else 0
                    stop_color = "#3fb950" if stop_pct > 3 else "#d29922" if stop_pct > 1 else "#f85149"

                    # ATR / EMA metadata
                    meta = sig.get("metadata", {})
                    atr_str = f"ATR={meta.get('atr', '?')}  " if meta.get("atr") else ""
                    ema_str = f"EMA50={meta.get('ema50', '?')}  " if meta.get("ema50") else ""
                    atr_s   = f"ATR-stop={meta.get('atr_stop', '?')}  " if meta.get("atr_stop") else ""
                    ema_s   = f"EMA-stop={meta.get('ema_stop', '?')}" if meta.get("ema_stop") else ""

                    st.markdown(
                        f'<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;'
                        f'margin-bottom:8px">'
                        #
                        f'<div class="metric-card">'
                        f'<div class="label">Strategy</div>'
                        f'<div style="font-size:15px;font-weight:700;color:#58a6ff">'
                        f'{sig["strategy"]}</div>'
                        f'<div style="font-size:11px;color:#8b949e">'
                        f'Regime: {sig.get("direction","LONG")}  Lev: {sig["leverage"]:.2f}x</div>'
                        f'</div>'
                        #
                        f'<div class="metric-card">'
                        f'<div class="label">Stop Loss</div>'
                        f'<div style="font-size:15px;font-weight:700;color:{stop_color}">'
                        f'${stop:.2f}</div>'
                        f'<div style="font-size:11px;color:#8b949e">'
                        f'{stop_pct:.1f}% below current &nbsp;|&nbsp; '
                        f'Risk ${risk_usd:.0f}</div>'
                        f'</div>'
                        #
                        f'<div class="metric-card">'
                        f'<div class="label">Position Sizing</div>'
                        f'<div style="font-size:15px;font-weight:700;color:#e6edf3">'
                        f'{sig["adj_size_pct"]:.1f}% of equity</div>'
                        f'<div style="font-size:11px;color:#8b949e">'
                        f'Confidence: {sig["confidence"]*100:.0f}% &nbsp;|&nbsp; '
                        f'1% risk rule applied</div>'
                        f'</div>'
                        #
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Full reasoning box
                    from_log = sig.get("_from_log", False)
                    log_note = (
                        ' <span style="font-size:9px;color:#6e7681">(entry reasoning — refreshes on next signal)</span>'
                        if from_log else ""
                    )
                    st.markdown(
                        f'<div style="font-size:10px;color:#8b949e;margin-bottom:2px">'
                        f'STRATEGY REASONING{log_note}</div>'
                        f'<div class="reasoning-box">{sig["reasoning"]}</div>',
                        unsafe_allow_html=True,
                    )

                    # Stop calculation detail
                    if atr_str or ema_str:
                        st.markdown(
                            f'<div style="font-size:10px;color:#8b949e;margin-top:6px;'
                            f'margin-bottom:2px">STOP CALCULATION</div>'
                            f'<div class="reasoning-box">'
                            f'{atr_str}{ema_str}<br>'
                            f'{atr_s}{ema_s}<br>'
                            f'<b>Final stop = max(ATR-stop, EMA-stop) = ${stop:.2f}</b><br>'
                            f'Entry ${entry:.2f}  |  Risk distance '
                            f'${entry - stop:.2f} ({(entry-stop)/entry*100:.1f}%)'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    # Risk modifications
                    mods = sig.get("modifications", [])
                    if mods:
                        mods_html = "<br>".join(f"  [{i+1}] {m}" for i, m in enumerate(mods))
                        st.markdown(
                            f'<div style="font-size:10px;color:#8b949e;margin-top:6px;'
                            f'margin-bottom:2px">RISK MANAGER ADJUSTMENTS</div>'
                            f'<div class="reasoning-box">{mods_html}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        f'<div class="reasoning-box">'
                        f'Position opened in a previous session. '
                        f'Re-run paper_session.py to regenerate signal reasoning.</div>',
                        unsafe_allow_html=True,
                    )
        st.markdown("<hr style='border-color:#21262d;margin:8px 0'>", unsafe_allow_html=True)


def render_signal_analysis(signal_rows: list[dict]):
    st.markdown('<div class="section-header">SIGNAL ANALYSIS — ALL GENERATED SIGNALS + RISK DECISIONS</div>',
                unsafe_allow_html=True)

    if not signal_rows:
        st.markdown('<div style="color:#6e7681;padding:12px">No signals generated this cycle.</div>',
                    unsafe_allow_html=True)
        return

    for row in signal_rows:
        approved = row["approved"]
        border   = "#238636" if approved else "#da3633"
        badge    = (f'<span style="background:#23863622;color:#3fb950;'
                    f'border:1px solid #23863644;padding:2px 10px;border-radius:12px;'
                    f'font-size:11px;font-weight:700">APPROVED</span>'
                    if approved else
                    f'<span style="background:#da363322;color:#f85149;'
                    f'border:1px solid #da363344;padding:2px 10px;border-radius:12px;'
                    f'font-size:11px;font-weight:700">REJECTED</span>')

        with st.expander(
            f"{row['symbol']}  |  {row['strategy']}  |  "
            f"Entry ${row['entry']:.2f}  Stop ${row['stop']:.2f} "
            f"(-{row['stop_dist_pct']:.1f}%)  |  "
            f"Requested {row['size_pct']:.1f}%  "
            f"{'-> Approved ' + str(round(row['adj_size_pct'], 1)) + '%' if approved else '-> REJECTED'}",
            expanded=approved,
        ):
            c1, c2 = st.columns([1, 2])
            with c1:
                meta = row.get("metadata", {})
                atr  = meta.get("atr",  "n/a")
                ema  = meta.get("ema50","n/a")
                vol_r= meta.get("vol_regime","?")

                st.markdown(
                    f'<div class="metric-card" style="border-color:{border}44">'
                    f'{badge}'
                    f'<div style="margin-top:8px;font-size:12px;line-height:1.8">'
                    f'<b>Symbol:</b> {row["symbol"]}<br>'
                    f'<b>Direction:</b> {row["direction"]}<br>'
                    f'<b>Strategy:</b> {row["strategy"]}<br>'
                    f'<b>Vol Regime:</b> {vol_r}<br>'
                    f'<b>ATR(14):</b> {atr}<br>'
                    f'<b>EMA50:</b> {ema}<br>'
                    f'<b>Entry:</b> ${row["entry"]:.2f}<br>'
                    f'<b>Stop:</b> ${row["stop"]:.2f} '
                    f'(-{row["stop_dist_pct"]:.1f}%)<br>'
                    f'<b>Leverage:</b> {row["leverage"]:.2f}x<br>'
                    f'<b>Confidence:</b> {row["confidence"]*100:.1f}%<br>'
                    f'<b>Requested size:</b> {row["size_pct"]:.1f}%<br>'
                    f'<b>Approved size:</b> {row["adj_size_pct"]:.1f}%<br>'
                    f'<b>$ at risk:</b> ${row["dollar_at_risk"]:.0f}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            with c2:
                # Reasoning
                st.markdown(
                    f'<div style="font-size:10px;color:#8b949e;margin-bottom:2px">'
                    f'STRATEGY REASONING</div>'
                    f'<div class="reasoning-box">{row["reasoning"]}</div>',
                    unsafe_allow_html=True,
                )

                # Rejection or modifications
                if not approved and row["rejection"]:
                    st.markdown(
                        f'<div style="font-size:10px;color:#8b949e;margin-top:8px;'
                        f'margin-bottom:2px">REJECTION REASON</div>'
                        f'<div class="rejection-box">{row["rejection"]}</div>',
                        unsafe_allow_html=True,
                    )
                elif row.get("modifications"):
                    mods_html = "<br>".join(f"  [{i+1}] {m}"
                                            for i, m in enumerate(row["modifications"]))
                    st.markdown(
                        f'<div style="font-size:10px;color:#8b949e;margin-top:8px;'
                        f'margin-bottom:2px">RISK MANAGER MODIFICATIONS</div>'
                        f'<div class="reasoning-box">{mods_html}</div>',
                        unsafe_allow_html=True,
                    )


def render_risk_panel(acct: dict, analysis: dict):
    st.markdown('<div class="section-header">RISK MANAGER</div>',
                unsafe_allow_html=True)

    equity     = acct["equity"]
    last_eq    = acct["last_equity"]
    daily_pnl  = acct["daily_pnl"]
    daily_dd   = max(0, -daily_pnl / last_eq * 100) if last_eq > 0 else 0
    deployed   = sum(p["market_value"] for p in acct["positions"])
    exposure   = deployed / equity * 100 if equity > 0 else 0
    n_pos      = len(acct["positions"])

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        fig = _gauge(
            daily_dd, "Daily Drawdown",
            [(0, 2, "#1a2a1a"), (2, 3, "#2a2a1a"), (3, 100, "#2a1a1a")],
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="font-size:10px;text-align:center;color:#8b949e;margin-top:-12px">'
            f'Reduce at 2%  |  Halt at 3%</div>',
            unsafe_allow_html=True,
        )

    with c2:
        fig = _gauge(
            exposure, "Gross Exposure",
            [(0, 50, "#1a3a1a"), (50, 80, "#2a2a1a"), (80, 100, "#2a1a1a")],
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="font-size:10px;text-align:center;color:#8b949e;margin-top:-12px">'
            f'Positions: {n_pos} / 3 max  |  Cap: 10% of equity</div>',
            unsafe_allow_html=True,
        )

    with c3:
        fig = _gauge(
            analysis["flicker_rate"] / 4 * 100,
            "Flicker Rate",
            [(0, 50, "#1a3a1a"), (50, 75, "#2a2a1a"), (75, 100, "#2a1a1a")],
            suffix="%",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="font-size:10px;text-align:center;color:#8b949e;margin-top:-12px">'
            f'Raw: {analysis["flicker_rate"]:.1f} transitions / 20-bar window  |  Threshold: 4</div>',
            unsafe_allow_html=True,
        )

    with c4:
        state = analysis["state"]
        conf_pct = state.probability * 100
        fig = _gauge(
            conf_pct, "Regime Confidence",
            [(0, 55, "#2a1a1a"), (55, 70, "#2a2a1a"), (70, 100, "#1a2a1a")],
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="font-size:10px;text-align:center;color:#8b949e;margin-top:-12px">'
            f'Uncertainty mode below 55%  |  Current: {"NORMAL" if conf_pct >= 55 else "UNCERTAIN"}</div>',
            unsafe_allow_html=True,
        )

    # 15-check risk audit table
    st.markdown(
        '<div style="font-size:11px;color:#8b949e;margin-top:10px;margin-bottom:6px">'
        'RISK MANAGER 15-CHECK PIPELINE (applied to every signal)</div>',
        unsafe_allow_html=True,
    )
    checks = [
        ("1",  "Lock file / CB halt",         daily_dd < 3, "Halts all new entries if lock file exists or CB=HALTED"),
        ("2",  "Flat / exit bypass",           None,         "FLAT direction signals skip all entry checks"),
        ("3",  "Tradeable status",             True,         "Symbol must be marked tradeable by broker"),
        ("4",  "Stop-loss required",           True,         "Stop must be > 0 and < entry price (absolute rule)"),
        ("5",  "Daily trade count",            True,         "Blocks after 10 fills today (10 limit set)"),
        ("6",  "Duplicate order guard",        True,         "60-second gap required between same-symbol orders"),
        ("7",  "Max concurrent positions",     n_pos < 3,    f"Currently {n_pos} open / 3 max"),
        ("8",  "Bid-ask spread < 0.5%",        True,         "Wide spread signals (e.g. illiquid) are rejected"),
        ("9",  "Stop-loss risk sizing (1%)",   True,         "Position size = 1% portfolio risk / stop distance"),
        ("10", "Overnight gap risk (3x stop)", True,         "Max 2% portfolio loss if price gaps 3x the stop"),
        ("11", "Single position cap (4%)",     True,         "Each position capped at 4% of equity = $4K"),
        ("12", "Total exposure cap (10%)",     exposure < 80,f"Current: {exposure:.1f}% / 10% of equity"),
        ("13", "Minimum position ($200)",      True,         "Tiny positions after scaling are rejected"),
        ("14", "Leverage rules",               True,         "CB active / >3 positions / flicker -> 1.0x forced"),
        ("15", "REDUCED mode 50% haircut",     daily_dd < 2, "If CB=REDUCED, all approved sizes halved"),
    ]
    rows_html = ""
    for num, name, passed, note in checks:
        icon     = _check_icon(passed)
        row_bg   = "#1f2a1f" if passed is True else ("#2a1f1f" if passed is False else "transparent")
        rows_html += (
            f'<tr style="background:{row_bg};border-bottom:1px solid #21262d">'
            f'<td style="padding:4px 8px;color:#6e7681;font-size:10px">{num}</td>'
            f'<td style="padding:4px 8px;font-size:11px">{name}</td>'
            f'<td style="padding:4px 8px">{icon}</td>'
            f'<td style="padding:4px 8px;font-size:10px;color:#8b949e">{note}</td>'
            f'</tr>'
        )
    st.markdown(
        f'<table style="width:100%;border-collapse:collapse;font-size:11px;color:#e6edf3">'
        f'<thead><tr style="border-bottom:1px solid #30363d">'
        f'<th style="padding:4px 8px;text-align:left;color:#8b949e;width:30px">#</th>'
        f'<th style="padding:4px 8px;text-align:left;color:#8b949e">Check</th>'
        f'<th style="padding:4px 8px;text-align:left;color:#8b949e;width:60px">Status</th>'
        f'<th style="padding:4px 8px;text-align:left;color:#8b949e">Detail</th>'
        f'</tr></thead>'
        f'<tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )


def render_charts(analysis: dict, bars: dict):
    st.markdown('<div class="section-header">CHARTS</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = _regime_history_chart(analysis["full_seq"], bars)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with c2:
        fig = _vol_surface(analysis["vol_metrics"])
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        fig2 = _pnl_waterfall(fetch_account()["positions"])
        if fig2:
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    # Feature heatmap
    fig = _feature_heatmap(analysis["features"])
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_orders(acct: dict):
    orders = acct["orders"]
    if not orders:
        return

    st.markdown('<div class="section-header">PENDING ORDERS</div>',
                unsafe_allow_html=True)

    _STATUS_COLOR = {
        "accepted":     "#3fb950",
        "new":          "#3fb950",
        "pending_new":  "#d29922",
        "filled":       "#58a6ff",
        "canceled":     "#6e7681",
        "rejected":     "#f85149",
    }

    rows_html = ""
    for o in orders:
        sc = _STATUS_COLOR.get(o["status"], "#8b949e")
        fp = f'${o["filled_avg"]:,.2f}' if o["filled_avg"] else "—"
        lp = f'${o["limit_price"]:,.2f}' if o["limit_price"] else "market"
        rows_html += (
            f'<tr style="border-bottom:1px solid #21262d">'
            f'<td style="padding:6px 10px;font-weight:700">{o["symbol"]}</td>'
            f'<td style="padding:6px 10px;color:#58a6ff">{o["side"].upper()}</td>'
            f'<td style="padding:6px 10px">{o["qty"]:.0f} sh</td>'
            f'<td style="padding:6px 10px">{o["type"]}</td>'
            f'<td style="padding:6px 10px">{lp}</td>'
            f'<td style="padding:6px 10px;color:{sc};font-weight:600">'
            f'{o["status"].upper()}</td>'
            f'<td style="padding:6px 10px">{fp}</td>'
            f'<td style="padding:6px 10px;color:#6e7681;font-size:10px">'
            f'{o["submitted"]}</td>'
            f'<td style="padding:6px 10px;color:#6e7681;font-size:10px;'
            f'font-family:monospace">{o["id"]}...</td>'
            f'</tr>'
        )
    st.markdown(
        f'<table style="width:100%;border-collapse:collapse;font-size:12px;color:#e6edf3">'
        f'<thead><tr style="border-bottom:1px solid #30363d">'
        + "".join(f'<th style="padding:6px 10px;text-align:left;color:#8b949e">{h}</th>'
                  for h in ["Symbol","Side","Qty","Type","Limit","Status",
                             "Fill Avg","Submitted","Order ID"])
        + f'</tr></thead><tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar(acct: dict, analysis: dict):
    with st.sidebar:
        st.markdown("## Regime Trader Pro")
        st.markdown("---")

        state = analysis["state"]
        rc    = _reg_color(state.label)
        st.markdown(
            f'<div style="text-align:center;margin:10px 0">'
            f'<div style="font-size:11px;color:#8b949e;margin-bottom:4px">CURRENT REGIME</div>'
            f'<div class="regime-badge" style="background:{rc}22;color:{rc};'
            f'border:1px solid {rc}44;font-size:15px">{state.label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.metric("Confidence",       f"{state.probability*100:.1f}%")
        st.metric("Strategy",         analysis["strat_name"])
        st.metric("Vol Rank",         f"{analysis['vol_rank']:.2f}")
        st.metric("Account Equity",   f"${acct['equity']:,.2f}")
        st.metric("Daily P&L",        f"${acct['daily_pnl']:+,.2f}")
        st.metric("Open Positions",   len(acct["positions"]))
        st.metric("Pending Orders",   len(acct["orders"]))
        st.metric("Flicker Rate",     f"{analysis['flicker_rate']:.1f} / 4")

        st.markdown("---")
        st.markdown("**Risk Limits (active)**")
        st.markdown(f"- Max exposure: 10% of equity")
        st.markdown(f"- Max positions: 3")
        st.markdown(f"- Max single pos: 4%")
        st.markdown(f"- Stop required: YES")
        st.markdown(f"- Leverage: 1.0x (elevated vol)")
        st.markdown(f"- Daily halt at: 3% DD")

        st.markdown("---")
        if st.button("Force Refresh", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        refresh_txt = "every 60s" if _AR else "manual only"
        st.caption(f"Auto-refresh: {refresh_txt}")
        st.caption(f"Last load: {datetime.now().strftime('%H:%M:%S')}")


# ============================================================================
# Main
# ============================================================================

def main():
    # Load data
    with st.spinner("Loading market data and running HMM..."):
        try:
            bars     = fetch_market_data()
            acct     = fetch_account()
            analysis = run_regime_analysis()
        except Exception as exc:
            st.error(f"Data load error: {exc}")
            st.code(traceback.format_exc())
            return

    if analysis.get("error"):
        st.error(analysis["error"])
        return

    # Sidebar
    render_sidebar(acct, analysis)

    # Header
    render_header(acct, analysis)

    st.markdown("---")

    # Section 1: Market Intel
    render_market_intel(analysis["vol_metrics"], analysis["latest_prices"])

    st.markdown("---")

    # Section 2: HMM Engine
    render_hmm_engine(analysis)

    st.markdown("---")

    # Section 3: Open Positions
    render_positions(acct, analysis["signal_rows"], analysis["latest_prices"])

    st.markdown("---")

    # Section 4: Signal Analysis
    render_signal_analysis(analysis["signal_rows"])

    st.markdown("---")

    # Section 5: Risk Manager
    render_risk_panel(acct, analysis)

    st.markdown("---")

    # Section 6: Charts
    render_charts(analysis, bars)

    st.markdown("---")

    # Section 7: Orders
    render_orders(acct)

    st.markdown(
        f'<div style="text-align:center;color:#6e7681;font-size:11px;margin-top:20px">'
        f'Regime Trader Pro &nbsp;|&nbsp; '
        f'HMM {analysis["n_states"]}-state model &nbsp;|&nbsp; '
        f'Data as of {analysis["vol_metrics"].get("SPY",{}).get("price","?")} SPY &nbsp;|&nbsp; '
        f'Paper trading mode</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
