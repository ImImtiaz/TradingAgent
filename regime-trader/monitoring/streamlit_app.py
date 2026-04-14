"""
streamlit_app.py -- Web dashboard for regime-trader.

Reads from state_snapshot.json and the JSON log files to display a
live web UI.  Auto-refreshes every 5 seconds via streamlit-autorefresh.

Run
---
    streamlit run monitoring/streamlit_app.py
    # or from the regime-trader/ root:
    streamlit run monitoring/streamlit_app.py --server.port 8501

Layout
------
  Sidebar : Session info, mode badge, controls
  Row 1   : Regime card | Portfolio card | Risk card | System card
  Row 2   : Equity curve chart | Regime probability gauge
  Row 3   : Positions table
  Row 4   : Recent signals (trades.log tail) | Alerts (alerts.log tail)
  Row 5   : Daily P&L chart | Drawdown chart

Dependencies
------------
    pip install streamlit streamlit-autorefresh plotly pandas
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    import plotly.express as px
    import plotly.graph_objects as go
    _PLOTLY = True
except ImportError:
    _PLOTLY = False

try:
    from streamlit_autorefresh import st_autorefresh
    _AUTOREFRESH = True
except ImportError:
    _AUTOREFRESH = False

# ---------------------------------------------------------------------------
# Path constants (relative to regime-trader/ root)
# ---------------------------------------------------------------------------
_ROOT          = Path(__file__).parent.parent
_SNAPSHOT_PATH = _ROOT / "state_snapshot.json"
_LOG_DIR       = _ROOT / "logs"
_MAIN_LOG      = _LOG_DIR / "main.log"
_TRADES_LOG    = _LOG_DIR / "trades.log"
_ALERTS_LOG    = _LOG_DIR / "alerts.log"
_REGIME_LOG    = _LOG_DIR / "regime.log"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title = "Regime Trader",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ---------------------------------------------------------------------------
# Auto-refresh
# ---------------------------------------------------------------------------
REFRESH_INTERVAL_MS = 5_000
if _AUTOREFRESH:
    st_autorefresh(interval=REFRESH_INTERVAL_MS, key="auto_refresh")
else:
    st.info(
        "Install `streamlit-autorefresh` for live updates: "
        "`pip install streamlit-autorefresh`"
    )

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=4)
def load_snapshot() -> dict:
    if not _SNAPSHOT_PATH.exists():
        return {}
    try:
        with open(_SNAPSHOT_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(ttl=4)
def load_jsonl(path: Path, n_lines: int = 200) -> list[dict]:
    """Read the last ``n_lines`` JSON records from a .log (jsonl) file."""
    if not path.exists():
        return []
    records: list[dict] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return records[-n_lines:]


def tail_log(path: Path, n: int = 50) -> list[dict]:
    return load_jsonl(path)[-n:]


def records_to_df(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

snap = load_snapshot()

with st.sidebar:
    st.title("📈 Regime Trader")
    st.divider()

    if snap:
        mode = "PAPER" if snap.get("paper_trading", True) else "LIVE"
        mode_color = "#f0a500" if mode == "PAPER" else "#cc0000"
        st.markdown(
            f'<span style="background:{mode_color};color:white;'
            f'padding:4px 10px;border-radius:4px;font-weight:bold">'
            f'{mode}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Bars processed:** {snap.get('bar_count', 0)}")
        st.markdown(f"**Last bar:** {snap.get('last_bar_time', '--')}")
        st.markdown(f"**Peak equity:** ${snap.get('peak_equity', 0):,.2f}")
        if snap.get("last_refit_time"):
            st.markdown(f"**Last HMM refit:** {snap['last_refit_time'][:16]}")
        st.divider()
        regime = snap.get("regime", "UNKNOWN")
        weights = snap.get("current_weights", {})
        st.markdown(f"**Current regime:** `{regime}`")
        if weights:
            st.markdown("**Weights:**")
            for sym, w in sorted(weights.items()):
                pct = w * 100
                st.progress(w, text=f"{sym}: {pct:.1f}%")
    else:
        st.warning("No state snapshot found.\nIs the bot running?")

    st.divider()
    if st.button("Force refresh"):
        st.cache_data.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Metrics row
# ---------------------------------------------------------------------------

st.header("Live Dashboard", divider="gray")

main_records  = load_jsonl(_MAIN_LOG)
main_df       = records_to_df(main_records)
trades_records = load_jsonl(_TRADES_LOG)
alerts_records = load_jsonl(_ALERTS_LOG)
regime_records = load_jsonl(_REGIME_LOG)

# Pull latest values from the log
def _latest(df: pd.DataFrame, col: str, default=None):
    if df.empty or col not in df.columns:
        return default
    s = df[col].dropna()
    return s.iloc[-1] if not s.empty else default

equity     = _latest(main_df, "equity", snap.get("peak_equity", 0.0))
daily_pnl  = _latest(main_df, "daily_pnl", 0.0)
regime_lbl = _latest(main_df, "regime", snap.get("regime", "UNKNOWN"))
regime_p   = _latest(main_df, "regime_probability", 0.0)
n_pos      = int(_latest(main_df, "n_positions", 0) or 0)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Portfolio Equity",
        f"${equity:,.2f}" if equity else "--",
        delta=f"${daily_pnl:+,.2f}" if daily_pnl else None,
    )

with col2:
    reg_color = {
        "BULL": "green", "STRONG_BULL": "green", "EUPHORIA": "blue",
        "BEAR": "red",   "CRASH": "red",   "STRONG_BEAR": "red",
        "NEUTRAL": "orange", "UNKNOWN": "gray",
    }.get(str(regime_lbl), "gray")
    st.metric("Regime", str(regime_lbl), delta=f"{float(regime_p)*100:.1f}% confidence")

with col3:
    peak_eq = snap.get("peak_equity", equity or 1)
    dd_pct  = (peak_eq - (equity or 0)) / peak_eq * 100 if peak_eq else 0
    st.metric(
        "Drawdown",
        f"{dd_pct:.2f}%",
        delta=f"Peak: ${peak_eq:,.0f}",
        delta_color="inverse",
    )

with col4:
    cb_status = "NORMAL"
    if alerts_records:
        for r in reversed(alerts_records):
            if "CIRCUIT" in r.get("alert_type", ""):
                cb_status = r.get("metadata", {}).get("status", "REDUCED")
                break
    cb_colors = {"NORMAL": "normal", "REDUCED": "off", "HALTED": "inverse"}
    st.metric("Circuit Breaker", cb_status, delta=f"{n_pos} positions")

# ---------------------------------------------------------------------------
# Charts row
# ---------------------------------------------------------------------------

chart_col1, chart_col2 = st.columns([2, 1])

with chart_col1:
    st.subheader("Equity Curve")
    if not main_df.empty and "equity" in main_df.columns and "timestamp" in main_df.columns:
        eq_df = (
            main_df[["timestamp", "equity", "regime"]]
            .dropna(subset=["equity"])
            .sort_values("timestamp")
        )
        if _PLOTLY and not eq_df.empty:
            fig = px.line(
                eq_df, x="timestamp", y="equity",
                color_discrete_sequence=["#00b4d8"],
                labels={"equity": "Equity ($)", "timestamp": ""},
            )
            # Shade by regime
            _REGIME_BAND_COLORS = {
                "CRASH": "rgba(220,0,0,0.12)",  "BEAR": "rgba(220,50,0,0.10)",
                "NEUTRAL": "rgba(200,200,0,0.08)", "BULL": "rgba(0,200,0,0.10)",
                "EUPHORIA": "rgba(0,100,220,0.10)",
            }
            if "regime" in eq_df.columns:
                regime_s = eq_df["regime"].fillna("UNKNOWN")
                change_idx = [0] + list(regime_s.ne(regime_s.shift()).cumsum()[regime_s.ne(regime_s.shift())].index)
                for i, idx in enumerate(change_idx):
                    end_idx = change_idx[i + 1] if i + 1 < len(change_idx) else len(eq_df)
                    seg     = eq_df.iloc[idx:end_idx]
                    if seg.empty:
                        continue
                    r_color = _REGIME_BAND_COLORS.get(str(seg["regime"].iloc[0]), "rgba(180,180,180,0.06)")
                    fig.add_vrect(
                        x0=seg["timestamp"].iloc[0], x1=seg["timestamp"].iloc[-1],
                        fillcolor=r_color, line_width=0,
                    )
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.line_chart(eq_df.set_index("timestamp")["equity"])
    else:
        st.info("Waiting for equity data ...")

with chart_col2:
    st.subheader("Regime Confidence")
    if _PLOTLY and regime_p is not None:
        fig = go.Figure(go.Indicator(
            mode  = "gauge+number+delta",
            value = float(regime_p) * 100,
            title = {"text": str(regime_lbl)},
            delta = {"reference": 55, "suffix": "%"},
            gauge = {
                "axis":  {"range": [0, 100]},
                "bar":   {"color": "#00b4d8"},
                "steps": [
                    {"range": [0, 55],  "color": "#ffcccc"},
                    {"range": [55, 70], "color": "#fff4cc"},
                    {"range": [70, 100],"color": "#ccffcc"},
                ],
                "threshold": {
                    "line":      {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value":     55,
                },
            },
            number={"suffix": "%"},
        ))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.metric("Confidence", f"{float(regime_p)*100:.1f}%" if regime_p else "--")

# ---------------------------------------------------------------------------
# Positions table
# ---------------------------------------------------------------------------

st.subheader("Open Positions")
weights = snap.get("current_weights", {})
if weights:
    pos_data = []
    for sym, w in sorted(weights.items(), key=lambda x: -x[1]):
        pos_data.append({"Symbol": sym, "Weight %": f"{w*100:.1f}%"})
    st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)
else:
    st.info("No positions (or bot not running).")

# ---------------------------------------------------------------------------
# Trades + Alerts columns
# ---------------------------------------------------------------------------

log_col1, log_col2 = st.columns(2)

with log_col1:
    st.subheader("Recent Trades")
    if trades_records:
        trade_df = records_to_df(trades_records[-30:])
        show_cols = [c for c in ["timestamp", "event", "symbol", "qty", "price", "side", "reason"]
                     if c in trade_df.columns]
        if show_cols:
            st.dataframe(
                trade_df[show_cols].sort_values("timestamp", ascending=False)
                if "timestamp" in show_cols else trade_df[show_cols],
                use_container_width=True, hide_index=True,
            )
        else:
            st.dataframe(trade_df.tail(20), use_container_width=True)
    else:
        st.info("No trade records yet.")

with log_col2:
    st.subheader("Alerts")
    if alerts_records:
        alert_df = records_to_df(alerts_records[-20:])
        show_cols = [c for c in ["timestamp", "alert_type", "severity", "message"]
                     if c in alert_df.columns]
        if show_cols:
            styled = (
                alert_df[show_cols]
                .sort_values("timestamp", ascending=False)
                if "timestamp" in show_cols else alert_df[show_cols]
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.dataframe(alert_df.tail(20), use_container_width=True)
    else:
        st.info("No alerts yet.")

# ---------------------------------------------------------------------------
# Regime history table
# ---------------------------------------------------------------------------

if regime_records:
    with st.expander("Regime History", expanded=False):
        reg_df = records_to_df(regime_records)
        show = [c for c in ["timestamp", "old_regime", "new_regime", "regime_probability", "confirmed"]
                if c in reg_df.columns]
        if show:
            st.dataframe(reg_df[show].sort_values("timestamp", ascending=False).head(30),
                         use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Daily P&L & Drawdown charts
# ---------------------------------------------------------------------------

if not main_df.empty and _PLOTLY:
    chart_row2_col1, chart_row2_col2 = st.columns(2)

    with chart_row2_col1:
        st.subheader("Daily P&L")
        if "daily_pnl" in main_df.columns and "timestamp" in main_df.columns:
            pnl_df = (
                main_df[["timestamp", "daily_pnl"]]
                .dropna()
                .sort_values("timestamp")
            )
            if not pnl_df.empty:
                colors = ["green" if v >= 0 else "red" for v in pnl_df["daily_pnl"]]
                fig = go.Figure(go.Bar(
                    x=pnl_df["timestamp"], y=pnl_df["daily_pnl"],
                    marker_color=colors,
                ))
                fig.update_layout(height=240, margin=dict(l=0,r=0,t=0,b=0),
                                  yaxis_title="P&L ($)")
                st.plotly_chart(fig, use_container_width=True)

    with chart_row2_col2:
        st.subheader("Drawdown from Peak")
        if "equity" in main_df.columns and "timestamp" in main_df.columns:
            dd_df = (
                main_df[["timestamp", "equity"]]
                .dropna()
                .sort_values("timestamp")
                .copy()
            )
            if not dd_df.empty:
                dd_df["peak"] = dd_df["equity"].cummax()
                dd_df["drawdown_pct"] = (dd_df["peak"] - dd_df["equity"]) / dd_df["peak"] * 100
                fig = px.area(
                    dd_df, x="timestamp", y="drawdown_pct",
                    color_discrete_sequence=["#cc3300"],
                    labels={"drawdown_pct": "Drawdown %", "timestamp": ""},
                )
                fig.update_yaxes(autorange="reversed")
                fig.update_layout(height=240, margin=dict(l=0,r=0,t=0,b=0))
                st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
st.caption(
    f"Last page load: {now}  |  "
    f"Auto-refresh: {'every 5s' if _AUTOREFRESH else 'disabled'}  |  "
    f"Snapshot age: {_SNAPSHOT_PATH.stat().st_mtime if _SNAPSHOT_PATH.exists() else 'N/A'}"
)
