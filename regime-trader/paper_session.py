"""
paper_session.py — Regime Trader Paper Trading Agent

Modes
-----
    python paper_session.py                # run one cycle and exit
    python paper_session.py --dry-run      # one cycle, print signals, skip orders
    python paper_session.py --close-all    # close all positions and exit
    python paper_session.py --loop         # continuous loop: wait for open, trade,
                                           # monitor stops every 30 min, repeat daily

Loop behaviour
--------------
    1. Waits for NYSE open (polls Alpaca clock).
    2. At open: fetches 5yr OHLCV, re-runs HMM, generates signals, submits orders.
    3. Every 30 min during session: fetches live prices, checks stop-loss levels.
       If a stop fires, submits a market SELL and re-runs the signal cycle to
       fill the freed slot.
    4. At close: prints daily P&L, resets daily circuit-breaker, sleeps until
       next open.
    5. Every 7 days the HMM is retrained from scratch.

Budget: $10K (max_exposure=10% of $100K account).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Rich console
# ---------------------------------------------------------------------------
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()

# ---------------------------------------------------------------------------
# Core imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from data.feature_engineering import FeatureEngineer
from core.hmm_engine import HMMEngine
from core.regime_strategies import Direction, StrategyOrchestrator
from core.risk_manager import PortfolioState, Position, RiskManager
from broker.alpaca_client import AlpacaClient
from broker.order_executor import OrderExecutor, SignalAction, TradeSignal


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

UNIVERSE       = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GOOGL"]
ACCOUNT_BUDGET = 10_000.0
MAX_POSITIONS  = 3
HISTORY_DAYS   = 1200
MODEL_PATH     = Path("models/hmm_paper.pkl")
SIGNAL_LOG     = Path("logs/last_signals.json")
MONITOR_INTERVAL_MIN = 30      # minutes between intraday stop checks

RISK_CFG = dict(
    max_risk_per_trade   = 0.01,
    max_exposure         = 0.10,
    max_leverage         = 1.0,
    max_single_position  = 0.04,
    max_concurrent       = MAX_POSITIONS,
    max_daily_trades     = 10,
    daily_dd_reduce      = 0.02,
    daily_dd_halt        = 0.03,
    weekly_dd_reduce     = 0.05,
    weekly_dd_halt       = 0.07,
    max_dd_from_peak     = 0.10,
    min_position_dollars = 200.0,
    lock_file            = "paper_halted.lock",
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def fetch_bars(data_client: StockHistoricalDataClient,
               symbols: list[str]) -> dict[str, pd.DataFrame]:
    end   = datetime.now(timezone.utc) - timedelta(days=1)
    start = end - timedelta(days=HISTORY_DAYS)
    console.print(f"[cyan]Fetching {HISTORY_DAYS}d daily bars for {symbols}...[/cyan]")

    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
    )
    raw = data_client.get_stock_bars(req)

    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            bars = raw[sym]
            df = pd.DataFrame(
                [{"open": b.open, "high": b.high, "low": b.low,
                  "close": b.close, "volume": b.volume} for b in bars],
                index=pd.DatetimeIndex([b.timestamp for b in bars]),
            )
            df.index = df.index.tz_localize(None)
            result[sym] = df
            console.print(f"  {sym}: {len(df)} bars  last=${df['close'].iloc[-1]:.2f}")
        except Exception as e:
            console.print(f"  [yellow]WARNING: {sym} fetch failed: {e}[/yellow]")
    return result


def build_combined_ohlcv(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average OHLCV across symbols (market-level HMM features)."""
    closes  = pd.DataFrame({s: b["close"]  for s, b in bars.items()}).dropna()
    highs   = pd.DataFrame({s: b["high"]   for s, b in bars.items()}).dropna()
    lows    = pd.DataFrame({s: b["low"]    for s, b in bars.items()}).dropna()
    volumes = pd.DataFrame({s: b["volume"] for s, b in bars.items()}).dropna()
    idx = closes.index
    return pd.DataFrame({
        "open": closes.loc[idx].mean(axis=1), "high": highs.loc[idx].mean(axis=1),
        "low":  lows.loc[idx].mean(axis=1),   "close": closes.loc[idx].mean(axis=1),
        "volume": volumes.loc[idx].mean(axis=1),
    }, index=idx)


def get_current_prices(data_client: StockHistoricalDataClient,
                       symbols: list[str]) -> dict[str, float]:
    """Fetch latest bar price for each symbol (intraday use)."""
    try:
        req  = StockLatestBarRequest(symbol_or_symbols=symbols)
        bars = data_client.get_stock_latest_bar(req)
        return {sym: float(bars[sym].close) for sym in symbols if sym in bars}
    except Exception as e:
        console.print(f"[yellow]Live price fetch failed: {e}[/yellow]")
        return {}


# ---------------------------------------------------------------------------
# Market analysis helpers
# ---------------------------------------------------------------------------

def analyse_market(bars: dict[str, pd.DataFrame]) -> dict:
    spy = bars.get("SPY", next(iter(bars.values())))
    c   = spy["close"]
    r   = np.log(c).diff().dropna()
    return dict(
        vol5d=float(r.tail(5).std()  * np.sqrt(252) * 100),
        vol20d=float(r.tail(20).std() * np.sqrt(252) * 100),
        ret5d=float((c.iloc[-1] / c.iloc[-6]  - 1) * 100),
        ret20d=float((c.iloc[-1] / c.iloc[-21] - 1) * 100),
        above_sma50=bool(c.iloc[-1] > c.tail(50).mean()),
        above_sma200=bool(c.iloc[-1] > c.tail(200).mean()),
        latest_price=float(c.iloc[-1]),
        latest_date=str(c.index[-1].date()),
    )


def classify_vol_regime(vol20d: float) -> str:
    return "LOW_VOL" if vol20d < 14 else ("MID_VOL" if vol20d < 22 else "HIGH_VOL")


# ---------------------------------------------------------------------------
# HMM helpers
# ---------------------------------------------------------------------------

def _make_engine() -> HMMEngine:
    return HMMEngine(
        n_candidates=[3, 4, 5, 6, 7], n_init=5, min_train_bars=200,
        stability_bars=3, flicker_window=20, flicker_threshold=4, random_state=42,
    )


def load_or_train_hmm(features: pd.DataFrame) -> HMMEngine:
    MODEL_PATH.parent.mkdir(exist_ok=True)
    engine = _make_engine()
    if MODEL_PATH.exists():
        age_d = (datetime.now() - datetime.fromtimestamp(MODEL_PATH.stat().st_mtime)).days
        if age_d < 7:
            console.print(f"[cyan]Loading cached HMM ({age_d}d old)...[/cyan]")
            engine.load(MODEL_PATH)
            return engine
        console.print(f"[yellow]HMM model is {age_d}d old — retraining...[/yellow]")
    console.print("[cyan]Training HMM (BIC over 3-7 states)...[/cyan]")
    engine.fit(features)
    engine.save(MODEL_PATH)
    console.print(f"[green]HMM fitted: {engine._model.n_components} states -> {MODEL_PATH}[/green]")
    return engine


# ---------------------------------------------------------------------------
# Portfolio state from Alpaca
# ---------------------------------------------------------------------------

def get_portfolio_state(tc: TradingClient, rm: RiskManager) -> PortfolioState:
    acct = tc.get_account()
    equity = float(acct.equity)
    raw_positions = tc.get_all_positions()

    positions: dict[str, Position] = {}
    for p in raw_positions:
        sym = str(p.symbol)
        positions[sym] = Position(
            symbol=sym, shares=int(float(p.qty)),
            avg_cost=float(p.avg_entry_price),
            market_price=float(p.current_price),
            market_value=float(p.market_value),
            stop_loss=float(p.avg_entry_price) * 0.95,
        )

    cb_status = rm.circuit_breaker.check()
    return PortfolioState(
        equity=equity, cash=float(acct.cash),
        buying_power=float(acct.buying_power),
        positions=positions,
        daily_pnl=float(acct.equity) - float(acct.last_equity),
        weekly_pnl=0.0, peak_equity=equity, drawdown=0.0,
        circuit_breaker_status=cb_status.value,
        flicker_rate=0.0, daily_trade_count=0,
    )


# ---------------------------------------------------------------------------
# Stop-loss monitoring
# ---------------------------------------------------------------------------

def check_stop_losses(tc: TradingClient,
                      data_client: StockHistoricalDataClient,
                      positions: dict[str, Position]) -> list[str]:
    """Check live prices vs stop levels. Submit market sells on triggers."""
    if not positions:
        return []

    prices    = get_current_prices(data_client, list(positions.keys()))
    triggered = []

    console.print("[bold]Stop-loss check:[/bold]")
    for sym, pos in positions.items():
        price = prices.get(sym)
        if price is None:
            console.print(f"  {sym}: [yellow]no price[/yellow]")
            continue
        gap   = (price - pos.stop_loss) / price * 100
        color = "green" if gap > 2 else ("yellow" if gap > 0 else "red")
        console.print(
            f"  {sym}: price=${price:.2f}  stop=${pos.stop_loss:.2f}  "
            f"gap=[{color}]{gap:+.1f}%[/{color}]"
        )
        if price <= pos.stop_loss:
            console.print(f"  [bold red]>>> STOP TRIGGERED: {sym}[/bold red]")
            try:
                order = tc.submit_order(MarketOrderRequest(
                    symbol=sym, qty=int(pos.shares),
                    side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
                ))
                console.print(
                    f"  [green]STOP SELL submitted: {sym} x{pos.shares} "
                    f"(id={str(order.id)[:8]}...)[/green]"
                )
                triggered.append(sym)
            except Exception as e:
                console.print(f"  [red]Stop sell failed for {sym}: {e}[/red]")

    return triggered


# ---------------------------------------------------------------------------
# Signal persistence (for dashboard reasoning display)
# ---------------------------------------------------------------------------

def save_signal_log(signals_with_decisions: list,
                    regime_label: str, strat_name: str) -> None:
    SIGNAL_LOG.parent.mkdir(exist_ok=True)
    rows = []
    for sig, dec in signals_with_decisions:
        rows.append({
            "symbol":        sig.symbol,
            "direction":     sig.direction.value,
            "strategy":      sig.strategy_name,
            "entry":         sig.entry_price,
            "stop":          sig.stop_loss,
            "stop_dist_pct": ((sig.entry_price - sig.stop_loss) / sig.entry_price * 100
                              if sig.entry_price > 0 else 0),
            "size_pct":      sig.position_size_pct * 100,
            "leverage":      sig.leverage,
            "confidence":    sig.confidence,
            "reasoning":     sig.reasoning,
            "metadata":      sig.metadata or {},
            "approved":      dec.approved,
            "adj_size_pct":  dec.position_size_pct * 100 if dec.approved else 0,
            "rejection":     dec.rejection_reason or "",
            "modifications": dec.modifications or [],
        })
    data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "regime":    regime_label,
        "strategy":  strat_name,
        "signals":   rows,
    }
    SIGNAL_LOG.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_market_summary(mkt: dict, regime_label: str, confidence: float, vol_cat: str):
    color = {"LOW_VOL": "green", "MID_VOL": "yellow", "HIGH_VOL": "red"}.get(vol_cat, "white")
    console.print(Panel(
        f"[bold]Date:[/bold] {mkt['latest_date']}   [bold]SPY:[/bold] ${mkt['latest_price']:.2f}\n"
        f"[bold]5d ret:[/bold] {mkt['ret5d']:+.1f}%   [bold]20d ret:[/bold] {mkt['ret20d']:+.1f}%\n"
        f"[bold]20d vol:[/bold] {mkt['vol20d']:.1f}%  "
        f"[bold]Vol regime:[/bold] [{color}]{vol_cat}[/{color}]\n"
        f"[bold]SMA50:[/bold] {'ABOVE' if mkt['above_sma50'] else 'BELOW'}   "
        f"[bold]SMA200:[/bold] {'ABOVE' if mkt['above_sma200'] else 'BELOW'}\n"
        f"[bold]HMM Regime:[/bold] [bold cyan]{regime_label}[/bold cyan]   "
        f"[bold]Confidence:[/bold] {confidence*100:.1f}%",
        title="[bold]Market Conditions[/bold]", box=box.ROUNDED,
    ))


def print_signals_table(signals_with_decisions: list):
    t = Table(title="Generated Signals", box=box.SIMPLE_HEAVY)
    for col in ["Symbol", "Direction", "Strategy", "Entry", "Stop",
                "Size %", "Leverage", "Risk Decision", "Adj Size %"]:
        t.add_column(col)
    for sig, dec in signals_with_decisions:
        approved = "[green]APPROVED[/green]" if dec.approved else "[red]REJECTED[/red]"
        reason   = "" if dec.approved else f"\n[dim]{dec.rejection_reason[:60]}[/dim]"
        t.add_row(
            sig.symbol, sig.direction.value, sig.strategy_name,
            f"${sig.entry_price:.2f}", f"${sig.stop_loss:.2f}",
            f"{sig.position_size_pct*100:.1f}%", f"{sig.leverage:.2f}x",
            approved + reason,
            f"{dec.position_size_pct*100:.1f}%" if dec.approved else "—",
        )
    console.print(t)


def print_portfolio(portfolio: PortfolioState, budget: float):
    if not portfolio.positions:
        console.print("  [dim]No open positions[/dim]")
        deployed = 0.0
    else:
        t = Table(title="Portfolio State", box=box.SIMPLE_HEAVY)
        for col in ["Symbol", "Qty", "Avg Cost", "Price", "Mkt Value", "P&L", "Stop", "Weight"]:
            t.add_column(col)
        for sym, pos in portfolio.positions.items():
            pnl = pos.unrealized_pnl
            pnl_str = f"[green]+${pnl:.2f}[/green]" if pnl >= 0 else f"[red]-${abs(pnl):.2f}[/red]"
            t.add_row(
                sym, str(pos.shares),
                f"${pos.avg_cost:.2f}", f"${pos.market_price:.2f}",
                f"${pos.market_value:.2f}", pnl_str,
                f"${pos.stop_loss:.2f}",
                f"{pos.weight(portfolio.equity)*100:.1f}%",
            )
        console.print(t)
        deployed = sum(p.market_value for p in portfolio.positions.values())

    console.print(
        f"  Equity: [bold]${portfolio.equity:,.2f}[/bold]   "
        f"Cash: ${portfolio.cash:,.2f}   "
        f"Deployed: ${deployed:,.2f} / ${budget:,.0f}   "
        f"Daily P&L: [{'green' if portfolio.daily_pnl >= 0 else 'red'}]"
        f"{portfolio.daily_pnl:+,.2f}[/]"
    )


# ---------------------------------------------------------------------------
# Core trading cycle
# ---------------------------------------------------------------------------

def _run_trading_cycle(tc: TradingClient,
                       data_client: StockHistoricalDataClient,
                       rm: RiskManager,
                       executor: OrderExecutor,
                       dry_run: bool = False) -> dict:
    """
    One complete trading cycle: fetch -> HMM -> signals -> risk -> orders.
    Returns a summary dict. Saves signal log to SIGNAL_LOG.
    """
    # 1. Fetch data
    bars = fetch_bars(data_client, UNIVERSE)
    if len(bars) < 2:
        console.print("[red]ERROR: insufficient symbol data — skipping cycle.[/red]")
        return {}

    # 2. Market context
    mkt     = analyse_market(bars)
    vol_cat = classify_vol_regime(mkt["vol20d"])

    # 3. HMM
    combined = build_combined_ohlcv(bars)
    fe       = FeatureEngineer()
    features = fe.build_hmm_features(combined)
    console.print(f"[cyan]Feature matrix: {features.shape}[/cyan]")

    engine        = load_or_train_hmm(features)
    state         = engine.predict(features)
    regime_label  = state.label
    confidence    = state.probability
    is_flickering = engine.is_flickering()

    print_market_summary(mkt, regime_label, confidence, vol_cat)
    console.print(
        f"  state_id={state.state_id}  confirmed={state.is_confirmed}  "
        f"consecutive={state.consecutive_bars}  flickering={is_flickering}\n"
    )

    uncertain = (confidence < 0.55) or is_flickering or (not state.is_confirmed)
    if uncertain:
        console.print(
            "[yellow]Uncertainty mode — sizes halved, leverage=1.0x[/yellow]\n"
        )

    # 4. Strategy
    orchestrator = StrategyOrchestrator(
        regime_infos=engine._regime_infos,
        min_confidence=0.55,
        rebalance_threshold=0.05,
    )
    strat_obj = orchestrator._get_strategy_for_regime(state.state_id)
    vol_rank  = orchestrator.get_vol_rank(state.state_id)
    console.print(
        f"[bold]Strategy:[/bold] [cyan]{strat_obj.name}[/cyan]   "
        f"Vol rank: {('%.2f' % vol_rank) if vol_rank is not None else '?'}   "
        f"Regime: {regime_label}\n"
    )

    # 5. Portfolio
    portfolio = get_portfolio_state(tc, rm)
    console.print("[bold]Current Positions:[/bold]")
    print_portfolio(portfolio, ACCOUNT_BUDGET)
    console.print()

    latest_prices = {sym: float(df["close"].iloc[-1]) for sym, df in bars.items() if not df.empty}

    # 6. Signals
    raw_signals = orchestrator.generate_signals(
        symbols=UNIVERSE, bars=bars, regime_state=state,
        is_flickering=is_flickering,
        current_weights={sym: pos.weight(portfolio.equity)
                         for sym, pos in portfolio.positions.items()},
    )
    console.print(f"[cyan]{len(raw_signals)} raw signal(s)[/cyan]")

    # 7. Risk validation (virtual portfolio accumulation)
    signals_with_decisions = []
    approved_signals       = []
    virtual_positions      = dict(portfolio.positions)

    for sig in raw_signals:
        vp = PortfolioState(
            equity=portfolio.equity, cash=portfolio.cash,
            buying_power=portfolio.buying_power, positions=virtual_positions,
            daily_pnl=portfolio.daily_pnl, weekly_pnl=portfolio.weekly_pnl,
            peak_equity=portfolio.peak_equity, drawdown=portfolio.drawdown,
            circuit_breaker_status=portfolio.circuit_breaker_status,
            flicker_rate=portfolio.flicker_rate,
            daily_trade_count=portfolio.daily_trade_count,
        )
        dec = rm.validate_signal(sig, vp)
        signals_with_decisions.append((sig, dec))
        if dec.approved:
            price = latest_prices.get(sig.symbol, sig.entry_price)
            mv    = dec.position_size_pct * portfolio.equity
            virtual_positions[sig.symbol] = Position(
                symbol=sig.symbol, shares=max(1, int(mv / price)),
                avg_cost=price, market_price=price, market_value=mv,
                stop_loss=sig.stop_loss,
            )
            approved_signals.append((sig, dec))

    if signals_with_decisions:
        print_signals_table(signals_with_decisions)
    else:
        console.print(
            f"[yellow]No signals — regime={regime_label} "
            f"conf={confidence:.0%} positions={len(portfolio.positions)}[/yellow]\n"
        )

    # Persist signal reasoning
    save_signal_log(signals_with_decisions, regime_label, strat_obj.name)

    # 8. Orders
    order_results = []
    if not approved_signals:
        console.print("[dim]No approved signals to submit.[/dim]")
    elif dry_run:
        console.print("\n[yellow][DRY RUN] Skipping order submission.[/yellow]")
        for sig, dec in approved_signals:
            qty = max(1, int(dec.position_size_pct * portfolio.equity
                             / latest_prices.get(sig.symbol, 1)))
            console.print(
                f"  [DRY RUN] BUY {qty} x {sig.symbol} @ "
                f"${latest_prices.get(sig.symbol, 0):.2f}  "
                f"stop=${sig.stop_loss:.2f}"
            )
    else:
        console.print(f"\n[bold]Submitting {len(approved_signals)} order(s)...[/bold]")
        for sig, dec in approved_signals:
            price = latest_prices.get(sig.symbol, 0.0)
            if price <= 0:
                console.print(f"  [yellow]Skipping {sig.symbol}: no price[/yellow]")
                continue
            qty = max(1, int(dec.position_size_pct * portfolio.equity / price))
            console.print(
                f"  BUY {qty} x {sig.symbol} @ ~${price:.2f}  "
                f"stop=${sig.stop_loss:.2f}  est=${qty*price:,.0f}"
            )
            ts = TradeSignal(
                symbol=sig.symbol, action=SignalAction.BUY,
                target_weight=dec.position_size_pct,
                confidence=sig.confidence,
                rationale=sig.reasoning[:120],
                stop_price=sig.stop_loss,
            )
            result = executor.execute([ts], equity=portfolio.equity,
                                      prices={sig.symbol: price})
            if result:
                order_results.append((sig.symbol, "BUY", result[0]))
                time.sleep(0.3)

        if order_results:
            t = Table(title="Order Submissions", box=box.SIMPLE_HEAVY)
            for col in ["Symbol", "Action", "Status", "Order ID", "Notes"]:
                t.add_column(col)
            for sym, action, r in order_results:
                sc = {
                    "SUBMITTED": "[green]SUBMITTED[/green]",
                    "FILLED":    "[green]FILLED[/green]",
                    "REJECTED":  "[yellow]REJECTED[/yellow]",
                    "ERROR":     "[red]ERROR[/red]",
                }.get(r.status.name, r.status.name)
                oid   = str(r.order.id)[:16] + "..." if r.order else "—"
                notes = r.error_message[:50] if r.error_message else ""
                t.add_row(sym, action, sc, oid, notes)
            console.print(t)

    # 9. Final snapshot
    console.rule("[bold]Final Portfolio[/bold]")
    time.sleep(1)
    final = get_portfolio_state(tc, rm)
    print_portfolio(final, ACCOUNT_BUDGET)

    submitted = sum(1 for _, _, r in order_results if r.status.name == "SUBMITTED")
    return dict(
        regime=regime_label, confidence=confidence, strategy=strat_obj.name,
        n_raw=len(raw_signals), n_approved=len(approved_signals),
        n_submitted=submitted, equity=final.equity,
        n_positions=len(final.positions),
    )


# ---------------------------------------------------------------------------
# Market clock helpers
# ---------------------------------------------------------------------------

def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def wait_for_market_open(tc: TradingClient) -> None:
    """Block until NYSE is open. Logs countdown every 10 minutes."""
    logged_intervals = set()
    while True:
        clock = tc.get_clock()
        if clock.is_open:
            console.print(
                f"[green]{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} "
                f"— Market is OPEN[/green]"
            )
            return

        next_open = _to_utc(clock.next_open)
        now       = datetime.now(timezone.utc)
        secs      = max(0, (next_open - now).total_seconds())
        h, m      = int(secs // 3600), int((secs % 3600) // 60)

        # Log at most once per 10-minute bucket
        bucket = int(secs // 600)
        if bucket not in logged_intervals:
            logged_intervals.add(bucket)
            console.print(
                f"[dim]{now.strftime('%H:%M:%S UTC')} — Market closed. "
                f"Next open: {next_open.strftime('%Y-%m-%d %H:%M UTC')} "
                f"(in {h}h {m}m)[/dim]"
            )

        # Sleep: 10 min when >1 h away, 1 min when close
        sleep_secs = 600 if secs > 3600 else 60 if secs > 120 else 10
        time.sleep(min(sleep_secs, max(10, secs - 5)))


# ---------------------------------------------------------------------------
# Single-shot session (original behaviour)
# ---------------------------------------------------------------------------

def run_session(dry_run: bool = False, close_all: bool = False) -> None:
    console.rule("[bold blue]Regime Trader — Paper Session[/bold blue]")
    console.print(
        f"Mode: [bold]{'DRY RUN' if dry_run else 'LIVE PAPER'}[/bold]   "
        f"Budget: [bold]${ACCOUNT_BUDGET:,.0f}[/bold]   Universe: {UNIVERSE}"
    )

    key = os.getenv("ALPACA_API_KEY", "")
    sec = os.getenv("ALPACA_SECRET_KEY", "")
    if not (key and sec):
        console.print("[red]ERROR: ALPACA_API_KEY / ALPACA_SECRET_KEY not set.[/red]")
        sys.exit(1)

    tc          = TradingClient(key, sec, paper=True)
    data_client = StockHistoricalDataClient(key, sec)
    ac          = tc.get_account()
    console.print(
        f"[green]Connected — Account {str(ac.id)[:8]}... "
        f"Equity=${float(ac.equity):,.2f}[/green]\n"
    )

    if close_all:
        console.print("[yellow]Closing all open positions...[/yellow]")
        for p in tc.get_all_positions():
            try:
                tc.close_position(p.symbol)
                console.print(f"  [green]Closed {p.symbol}[/green]")
                time.sleep(0.5)
            except Exception as e:
                console.print(f"  [red]Failed to close {p.symbol}: {e}[/red]")
        return

    alpaca_client = AlpacaClient(api_key=key, secret_key=sec, paper=True)
    rm            = RiskManager(**RISK_CFG)
    executor      = OrderExecutor(
        client=alpaca_client, risk_manager=rm,
        use_limit_orders=False, max_retries=2,
    )

    summary = _run_trading_cycle(tc, data_client, rm, executor, dry_run=dry_run)
    if summary:
        console.print(Panel(
            f"[bold]Session complete[/bold]\n"
            f"Regime: [cyan]{summary['regime']}[/cyan]  "
            f"Confidence: {summary['confidence']*100:.1f}%  "
            f"Strategy: {summary['strategy']}\n"
            f"Signals: {summary['n_raw']} generated  "
            f"{summary['n_approved']} approved  "
            f"{summary['n_submitted']} submitted\n"
            f"Equity: ${summary['equity']:,.2f}  "
            f"Positions: {summary['n_positions']}",
            title="[bold blue]Summary[/bold blue]", box=box.ROUNDED,
        ))


# ---------------------------------------------------------------------------
# Continuous loop
# ---------------------------------------------------------------------------

def run_loop(dry_run: bool = False) -> None:
    """
    Continuous trading agent:
      - Waits for NYSE open
      - Runs full trading cycle at open
      - Checks stop-losses every MONITOR_INTERVAL_MIN minutes
      - Prints daily summary at close
      - Repeats next day
    """
    console.rule("[bold magenta]Regime Trader — Continuous Loop[/bold magenta]")
    console.print(
        f"Budget: [bold]${ACCOUNT_BUDGET:,.0f}[/bold]   "
        f"Universe: {UNIVERSE}   "
        f"Monitor interval: {MONITOR_INTERVAL_MIN} min\n"
        f"[dim]Press Ctrl+C to stop.[/dim]\n"
    )

    key = os.getenv("ALPACA_API_KEY", "")
    sec = os.getenv("ALPACA_SECRET_KEY", "")
    if not (key and sec):
        console.print("[red]ERROR: ALPACA_API_KEY / ALPACA_SECRET_KEY not set.[/red]")
        sys.exit(1)

    tc            = TradingClient(key, sec, paper=True)
    data_client   = StockHistoricalDataClient(key, sec)
    alpaca_client = AlpacaClient(api_key=key, secret_key=sec, paper=True)
    rm            = RiskManager(**RISK_CFG)
    executor      = OrderExecutor(
        client=alpaca_client, risk_manager=rm,
        use_limit_orders=False, max_retries=2,
    )

    ac = tc.get_account()
    console.print(
        f"[green]Connected — Account {str(ac.id)[:8]}... "
        f"Equity=${float(ac.equity):,.2f}[/green]\n"
    )

    day_count = 0

    try:
        while True:
            # ── Wait for market open ──────────────────────────────────────
            wait_for_market_open(tc)
            day_count += 1
            now_str = datetime.now().strftime("%Y-%m-%d")
            console.rule(
                f"[bold blue]Trading Day {day_count} — {now_str}[/bold blue]"
            )

            # Reset daily circuit-breaker
            portfolio = get_portfolio_state(tc, rm)
            rm.circuit_breaker.reset_daily(portfolio.equity)

            # ── Full trading cycle at open ────────────────────────────────
            try:
                summary = _run_trading_cycle(
                    tc, data_client, rm, executor, dry_run=dry_run
                )
            except Exception as e:
                console.print(f"[red]Trading cycle error: {e}[/red]")
                import traceback; traceback.print_exc()
                summary = {}

            # ── Intraday monitoring loop ──────────────────────────────────
            check_count = 0
            while True:
                clock = tc.get_clock()
                if not clock.is_open:
                    break

                # Sleep until next check (30 min or close, whichever sooner)
                close_dt  = _to_utc(clock.next_close)
                check_at  = datetime.now(timezone.utc) + timedelta(
                    minutes=MONITOR_INTERVAL_MIN
                )
                wake_at   = min(close_dt, check_at)
                sleep_sec = max(30, (wake_at - datetime.now(timezone.utc)).total_seconds())

                console.print(
                    f"[dim]{datetime.now().strftime('%H:%M:%S')} — "
                    f"next check in {sleep_sec/60:.0f} min  "
                    f"(close at {close_dt.strftime('%H:%M UTC')})[/dim]"
                )
                time.sleep(sleep_sec)

                # Re-check after sleep — market may have just closed
                clock = tc.get_clock()
                if not clock.is_open:
                    break

                check_count += 1
                console.rule(
                    f"[dim]Intraday Check {check_count} — "
                    f"{datetime.now().strftime('%H:%M:%S')}[/dim]"
                )

                try:
                    portfolio = get_portfolio_state(tc, rm)
                    stops_hit = check_stop_losses(
                        tc, data_client, portfolio.positions
                    )

                    if stops_hit:
                        console.print(
                            f"\n[yellow]{len(stops_hit)} stop(s) triggered "
                            f"({', '.join(stops_hit)}) — running new signal cycle[/yellow]"
                        )
                        time.sleep(5)  # let sells settle
                        _run_trading_cycle(
                            tc, data_client, rm, executor, dry_run=dry_run
                        )
                    else:
                        # Just log P&L
                        portfolio = get_portfolio_state(tc, rm)
                        print_portfolio(portfolio, ACCOUNT_BUDGET)

                except Exception as e:
                    console.print(f"[red]Intraday check error: {e}[/red]")

            # ── End of day ────────────────────────────────────────────────
            console.rule("[bold]Market Closed — End of Day[/bold]")
            portfolio = get_portfolio_state(tc, rm)
            print_portfolio(portfolio, ACCOUNT_BUDGET)
            console.print(Panel(
                f"Day {day_count} — {now_str}\n"
                f"Daily P&L: [{'green' if portfolio.daily_pnl >= 0 else 'red'}]"
                f"{portfolio.daily_pnl:+,.2f}[/]\n"
                f"Equity: ${portfolio.equity:,.2f}  "
                f"Positions: {len(portfolio.positions)}\n"
                f"Intraday checks: {check_count}",
                title="[bold]Day Summary[/bold]", box=box.ROUNDED,
            ))

            # Daily circuit-breaker state carries to weekly; do NOT reset peak.
            # Reset daily only:
            rm.circuit_breaker.reset_daily(portfolio.equity)

    except KeyboardInterrupt:
        console.print("\n[yellow]Loop stopped by user.[/yellow]")
        portfolio = get_portfolio_state(tc, rm)
        console.print(
            f"Final equity: ${portfolio.equity:,.2f}  "
            f"Open positions: {len(portfolio.positions)}"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regime Trader — Paper Session")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Print signals, skip order submission")
    parser.add_argument("--close-all", action="store_true",
                        help="Close all positions and exit")
    parser.add_argument("--loop",      action="store_true",
                        help="Continuous loop: wait for open, trade, monitor, repeat")
    args = parser.parse_args()

    if args.loop:
        run_loop(dry_run=args.dry_run)
    else:
        run_session(dry_run=args.dry_run, close_all=args.close_all)
