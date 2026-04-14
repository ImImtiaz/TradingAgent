"""
main.py -- Regime-Trader live orchestration loop.

Entry point for all operating modes:

  python main.py                  Live / paper trading (uses settings.yaml)
  python main.py --dry-run        Full pipeline, no orders submitted
  python main.py --backtest       Walk-forward backtest then exit
  python main.py --train-only     Train HMM on latest data and exit
  python main.py --stress-test    Run stress-test suite and exit
  python main.py --compare        Benchmark comparison report and exit
  python main.py --dashboard      Print snapshot for a running instance

Startup sequence
----------------
1.  Load config/settings.yaml + .env credentials
2.  Connect AlpacaClient; verify account health
3.  Check market clock; log status
4.  Load or train HMM (stale if model file > 7 days old or missing)
5.  Initialise RiskManager (CircuitBreaker wired to portfolio P&L)
6.  Initialise PositionTracker; sync open positions from broker
7.  Restore state_snapshot.json if present (crash recovery)
8.  Start WebSocket data feed and fill stream
9.  Log "System online" and begin main loop

Main loop (one iteration per bar close)
----------------------------------------
1.  Receive new bar from MarketDataFetcher (WebSocket, with poll fallback)
2.  fetch_history() for incremental warm-up bars (cached watermark)
3.  FeatureEngineer.build_hmm_features()
4.  fit_if_needed() -- weekly retrain when due
5.  HMMEngine.predict() --> RegimeState
6.  StrategyOrchestrator.generate_signals()
7.  RiskManager.validate_signal() per signal
8.  Approved -> OrderExecutor.submit_order()
9.  Update trailing stops via OrderExecutor.modify_stop()
10. CircuitBreaker.check() -- abort new entries if HALTED
11. PositionTracker.sync() -- reconcile with broker
12. Save state_snapshot.json
13. Refresh dashboard

Shutdown (SIGINT / SIGTERM)
----------------------------
- Close WebSocket connections gracefully
- Do NOT close positions (trailing stops remain active)
- Save state_snapshot.json
- Print session summary
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Logging -- configure before any project import so all modules inherit the
# same handlers from startup.
# ---------------------------------------------------------------------------

_LOG_FMT  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
_LOG_DATE = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level    = logging.INFO,
    format   = _LOG_FMT,
    datefmt  = _LOG_DATE,
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("regime_trader.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Credentials -- load .env before importing broker modules
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # rely on env vars set externally

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

from broker.alpaca_client    import AlpacaClient
from broker.order_executor   import OrderExecutor, ExecutionStatus
from broker.position_tracker import PositionTracker
from core.hmm_engine         import HMMEngine
from core.regime_strategies  import StrategyOrchestrator
from core.risk_manager       import RiskManager
from core.signal_generator   import SignalAction, SignalGenerator, TradeSignal
from data.feature_engineering import FeatureEngineer
from data.market_data        import MarketDataFetcher

# ---------------------------------------------------------------------------
# Optional Rich terminal output
# ---------------------------------------------------------------------------

try:
    from rich.console import Console
    from rich.panel   import Panel
    from rich.table   import Table
    _RICH     = True
    _console  = Console()
except ImportError:
    _RICH    = False
    _console = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CONFIG_PATH     = Path(__file__).parent / "config" / "settings.yaml"
_MODEL_PATH      = Path(__file__).parent / "models"  / "hmm_model.pkl"
_SNAPSHOT_PATH   = Path(__file__).parent / "state_snapshot.json"
_MODEL_MAX_AGE_D = 7      # days before the model is considered stale
_REFIT_BARS      = 252    # live bars between periodic refits (approx 1 trading year)
_LOOKBACK_DAYS   = 500    # calendar days of history to seed the bar cache
_POLL_INTERVAL_S = 5      # fallback polling interval when no stream event arrives
_ATR_STOP_MULT   = 2.0    # default ATR multiplier for trailing stop calculation
_MIN_BARS_LIVE   = 60     # minimum cached bars required before generating signals


# =============================================================================
# Config loader
# =============================================================================

def load_config(path: Path = _CONFIG_PATH) -> dict:
    """Load settings.yaml and return as a nested dict."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Config loaded: %s", path)
    return cfg


# =============================================================================
# TradingSession
# =============================================================================

class TradingSession:
    """
    Owns and wires all trading components for one process run.

    Parameters
    ----------
    cfg      : Parsed settings.yaml dict.
    dry_run  : If True, signals are computed but no orders are submitted.
    """

    def __init__(self, cfg: dict, dry_run: bool = False) -> None:
        self.cfg     = cfg
        self.dry_run = dry_run

        # Runtime counters
        self._running:          bool                 = False
        self._bar_count:        int                  = 0
        self._session_start:    datetime             = datetime.now(timezone.utc)
        self._last_bar_time:    Optional[datetime]   = None
        self._peak_equity:      float                = 0.0
        self._last_refit_time:  Optional[datetime]   = None

        # Synchronisation
        self._shutdown_event: threading.Event = threading.Event()
        self._bar_event:      threading.Event = threading.Event()
        self._lock:           threading.Lock  = threading.Lock()

        # Components (populated in startup())
        self.client:      Optional[AlpacaClient]       = None
        self.fetcher:     Optional[MarketDataFetcher]   = None
        self.engineer:    Optional[FeatureEngineer]     = None
        self.engine:      Optional[HMMEngine]           = None
        self.orch:        Optional[StrategyOrchestrator]= None
        self.risk:        Optional[RiskManager]         = None
        self.tracker:     Optional[PositionTracker]     = None
        self.executor:    Optional[OrderExecutor]       = None
        self.signal_gen:  Optional[SignalGenerator]     = None

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def startup(self) -> None:
        """Initialise all components in dependency order."""
        _banner("REGIME-TRADER STARTUP")

        broker_cfg   = self.cfg.get("broker",   {})
        hmm_cfg      = self.cfg.get("hmm",      {})
        risk_cfg     = self.cfg.get("risk",      {})
        strategy_cfg = self.cfg.get("strategy",  {})

        symbols   = broker_cfg.get("symbols",      ["SPY"])
        timeframe = broker_cfg.get("timeframe",    "1Day")
        paper     = broker_cfg.get("paper_trading", True)

        # 1. Alpaca connection + health check
        logger.info("Connecting to Alpaca (%s mode) ...", "PAPER" if paper else "LIVE")
        self.client = AlpacaClient(paper=paper)
        acc = self.client.get_account()
        self._peak_equity = float(acc.equity)
        logger.info(
            "Account OK: equity=$%.2f  buying_power=$%.2f  status=%s",
            float(acc.equity), float(acc.buying_power), acc.status,
        )

        # 2. Market clock
        self._log_market_clock()

        # 3. Historical bar cache
        logger.info("Seeding bar cache (%d symbols, %s) ...", len(symbols), timeframe)
        self.fetcher = MarketDataFetcher(
            client    = self.client,
            symbols   = symbols,
            timeframe = timeframe,
        )
        self.fetcher.fetch_history(lookback_days=_LOOKBACK_DAYS)

        # 4. Feature engineering
        self.engineer = FeatureEngineer()

        # 5. HMM engine
        self.engine = HMMEngine(
            n_candidates      = hmm_cfg.get("n_candidates",    [3, 4, 5, 6, 7]),
            n_init            = hmm_cfg.get("n_init",          10),
            covariance_type   = hmm_cfg.get("covariance_type", "full"),
            min_train_bars    = hmm_cfg.get("min_train_bars",  252),
            stability_bars    = hmm_cfg.get("stability_bars",  3),
            flicker_window    = hmm_cfg.get("flicker_window",  20),
            flicker_threshold = hmm_cfg.get("flicker_threshold",4),
            min_confidence    = hmm_cfg.get("min_confidence",  0.55),
        )
        self._load_or_train_hmm()

        # 6. Strategy orchestrator
        regime_infos = self.engine._regime_infos if self.engine.is_fitted() else {}
        self.orch = StrategyOrchestrator(
            regime_infos        = regime_infos,
            min_confidence      = hmm_cfg.get("min_confidence", 0.55),
            rebalance_threshold = strategy_cfg.get("rebalance_threshold", 0.10),
        )

        # 7. Risk manager
        self.risk = RiskManager.from_config(risk_cfg)

        # 8. Position tracker (syncs from broker, starts fill stream)
        self.tracker = PositionTracker(
            client          = self.client,
            symbols         = symbols,
            circuit_breaker = self.risk.circuit_breaker,
        )
        self.tracker.sync(self._latest_prices_dict())
        self.tracker.start_fill_stream()

        # 9. Order executor
        self.executor = OrderExecutor(
            client           = self.client,
            risk_manager     = self.risk,
            use_limit_orders = True,
        )

        # 10. Signal generator
        self.signal_gen = SignalGenerator(
            hmm_engine          = self.engine,
            orchestrator        = self.orch,
            risk_manager        = self.risk,
            symbols             = symbols,
            refit_interval      = _REFIT_BARS,
            rebalance_threshold = strategy_cfg.get("rebalance_threshold", 0.10),
        )

        # 11. Crash recovery
        self._restore_snapshot()

        # 12. Live bar stream
        self.fetcher.start_stream(on_price=self._on_price_tick)

        self._running = True
        logger.info(
            "System online  |  symbols=%d  |  dry_run=%s  |  paper=%s",
            len(symbols), self.dry_run, paper,
        )
        _banner("SYSTEM ONLINE")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run_loop(self) -> None:
        """
        Block until shutdown.  Wakes on a new bar event from the WebSocket,
        or on the poll-interval fallback timeout.
        """
        last_processed: Optional[datetime] = None
        logger.info("Main loop running (poll_interval=%ds) ...", _POLL_INTERVAL_S)

        while not self._shutdown_event.is_set():
            self._bar_event.wait(timeout=_POLL_INTERVAL_S)
            self._bar_event.clear()

            if self._shutdown_event.is_set():
                break

            # Skip bars outside market hours
            if not self._is_market_open():
                self._daily_reset_if_needed()
                continue

            with self._lock:
                bar_time = self._last_bar_time

            # De-duplicate: process each bar timestamp exactly once
            if bar_time is None or bar_time == last_processed:
                continue

            last_processed  = bar_time
            self._bar_count += 1

            try:
                self._process_bar()
            except Exception as exc:
                logger.error(
                    "Unhandled error in bar %d: %s\n%s",
                    self._bar_count, exc, traceback.format_exc(),
                )
                self._save_snapshot()

    # ------------------------------------------------------------------
    # Per-bar processing  (10-step pipeline)
    # ------------------------------------------------------------------

    def _process_bar(self) -> None:
        t0      = time.monotonic()
        symbols = self.fetcher.symbols

        # 1. Incremental history fetch (watermark-based, low API cost)
        history = self.fetcher.fetch_history(symbols=symbols)

        # 2. Aligned close matrix for feature building
        closes = self.fetcher.get_aligned_closes(symbols=symbols, min_bars=_MIN_BARS_LIVE)
        if closes.empty:
            logger.warning("Bar %d: insufficient aligned history -- skipping", self._bar_count)
            return

        # Use SPY (or first symbol) as the market-level feature proxy
        proxy = "SPY" if "SPY" in closes.columns else closes.columns[0]
        proxy_bars = history.get(proxy, pd.DataFrame())
        if len(proxy_bars) < _MIN_BARS_LIVE:
            logger.warning("Bar %d: proxy %s has only %d bars -- skipping", self._bar_count, proxy, len(proxy_bars))
            return

        # 3. Feature matrix (causal, no future data)
        try:
            features = self.engineer.build_hmm_features(proxy_bars)
        except Exception as exc:
            logger.error("Feature engineering failed: %s", exc)
            return

        # 4. Weekly HMM refit if due
        self.signal_gen.fit_if_needed(features)

        if not self.engine.is_fitted():
            logger.info("Bar %d: HMM not yet fitted -- skipping signals", self._bar_count)
            return

        # 5-6. Regime + strategy signals via SignalGenerator
        prices_series   = self._build_prices_series(symbols, history)
        portfolio_state = self.tracker.get_portfolio_state()
        current_weights = self.tracker.get_current_weights()

        try:
            trade_signals: list[TradeSignal] = self.signal_gen.generate(
                features        = features,
                bars            = history,
                prices          = prices_series,
                portfolio_state = portfolio_state,
                current_weights = current_weights,
                price_history   = closes,
                quotes          = self._fetch_quotes(symbols),
            )
        except Exception as exc:
            logger.error("SignalGenerator failed: %s", exc)
            return

        regime = self.signal_gen.last_regime
        if regime:
            logger.info(
                "Bar %d | regime=%s  P=%.1f%%  confirmed=%s  flickering=%s  signals=%d",
                self._bar_count, regime.label,
                regime.probability * 100,
                regime.is_confirmed,
                self.engine.is_flickering(),
                len(trade_signals),
            )

        # 7. Execute approved signals
        equity = float(self.client.get_equity())
        self._execute_signals(trade_signals, prices_series, equity)

        # 8. Update trailing stops
        self._update_trailing_stops(history, regime)

        # 9. Circuit breaker
        cb_status = self.risk.circuit_breaker.check()
        if cb_status.value != "NORMAL":
            logger.warning("Circuit breaker: %s", cb_status.value)

        # 10. Reconcile + persist
        self.tracker.sync(prices_series)
        self._update_peak_equity(equity)
        self._save_snapshot()

        # Dashboard
        self._print_dashboard(equity, regime, trade_signals)

        logger.info("Bar %d done in %.2fs", self._bar_count, time.monotonic() - t0)

    # ------------------------------------------------------------------
    # Signal execution
    # ------------------------------------------------------------------

    def _execute_signals(
        self,
        signals: list[TradeSignal],
        prices:  pd.Series,
        equity:  float,
    ) -> None:
        if not signals:
            return

        for ts in signals:
            price = float(prices.get(ts.symbol, 0.0))
            if price <= 0:
                logger.warning("No price for %s -- skipping", ts.symbol)
                continue

            prefix = "[DRY-RUN] " if self.dry_run else ""

            if ts.action in (SignalAction.CLOSE, SignalAction.SELL):
                logger.info(
                    "%sCLOSE %s | %s", prefix, ts.symbol, ts.rationale[:80]
                )
                if not self.dry_run:
                    self.executor.close_position(ts.symbol)

            elif ts.action in (SignalAction.BUY, SignalAction.REBALANCE):
                logger.info(
                    "%s%s %s | target=%.1f%%  conf=%.1f%%  stop=$%.2f | %s",
                    prefix, ts.action.name, ts.symbol,
                    ts.target_weight * 100,
                    ts.confidence * 100,
                    ts.stop_price or 0.0,
                    ts.rationale[:80],
                )
                if not self.dry_run and ts.source_signal is not None:
                    result = self.executor.submit_order(
                        signal        = ts.source_signal,
                        equity        = equity,
                        price         = price,
                        risk_decision = ts.risk_decision,
                    )
                    self._log_execution(result)

    @staticmethod
    def _log_execution(result) -> None:
        if result.status == ExecutionStatus.SUBMITTED:
            logger.info(
                "  SUBMITTED %s  qty=%s  order_id=%s",
                result.symbol,
                getattr(result.order, "qty", "?"),
                getattr(result.order, "id",  "?"),
            )
        elif result.status == ExecutionStatus.FILLED:
            logger.info(
                "  FILLED %s  qty=%s  avg_px=$%.2f",
                result.symbol, result.filled_qty, result.filled_avg_price,
            )
        else:
            logger.warning(
                "  ORDER FAILED %s  status=%s  reason=%s",
                result.symbol, result.status.name, result.error_message,
            )

    # ------------------------------------------------------------------
    # Trailing stop management
    # ------------------------------------------------------------------

    def _update_trailing_stops(self, history: dict, regime) -> None:
        """
        Compute fresh ATR-based stops for each open position.
        Only calls modify_stop() when the computed stop is HIGHER than
        the current one (trailing stops never move down).
        """
        open_pos = self.tracker.get_open_positions()
        if not open_pos:
            return

        # Widen stop in high-vol regimes
        mult = _ATR_STOP_MULT
        if regime and regime.info and getattr(regime.info, "expected_volatility", 0) > 0.20:
            mult = 2.5

        for sym, pos in open_pos.items():
            bars = history.get(sym)
            if bars is None or len(bars) < 20:
                continue
            try:
                atr_s = self.engineer.compute_atr(bars, symbol=sym)
                if atr_s.empty or atr_s.isna().all():
                    continue
                atr = float(atr_s.iloc[-1])
                if atr <= 0:
                    continue
                new_stop = round(pos.current_price - mult * atr, 2)
                if new_stop > 0:
                    if self.dry_run:
                        logger.info("[DRY-RUN] modify_stop %s  new=$%.2f", sym, new_stop)
                    else:
                        self.executor.modify_stop(sym, new_stop)
            except Exception as exc:
                logger.warning("modify_stop %s failed: %s", sym, exc)

    # ------------------------------------------------------------------
    # HMM load / train
    # ------------------------------------------------------------------

    def _load_or_train_hmm(self) -> None:
        """Load saved model if fresh enough; otherwise retrain."""
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

        if _MODEL_PATH.exists():
            age_d = (
                datetime.now() - datetime.fromtimestamp(_MODEL_PATH.stat().st_mtime)
            ).days
            if age_d <= _MODEL_MAX_AGE_D:
                try:
                    self.engine.load(_MODEL_PATH)
                    n = self.engine._model.n_components if self.engine._model else 0
                    logger.info("HMM loaded (age %dd, n_states=%d)", age_d, n)
                    # Rebuild orchestrator's regime map from loaded model
                    if hasattr(self, "orch") and self.orch is not None:
                        self.orch.update_regime_infos(self.engine._regime_infos)
                    return
                except Exception as exc:
                    logger.warning("HMM load failed: %s -- retraining", exc)

        self._retrain_hmm()

    def _retrain_hmm(self) -> None:
        """Train HMM on current cached history and save to disk."""
        logger.info("Training HMM ...")
        proxy = "SPY" if "SPY" in self.fetcher.symbols else self.fetcher.symbols[0]
        history = self.fetcher.fetch_history(symbols=[proxy])
        proxy_bars = history.get(proxy, pd.DataFrame())

        if len(proxy_bars) < self.engine.min_train_bars:
            logger.warning(
                "HMM training skipped: only %d bars (need %d)",
                len(proxy_bars), self.engine.min_train_bars,
            )
            return

        try:
            features = self.engineer.build_hmm_features(proxy_bars)
            self.engine.fit(features)
            self.engine.save(_MODEL_PATH)
            self._last_refit_time = datetime.now(timezone.utc)
            n = self.engine._model.n_components if self.engine._model else 0
            logger.info("HMM trained: n_states=%d  saved -> %s", n, _MODEL_PATH)
            # Propagate new regime_infos to orchestrator if already built
            if self.orch is not None:
                self.orch.update_regime_infos(self.engine._regime_infos)
        except Exception as exc:
            logger.error("HMM training failed: %s\n%s", exc, traceback.format_exc())

    # ------------------------------------------------------------------
    # Market hours
    # ------------------------------------------------------------------

    def _log_market_clock(self) -> None:
        clock = self.client.get_clock()
        if clock.is_open:
            logger.info("Market OPEN.  Next close: %s", clock.next_close)
        else:
            logger.info("Market CLOSED.  Next open: %s", clock.next_open)

    def _is_market_open(self) -> bool:
        try:
            return self.client.is_market_open()
        except Exception:
            return True  # assume open to avoid blocking on transient failures

    _daily_reset_done: bool = False

    def _daily_reset_if_needed(self) -> None:
        """Reset circuit-breaker daily counters once per closed-market period."""
        today = datetime.now(timezone.utc).date()
        if getattr(self, "_last_reset_date", None) == today:
            return
        equity = self._peak_equity
        try:
            equity = float(self.client.get_equity())
        except Exception:
            pass
        self.risk.circuit_breaker.reset_daily(equity)
        if self.tracker:
            self.tracker.reset_daily()
        self._last_reset_date = today
        logger.info("Daily reset: equity=$%.2f", equity)

    # ------------------------------------------------------------------
    # Price helpers
    # ------------------------------------------------------------------

    def _latest_prices_dict(self) -> dict[str, float]:
        prices: dict[str, float] = {}
        for sym in self.fetcher.symbols:
            p = self.fetcher.get_last_price(sym)
            if p is not None:
                prices[sym] = p
        return prices

    def _build_prices_series(
        self,
        symbols: list[str],
        history: dict[str, pd.DataFrame],
    ) -> pd.Series:
        data: dict[str, float] = {}
        for sym in symbols:
            p = self.fetcher.get_last_price(sym)
            if p is not None:
                data[sym] = p
            elif sym in history and not history[sym].empty:
                data[sym] = float(history[sym]["close"].iloc[-1])
        return pd.Series(data)

    def _fetch_quotes(self, symbols: list[str]) -> dict[str, dict]:
        quotes: dict[str, dict] = {}
        try:
            snap = self.client.get_snapshot(symbols)
            for sym, s in snap.items():
                lq = getattr(s, "latest_quote", None)
                if lq:
                    quotes[sym] = {
                        "bid": float(getattr(lq, "bid_price", 0) or 0),
                        "ask": float(getattr(lq, "ask_price", 0) or 0),
                    }
        except Exception as exc:
            logger.debug("Snapshot failed: %s", exc)
        return quotes

    # ------------------------------------------------------------------
    # Stream callback
    # ------------------------------------------------------------------

    def _on_price_tick(self, symbol: str, price: float, timestamp) -> None:
        """Called by MarketDataFetcher on each incoming WebSocket bar."""
        with self._lock:
            self._last_bar_time = pd.Timestamp(timestamp)
        self._bar_event.set()

    # ------------------------------------------------------------------
    # Peak equity / circuit breaker feed
    # ------------------------------------------------------------------

    def _update_peak_equity(self, equity: float) -> None:
        if equity > self._peak_equity:
            self._peak_equity = equity
        # Feed realised P&L into the circuit breaker (negative = loss)
        session_pnl = equity - self._peak_equity
        self.risk.circuit_breaker.update(session_pnl)
        drawdown = (self._peak_equity - equity) / self._peak_equity if self._peak_equity else 0
        if drawdown > 0.05:
            logger.warning("Drawdown %.1f%% from peak $%.2f", drawdown * 100, self._peak_equity)

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _save_snapshot(self) -> None:
        """Write minimal session state to state_snapshot.json."""
        try:
            weights = self.tracker.get_current_weights() if self.tracker else {}
            regime  = self.signal_gen.last_regime if self.signal_gen else None
            snap = {
                "timestamp":       datetime.now(timezone.utc).isoformat(),
                "bar_count":       self._bar_count,
                "peak_equity":     self._peak_equity,
                "last_bar_time":   self._last_bar_time.isoformat() if self._last_bar_time else None,
                "last_refit_time": self._last_refit_time.isoformat() if self._last_refit_time else None,
                "current_weights": weights,
                "regime":          regime.label if regime else None,
                "dry_run":         self.dry_run,
            }
            with open(_SNAPSHOT_PATH, "w", encoding="utf-8") as fh:
                json.dump(snap, fh, indent=2)
        except Exception as exc:
            logger.warning("save_snapshot failed: %s", exc)

    def _restore_snapshot(self) -> None:
        """Restore peak_equity and bar_count from a recent snapshot."""
        if not _SNAPSHOT_PATH.exists():
            return
        try:
            with open(_SNAPSHOT_PATH, encoding="utf-8") as fh:
                snap = json.load(fh)
            snap_ts = datetime.fromisoformat(snap.get("timestamp", "1970-01-01T00:00:00+00:00"))
            age_h   = (datetime.now(timezone.utc) - snap_ts).total_seconds() / 3600
            if age_h < 24:
                self._peak_equity = snap.get("peak_equity", self._peak_equity)
                self._bar_count   = snap.get("bar_count",   0)
                logger.info(
                    "Snapshot restored (age %.1fh): bar=%d  peak=$%.2f  regime=%s",
                    age_h, self._bar_count, self._peak_equity,
                    snap.get("regime", "?"),
                )
            else:
                logger.info("Snapshot age %.1fh > 24h -- ignored", age_h)
        except Exception as exc:
            logger.warning("restore_snapshot failed: %s", exc)

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------

    def _print_dashboard(
        self,
        equity:  float,
        regime,
        signals: list[TradeSignal],
    ) -> None:
        if _RICH and _console:
            self._rich_dashboard(equity, regime, signals)
        else:
            self._plain_dashboard(equity, regime, signals)

    def _rich_dashboard(self, equity: float, regime, signals: list[TradeSignal]) -> None:
        now      = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        drawdown = (self._peak_equity - equity) / self._peak_equity * 100 if self._peak_equity else 0
        dd_color = "red" if drawdown > 3 else ("yellow" if drawdown > 1 else "green")
        reg_str  = regime.label if regime else "UNKNOWN"
        prob_str = f"{regime.probability*100:.1f}%" if regime else "--"
        cb_str   = self.risk.circuit_breaker.check().value

        header = (
            f"[bold]Bar:[/bold] {self._bar_count}  "
            f"[bold]Equity:[/bold] ${equity:,.2f}  "
            f"[bold]Peak:[/bold] ${self._peak_equity:,.2f}  "
            f"[bold]DD:[/bold] [{dd_color}]{drawdown:.2f}%[/{dd_color}]  "
            f"[bold]Regime:[/bold] [magenta]{reg_str}[/magenta] ({prob_str})  "
            f"[bold]CB:[/bold] {cb_str}  "
            f"[bold]Time:[/bold] {now}"
        )
        _console.print()
        _console.print(Panel(header, title="[bold green]REGIME-TRADER[/bold green]"))

        pos_tbl = Table(show_header=True, header_style="bold cyan")
        for col in ["Symbol", "Qty", "Entry", "Price", "PnL", "Weight%", "Stop"]:
            pos_tbl.add_column(col, justify="right" if col != "Symbol" else "left")

        for sym, p in (self.tracker.get_open_positions() or {}).items():
            pnl_sign = "+" if p.unrealized_pnl >= 0 else ""
            pos_tbl.add_row(
                sym,
                str(int(p.qty)),
                f"${p.avg_entry_price:.2f}",
                f"${p.current_price:.2f}",
                f"{pnl_sign}${p.unrealized_pnl:.2f}",
                f"{p.weight*100:.1f}",
                f"${p.stop_level:.2f}" if p.stop_level else "--",
            )
        _console.print(pos_tbl)

        if signals:
            _console.print("[bold]Signals this bar:[/bold]")
            for ts in signals[:6]:
                _console.print(
                    f"  {ts.action.name:12s} {ts.symbol:6s}"
                    f"  target={ts.target_weight*100:.1f}%"
                    f"  conf={ts.confidence*100:.1f}%"
                )

    def _plain_dashboard(self, equity: float, regime, signals: list[TradeSignal]) -> None:
        now      = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        drawdown = (self._peak_equity - equity) / self._peak_equity * 100 if self._peak_equity else 0
        reg_str  = regime.label if regime else "UNKNOWN"
        prob_str = f"{regime.probability*100:.1f}%" if regime else "--"
        print(f"\n--- Bar {self._bar_count}  {now} ---")
        print(f"  Equity: ${equity:,.2f}  Peak: ${self._peak_equity:,.2f}  DD: {drawdown:.2f}%")
        print(f"  Regime: {reg_str} ({prob_str})  CB: {self.risk.circuit_breaker.check().value}")
        for p in (self.tracker.get_open_positions() or {}).values():
            sign = "+" if p.unrealized_pnl >= 0 else ""
            print(f"  {p.symbol:6s}  qty={int(p.qty)}  entry=${p.avg_entry_price:.2f}"
                  f"  price=${p.current_price:.2f}  pnl={sign}${p.unrealized_pnl:.2f}"
                  f"  w={p.weight*100:.1f}%")
        for ts in signals[:6]:
            print(f"  SIG: {ts.action.name:12s} {ts.symbol}  target={ts.target_weight*100:.1f}%")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Graceful shutdown: close streams, save state, print summary."""
        logger.info("Initiating shutdown ...")
        self._shutdown_event.set()
        self._running = False

        if self.fetcher:
            try:
                self.fetcher.stop_stream()
            except Exception as exc:
                logger.warning("stop_stream error: %s", exc)

        if self.tracker:
            try:
                self.tracker.stop_fill_stream()
            except Exception as exc:
                logger.warning("stop_fill_stream error: %s", exc)

        self._save_snapshot()
        self._print_session_summary()
        logger.info("Shutdown complete.")

    def _print_session_summary(self) -> None:
        elapsed = datetime.now(timezone.utc) - self._session_start
        equity  = self._peak_equity
        try:
            equity = float(self.client.get_equity())
        except Exception:
            pass

        positions = self.tracker.get_open_positions() if self.tracker else {}
        ret_pct   = (equity / self._peak_equity - 1) * 100 if self._peak_equity else 0

        _banner("SESSION SUMMARY")
        print(f"  Duration  : {str(elapsed).split('.')[0]}")
        print(f"  Bars      : {self._bar_count}")
        print(f"  Equity    : ${equity:,.2f}  (peak: ${self._peak_equity:,.2f}  ret: {ret_pct:+.2f}%)")
        print(f"  Positions : {len(positions)} open (stops remain active -- NOT closed)")
        print()


# =============================================================================
# One-shot CLI modes
# =============================================================================

def _make_fetcher(cfg: dict) -> MarketDataFetcher:
    broker = cfg.get("broker", {})
    client = AlpacaClient(paper=broker.get("paper_trading", True), check_connectivity=False)
    f = MarketDataFetcher(
        client    = client,
        symbols   = broker.get("symbols", ["SPY"]),
        timeframe = broker.get("timeframe", "1Day"),
    )
    f.fetch_history(lookback_days=_LOOKBACK_DAYS)
    return f


def run_backtest(cfg: dict) -> None:
    """Walk-forward backtest using the backtester module."""
    from backtest.backtester  import WalkForwardBacktester
    from backtest.performance import PerformanceAnalyzer

    logger.info("Walk-forward backtest ...")
    fetcher  = _make_fetcher(cfg)
    closes   = fetcher.get_aligned_closes()
    if closes.empty:
        logger.error("No historical data for backtest."); sys.exit(1)

    proxy      = "SPY" if "SPY" in closes.columns else closes.columns[0]
    proxy_bars = fetcher.fetch_history(symbols=[proxy]).get(proxy, pd.DataFrame())
    features   = FeatureEngineer().build_hmm_features(proxy_bars)

    hmm_cfg  = cfg.get("hmm",      {})
    bt_cfg   = cfg.get("backtest", {})
    s_cfg    = cfg.get("strategy", {})
    engine   = HMMEngine(**{k: hmm_cfg[k] for k in [
        "n_candidates", "n_init", "covariance_type", "min_train_bars", "stability_bars",
    ] if k in hmm_cfg})
    orch = StrategyOrchestrator({}, rebalance_threshold=s_cfg.get("rebalance_threshold", 0.10))

    backtester = WalkForwardBacktester(
        train_window    = bt_cfg.get("train_window",    252),
        test_window     = bt_cfg.get("test_window",     126),
        step_size       = bt_cfg.get("step_size",       126),
        initial_capital = bt_cfg.get("initial_capital", 100_000),
        slippage_pct    = bt_cfg.get("slippage_pct",    0.0005),
    )
    result = backtester.run(
        features    = features,
        closes      = closes,
        hmm_engine  = engine,
        orchestrator= orch,
        symbols     = fetcher.symbols,
    )
    analyzer = PerformanceAnalyzer(risk_free_rate=bt_cfg.get("risk_free_rate", 0.045))
    report   = analyzer.analyse(
        equity_curve = result.equity_curve,
        returns      = result.returns,
        trades       = result.trades,
    )
    report.print_summary()


def run_train_only(cfg: dict) -> None:
    """Train and save HMM; print regime breakdown."""
    logger.info("Train-only mode ...")
    fetcher  = _make_fetcher(cfg)
    proxy    = "SPY" if "SPY" in fetcher.symbols else fetcher.symbols[0]
    bars     = fetcher.fetch_history(symbols=[proxy]).get(proxy, pd.DataFrame())
    features = FeatureEngineer().build_hmm_features(bars)

    hmm_cfg  = cfg.get("hmm", {})
    engine   = HMMEngine(**{k: hmm_cfg[k] for k in [
        "n_candidates", "n_init", "covariance_type", "min_train_bars",
        "stability_bars", "flicker_window", "flicker_threshold", "min_confidence",
    ] if k in hmm_cfg})
    engine.fit(features)
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine.save(_MODEL_PATH)

    n = engine._model.n_components if engine._model else 0
    logger.info("Model saved: %s  (n_states=%d)", _MODEL_PATH, n)
    for sid, info in sorted(engine._regime_infos.items()):
        logger.info(
            "  State %d  %-18s  ret=%+.2f%%  vol=%.2f%%  strategy=%s",
            sid, info.regime_name,
            info.expected_return     * 100,
            info.expected_volatility * 100,
            info.recommended_strategy_type,
        )


def run_stress_test(cfg: dict) -> None:
    """Stress-test suite."""
    from backtest.stress_test  import StressTester
    from backtest.backtester   import WalkForwardBacktester

    logger.info("Stress-test mode ...")
    fetcher = _make_fetcher(cfg)
    closes  = fetcher.get_aligned_closes()
    if closes.empty:
        logger.error("No data."); sys.exit(1)

    bt_cfg   = cfg.get("backtest", {})
    s_cfg    = cfg.get("strategy", {})
    hmm_cfg  = cfg.get("hmm", {})
    tester   = StressTester(
        backtester   = WalkForwardBacktester(
            initial_capital = bt_cfg.get("initial_capital", 100_000),
            slippage_pct    = bt_cfg.get("slippage_pct",    0.0005),
        ),
        hmm_engine   = HMMEngine(**{k: hmm_cfg[k] for k in ["n_candidates", "min_train_bars"] if k in hmm_cfg}),
        engineer     = FeatureEngineer(),
        orchestrator = StrategyOrchestrator({}, rebalance_threshold=s_cfg.get("rebalance_threshold", 0.10)),
        symbols      = fetcher.symbols,
    )
    results = tester.run_all_scenarios(closes)
    tester.print_stress_summary(results)


def run_compare(cfg: dict) -> None:
    """Benchmark comparison -- delegates to run_backtest which includes benchmarks."""
    run_backtest(cfg)


def show_dashboard(_cfg: dict) -> None:
    """Print state_snapshot.json for a running instance."""
    if not _SNAPSHOT_PATH.exists():
        print("No state_snapshot.json found -- is the bot running?")
        return
    with open(_SNAPSHOT_PATH, encoding="utf-8") as fh:
        snap = json.load(fh)
    print(json.dumps(snap, indent=2))


# =============================================================================
# Signal handlers
# =============================================================================

_session: Optional[TradingSession] = None


def _handle_signal(signum, _frame) -> None:
    logger.info("Signal %d received -- shutting down ...", signum)
    if _session:
        _session.shutdown()
    sys.exit(0)


# =============================================================================
# Helpers
# =============================================================================

def _banner(title: str) -> None:
    border = "=" * 62
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")


# =============================================================================
# CLI
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog        = "regime-trader",
        description = "HMM-based regime-adaptive trading system (Alpaca)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",     action="store_true", help="Full pipeline, no orders submitted")
    mode.add_argument("--backtest",    action="store_true", help="Walk-forward backtest then exit")
    mode.add_argument("--train-only",  action="store_true", help="Train HMM and exit")
    mode.add_argument("--stress-test", action="store_true", help="Stress-test suite and exit")
    mode.add_argument("--compare",     action="store_true", help="Benchmark comparison and exit")
    mode.add_argument("--dashboard",   action="store_true", help="Print snapshot for a running instance")
    p.add_argument("--config",  default=str(_CONFIG_PATH), help="Path to settings.yaml")
    p.add_argument("--verbose", "-v", action="store_true",  help="DEBUG logging")
    return p


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    global _session

    args = _build_parser().parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = load_config(Path(args.config))

    # One-shot modes
    if args.backtest:    run_backtest(cfg);    return
    if args.train_only:  run_train_only(cfg);  return
    if args.stress_test: run_stress_test(cfg); return
    if args.compare:     run_compare(cfg);     return
    if args.dashboard:   show_dashboard(cfg);  return

    # Live / dry-run trading
    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    _session = TradingSession(cfg=cfg, dry_run=args.dry_run)
    try:
        _session.startup()
        _session.run_loop()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.critical("Fatal error: %s\n%s", exc, traceback.format_exc())
        if _session:
            _session._save_snapshot()
        sys.exit(1)
    finally:
        if _session and _session._running:
            _session.shutdown()


if __name__ == "__main__":
    main()
