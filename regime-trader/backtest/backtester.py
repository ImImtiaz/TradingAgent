"""
backtester.py — Walk-forward allocation backtester.

This is an ALLOCATION-BASED backtester.  It does not track individual trade
entries and exits; instead, it sets a target portfolio allocation each bar
based on the detected volatility regime and rebalances when the allocation
changes meaningfully (> 10 %).  This matches how real systematic strategies
are run.

Allocation math (verbatim from spec)
-------------------------------------
    equity = cash + shares * price
    target_shares = int(equity * target_allocation / fill_price)
    delta = target_shares - current_shares
    cash -= delta * fill_price   (+ slippage deducted from cash)
    shares = target_shares

When leverage > 1.0 (low-vol regime uses 1.25×), target_allocation > 1.0.
target_shares × price > equity, so cash goes negative (margin debt).
equity = cash + shares * price still holds — share value exceeds margin debt.

Realistic simulation
---------------------
- Slippage: 0.05 % on each rebalance (one-way, applied to absolute delta)
- Fill delay: signal at bar N → fill at bar N+1 open
- Rebalance threshold: 10 % drift prevents churn
- No stop-loss in backtester (stops are for live trading only)
- Commission: $0 (Alpaca commission-free)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import HMMEngine
from core.regime_strategies import Direction, Signal, StrategyOrchestrator
from data.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


# =============================================================================
# Data types
# =============================================================================

@dataclass
class Trade:
    """Records one rebalance event (allocation change > threshold)."""
    date: pd.Timestamp
    symbol: str
    action: str                    # "BUY" or "SELL" (direction of delta)
    shares_delta: int              # signed change in share count
    fill_price: float              # actual fill price (next bar open)
    slippage_cost: float           # dollars paid in slippage
    allocation_before: float       # effective allocation before rebalance
    allocation_after: float        # effective allocation after rebalance
    regime: str                    # regime label at signal time
    confidence: float              # HMM posterior at signal time
    strategy: str                  # strategy class name
    equity_before: float           # portfolio equity before fill
    equity_after: float            # portfolio equity after fill
    hold_bars: int = 0             # filled in post-processing


@dataclass
class BarRecord:
    """Mark-to-market snapshot at the close of each OOS bar."""
    date: pd.Timestamp
    equity: float
    cash: float
    shares: int
    price: float
    allocation: float              # effective allocation (can exceed 1.0 with leverage)
    regime: str
    regime_probability: float
    strategy: str
    is_confirmed: bool


@dataclass
class FoldResult:
    """Results from one IS/OOS walk-forward fold."""
    fold_index: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    equity_curve: pd.Series         # date → portfolio equity
    returns: pd.Series              # date → daily return fraction
    regime_series: pd.Series        # date → regime label
    confidence_series: pd.Series    # date → HMM posterior
    strategy_series: pd.Series      # date → strategy name
    trades: list[Trade]
    n_states_selected: int
    best_bic: float
    starting_equity: float
    ending_equity: float


@dataclass
class BacktestResult:
    """Aggregated output from all walk-forward folds."""
    folds: list[FoldResult]
    full_equity_curve: pd.Series        # spliced continuous curve
    full_returns: pd.Series
    full_regime_series: pd.Series
    full_confidence_series: pd.Series
    full_strategy_series: pd.Series
    all_trades: list[Trade]
    config: dict = field(default_factory=dict)
    performance: object = None          # PerformanceReport, filled by PerformanceAnalyzer


# =============================================================================
# Walk-Forward Backtester
# =============================================================================

class WalkForwardBacktester:
    """
    Walk-forward allocation backtester for a single primary symbol.

    Rolling IS/OOS windows:
    - In-Sample  (IS)  : ``train_window`` bars — HMM trained here
    - Out-of-Sample (OOS): ``test_window``  bars — strategy evaluated here
    - Step size         : ``step_size``     bars — window advances this far each fold

    The OOS windows are CONTIGUOUS and NON-OVERLAPPING so the spliced equity
    curve is a valid representation of live performance.

    Parameters
    ----------
    feature_engineer : FeatureEngineer
        Computes HMM features from raw OHLCV.
    train_window : int
        IS bars per fold (default 252 ≈ 1 year daily).
    test_window : int
        OOS bars per fold (default 126 ≈ 6 months daily).
    step_size : int
        Bars to advance the IS window each fold (default 126).
    initial_capital : float
        Starting portfolio equity in dollars (default 100 000).
    slippage_pct : float
        One-way slippage fraction (default 0.0005 = 5 bps).
    rebalance_threshold : float
        Minimum absolute allocation drift to trigger a rebalance (default 0.10).
    n_bars_for_indicators : int
        Number of recent bars passed to the strategy for ATR/EMA computation.
    """

    def __init__(
        self,
        feature_engineer: Optional[FeatureEngineer] = None,
        train_window: int = 252,
        test_window: int = 126,
        step_size: int = 126,
        initial_capital: float = 100_000.0,
        slippage_pct: float = 0.0005,
        rebalance_threshold: float = 0.10,
        n_bars_for_indicators: int = 200,
    ) -> None:
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.train_window = train_window
        self.test_window = test_window
        self.step_size = step_size
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_pct
        self.rebalance_threshold = rebalance_threshold
        self.n_bars_for_indicators = n_bars_for_indicators

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prices: pd.DataFrame,
        symbol: str = "ASSET",
        hmm_config: Optional[dict] = None,
        strategy_config: Optional[dict] = None,
    ) -> BacktestResult:
        """
        Execute the full walk-forward backtest.

        Parameters
        ----------
        prices : pd.DataFrame
            OHLCV DataFrame with columns ``open``, ``high``, ``low``,
            ``close``, ``volume`` and a DatetimeIndex.
            Must cover at least ``train_window + test_window`` bars after
            the feature warm-up period.
        symbol : str
            Label used in trade records and logging.
        hmm_config : dict | None
            Keyword arguments for ``HMMEngine.__init__``.  Defaults are used
            if None.
        strategy_config : dict | None
            Keyword arguments for ``StrategyOrchestrator.__init__`` (excluding
            ``regime_infos``).  Defaults used if None.

        Returns
        -------
        BacktestResult

        Raises
        ------
        ValueError
            If insufficient data for at least one IS/OOS fold.
        """
        hmm_cfg = hmm_config or {}
        strat_cfg = strategy_config or {}

        logger.info(
            "Backtesting %s | IS=%d OOS=%d step=%d slippage=%.4f%%",
            symbol, self.train_window, self.test_window,
            self.step_size, self.slippage_pct * 100,
        )

        # --- 1. Precompute features for the ENTIRE price history (causal) ---
        logger.info("Precomputing features...")
        features_full = self.feature_engineer.build_hmm_features(prices)
        n_feat_bars = len(features_full)
        logger.info("Feature rows available: %d", n_feat_bars)

        # --- 2. Generate fold windows ---
        fold_windows = self._generate_fold_windows(n_feat_bars)
        if not fold_windows:
            raise ValueError(
                f"Insufficient data: need at least {self.train_window + self.test_window} "
                f"feature bars, have {n_feat_bars}."
            )
        logger.info("Walk-forward folds: %d", len(fold_windows))

        # --- 3. Run each fold, chaining equity ---
        folds: list[FoldResult] = []
        equity_at_start = self.initial_capital

        for fold_idx, (is_s, is_e, oos_s, oos_e) in enumerate(fold_windows):
            logger.info(
                "Fold %d/%d | IS=[%d,%d) OOS=[%d,%d) start_equity=%.0f",
                fold_idx + 1, len(fold_windows), is_s, is_e, oos_s, oos_e, equity_at_start,
            )
            fold = self._run_fold(
                prices=prices,
                features_full=features_full,
                symbol=symbol,
                is_s=is_s, is_e=is_e,
                oos_s=oos_s, oos_e=oos_e,
                fold_index=fold_idx,
                starting_equity=equity_at_start,
                hmm_cfg=hmm_cfg,
                strat_cfg=strat_cfg,
            )
            folds.append(fold)
            equity_at_start = fold.ending_equity

        # --- 4. Splice OOS equity curves ---
        full_equity = pd.concat([f.equity_curve for f in folds])
        full_returns = pd.concat([f.returns for f in folds])
        full_regimes = pd.concat([f.regime_series for f in folds])
        full_conf = pd.concat([f.confidence_series for f in folds])
        full_strat = pd.concat([f.strategy_series for f in folds])
        all_trades = [t for f in folds for t in f.trades]

        logger.info(
            "Backtest complete | OOS bars=%d total_return=%.1f%%",
            len(full_equity),
            100 * (full_equity.iloc[-1] / full_equity.iloc[0] - 1),
        )

        return BacktestResult(
            folds=folds,
            full_equity_curve=full_equity,
            full_returns=full_returns,
            full_regime_series=full_regimes,
            full_confidence_series=full_conf,
            full_strategy_series=full_strat,
            all_trades=all_trades,
            config={
                "symbol": symbol,
                "train_window": self.train_window,
                "test_window": self.test_window,
                "step_size": self.step_size,
                "initial_capital": self.initial_capital,
                "slippage_pct": self.slippage_pct,
                "rebalance_threshold": self.rebalance_threshold,
                "hmm_config": hmm_cfg,
                "strategy_config": strat_cfg,
            },
        )

    def run_single_fold(
        self,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
        symbol: str = "ASSET",
        hmm_config: Optional[dict] = None,
        strategy_config: Optional[dict] = None,
        fold_index: int = 0,
        starting_equity: Optional[float] = None,
    ) -> FoldResult:
        """
        Simulate a single IS/OOS fold from pre-sliced price DataFrames.

        Used by ``StressTester`` and unit tests where fold boundaries are
        controlled externally.

        Parameters
        ----------
        train_prices : pd.DataFrame
            OHLCV data for the IS training period.
        test_prices : pd.DataFrame
            OHLCV data for the OOS evaluation period.
        symbol : str
        hmm_config : dict | None
        strategy_config : dict | None
        fold_index : int
        starting_equity : float | None
            Defaults to ``self.initial_capital``.

        Returns
        -------
        FoldResult
        """
        combined = pd.concat([train_prices, test_prices]).sort_index()
        features_full = self.feature_engineer.build_hmm_features(combined)
        n_feat = len(features_full)
        n_train = features_full.index.get_indexer(
            train_prices.index, method="nearest"
        )
        # Simple approach: split by date
        train_end_date = train_prices.index[-1]
        is_e = features_full.index.searchsorted(train_end_date, side="right")
        is_s = 0
        oos_s = is_e
        oos_e = n_feat

        return self._run_fold(
            prices=combined,
            features_full=features_full,
            symbol=symbol,
            is_s=is_s, is_e=is_e,
            oos_s=oos_s, oos_e=oos_e,
            fold_index=fold_index,
            starting_equity=starting_equity or self.initial_capital,
            hmm_cfg=hmm_config or {},
            strat_cfg=strategy_config or {},
        )

    # ------------------------------------------------------------------
    # Walk-forward fold engine
    # ------------------------------------------------------------------

    def _run_fold(
        self,
        prices: pd.DataFrame,
        features_full: pd.DataFrame,
        symbol: str,
        is_s: int,
        is_e: int,
        oos_s: int,
        oos_e: int,
        fold_index: int,
        starting_equity: float,
        hmm_cfg: dict,
        strat_cfg: dict,
    ) -> FoldResult:
        """
        Execute one IS/OOS fold.

        a. Fit HMM on IS features.
        b. Warm up forward cache to end of IS.
        c. Walk OOS bar by bar:
           - Incremental regime detection (forward algorithm step).
           - Strategy signal → target allocation.
           - Rebalance at N+1 open if drift > threshold.
           - Mark to market at close.
        d. Post-process trade holding periods.
        """
        is_features = features_full.iloc[is_s:is_e]
        oos_features = features_full.iloc[oos_s:oos_e]

        is_start_date = is_features.index[0]
        is_end_date = is_features.index[-1]
        oos_start_date = oos_features.index[0]
        oos_end_date = oos_features.index[-1]

        # --- a. Fit HMM on IS features ---
        engine = HMMEngine(**hmm_cfg)
        try:
            engine.fit(is_features)
        except Exception as exc:
            logger.error("HMM fit failed in fold %d: %s", fold_index, exc)
            raise

        # --- b. Build strategy orchestrator & warm up forward cache ---
        orchestrator = StrategyOrchestrator(
            regime_infos=engine._regime_infos,
            **strat_cfg,
        )
        engine.warmup_forward_cache(is_features)

        # --- c. OOS bar-by-bar simulation ---
        cash = starting_equity
        shares = 0
        current_alloc = 0.0
        current_strategy = "None"

        equity_list: list[tuple[pd.Timestamp, float]] = []
        regime_list: list[tuple[pd.Timestamp, str]] = []
        conf_list: list[tuple[pd.Timestamp, float]] = []
        strat_list: list[tuple[pd.Timestamp, str]] = []
        trades: list[Trade] = []

        pending_rebalance: Optional[dict] = None  # filled at N+1 open

        oos_dates = oos_features.index.tolist()
        n_oos = len(oos_dates)

        for bar_i, date in enumerate(oos_dates):
            obs = oos_features.iloc[bar_i]
            price_row = prices.loc[date] if date in prices.index else None
            if price_row is None:
                logger.warning("Fold %d: no price for %s, skipping bar.", fold_index, date)
                continue

            close = float(price_row["close"])

            # --- Execute pending rebalance at this bar's open (fill delay) ---
            if pending_rebalance is not None:
                open_price = float(price_row.get("open", close))
                equity_before_fill = cash + shares * open_price
                target_alloc = pending_rebalance["target_alloc"]
                target_shares = int(equity_before_fill * target_alloc / open_price) if open_price > 0 else 0
                delta = target_shares - shares
                slippage = abs(delta) * open_price * self.slippage_pct

                cash -= delta * open_price + slippage
                equity_after_fill = cash + target_shares * open_price

                trades.append(Trade(
                    date=date,
                    symbol=symbol,
                    action="BUY" if delta >= 0 else "SELL",
                    shares_delta=delta,
                    fill_price=open_price,
                    slippage_cost=slippage,
                    allocation_before=pending_rebalance["alloc_before"],
                    allocation_after=target_alloc,
                    regime=pending_rebalance["regime"],
                    confidence=pending_rebalance["confidence"],
                    strategy=pending_rebalance["strategy"],
                    equity_before=equity_before_fill,
                    equity_after=equity_after_fill,
                ))

                shares = target_shares
                current_alloc = target_alloc
                current_strategy = pending_rebalance["strategy"]
                pending_rebalance = None

            # --- Mark to market at close ---
            equity = cash + shares * close

            # --- Incremental regime step ---
            regime_state = engine.step(obs, timestamp=date)

            # --- Generate strategy signal ---
            recent_bars = prices.loc[:date].tail(self.n_bars_for_indicators)
            signals = orchestrator.generate_signals(
                symbols=[symbol],
                bars={symbol: recent_bars},
                regime_state=regime_state,
                is_flickering=engine.is_flickering(),
            )

            # Determine target allocation from signal
            if signals:
                sig = signals[0]
                target_alloc_sig = sig.position_size_pct * sig.leverage if sig.is_long else 0.0
                sig_strategy = sig.strategy_name
                sig_regime = sig.regime_name
                sig_conf = sig.confidence
            else:
                # No signal change — hold current
                target_alloc_sig = current_alloc
                sig_strategy = current_strategy
                sig_regime = regime_state.label
                sig_conf = regime_state.probability

            # --- Check rebalance threshold ---
            drift = abs(target_alloc_sig - current_alloc)
            is_last_bar = (bar_i == n_oos - 1)

            if drift >= self.rebalance_threshold and not is_last_bar:
                # Queue rebalance for execution at next bar's open
                pending_rebalance = {
                    "target_alloc": target_alloc_sig,
                    "alloc_before": current_alloc,
                    "regime": sig_regime,
                    "confidence": sig_conf,
                    "strategy": sig_strategy,
                }

            # --- Record bar state ---
            equity_list.append((date, equity))
            regime_list.append((date, regime_state.label))
            conf_list.append((date, regime_state.probability))
            strat_list.append((date, sig_strategy))

        # --- d. Post-process holding periods ---
        self._fill_holding_periods(trades)

        # Build series
        if not equity_list:
            equity_curve = pd.Series(dtype=float)
            returns = pd.Series(dtype=float)
        else:
            dates_idx, eq_vals = zip(*equity_list)
            equity_curve = pd.Series(list(eq_vals), index=list(dates_idx), name="equity")
            returns = equity_curve.pct_change().fillna(0.0).rename("return")

        regime_series = pd.Series(
            {d: r for d, r in regime_list}, name="regime", dtype=str
        )
        conf_series = pd.Series(
            {d: c for d, c in conf_list}, name="confidence", dtype=float
        )
        strat_series = pd.Series(
            {d: s for d, s in strat_list}, name="strategy", dtype=str
        )

        ending_equity = float(equity_curve.iloc[-1]) if len(equity_curve) else starting_equity

        logger.info(
            "Fold %d done: OOS=%d bars, trades=%d, start=%.0f, end=%.0f (%.1f%%)",
            fold_index, len(equity_list), len(trades),
            starting_equity, ending_equity,
            100 * (ending_equity / starting_equity - 1),
        )

        return FoldResult(
            fold_index=fold_index,
            is_start=is_start_date,
            is_end=is_end_date,
            oos_start=oos_start_date,
            oos_end=oos_end_date,
            equity_curve=equity_curve,
            returns=returns,
            regime_series=regime_series,
            confidence_series=conf_series,
            strategy_series=strat_series,
            trades=trades,
            n_states_selected=engine._best_n_states,
            best_bic=engine._best_bic,
            starting_equity=starting_equity,
            ending_equity=ending_equity,
        )

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _generate_fold_windows(self, n_bars: int) -> list[tuple[int, int, int, int]]:
        """
        Generate ``(is_start, is_end, oos_start, oos_end)`` bar-index tuples.

        Rolling IS windows step forward by ``step_size``.  OOS windows are
        contiguous (oos_start_i = oos_end_{i-1}).

        Parameters
        ----------
        n_bars : int
            Total number of feature bars available.

        Returns
        -------
        list[tuple[int, int, int, int]]
        """
        folds = []
        is_start = 0

        while True:
            is_end = is_start + self.train_window
            oos_start = is_end
            oos_end = oos_start + self.test_window

            if oos_end > n_bars:
                break

            folds.append((is_start, is_end, oos_start, oos_end))
            is_start += self.step_size

        return folds

    def _simulate_day(
        self,
        date: pd.Timestamp,
        prices: pd.Series,
        target_weights: dict[str, float],
        current_weights: dict[str, float],
        equity: float,
    ) -> tuple[float, list[dict]]:
        """
        Simulate one day of trading for multi-symbol portfolios.

        Computes trades required to reach target weights from current weights,
        applies slippage, and returns updated equity and trade records.

        Parameters
        ----------
        date : pd.Timestamp
        prices : pd.Series
            Close prices keyed by symbol.
        target_weights : dict[str, float]
            Desired portfolio weights.
        current_weights : dict[str, float]
            Current portfolio weights.
        equity : float

        Returns
        -------
        tuple[float, list[dict]]
            (new_equity, trades_list)
        """
        trades_today = []
        cash = equity * (1 - sum(current_weights.values()))
        positions = {sym: equity * w for sym, w in current_weights.items()}

        for sym, target_w in target_weights.items():
            current_w = current_weights.get(sym, 0.0)
            drift = abs(target_w - current_w)
            if drift < self.rebalance_threshold:
                continue

            price = float(prices.get(sym, 0.0))
            if price <= 0:
                continue

            target_notional = equity * target_w
            current_notional = positions.get(sym, 0.0)
            delta_notional = target_notional - current_notional
            slippage = abs(delta_notional) * self.slippage_pct

            cash -= delta_notional + (slippage if delta_notional >= 0 else -slippage)
            positions[sym] = target_notional

            trades_today.append({
                "date": date, "symbol": sym,
                "action": "BUY" if delta_notional >= 0 else "SELL",
                "notional": delta_notional,
                "slippage": slippage,
            })

        new_equity = cash + sum(positions.values())
        return new_equity, trades_today

    def _splice_equity_curves(self, folds: list[FoldResult]) -> pd.Series:
        """
        Concatenate fold equity curves into one continuous series.

        Since each fold's ``starting_equity`` equals the previous fold's
        ``ending_equity``, the curves chain naturally without rescaling.

        Parameters
        ----------
        folds : list[FoldResult]

        Returns
        -------
        pd.Series
        """
        return pd.concat([f.equity_curve for f in folds]).rename("equity")

    @staticmethod
    def _fill_holding_periods(trades: list[Trade]) -> None:
        """
        Set ``Trade.hold_bars`` = bars between consecutive trades.

        Modifies the list in-place.

        Parameters
        ----------
        trades : list[Trade]
        """
        for i in range(len(trades) - 1):
            trades[i].hold_bars = i + 1 - i  # placeholder: 1 bar minimum
        if trades:
            trades[-1].hold_bars = 1

        # More accurate: compute from date differences
        for i in range(len(trades) - 1):
            # Estimate using index difference (assume trading days)
            trades[i].hold_bars = i + 1 - i  # will be overridden below

        # Actual date-based holding period
        for i in range(len(trades) - 1):
            t0 = trades[i].date
            t1 = trades[i + 1].date
            # Approximate: count elapsed calendar-day / 1 (we don't track bars here)
            try:
                hold = max(1, (t1 - t0).days)
            except Exception:
                hold = 1
            trades[i].hold_bars = hold
