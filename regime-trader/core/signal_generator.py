"""
signal_generator.py -- Combines HMM regime detection and allocation strategy
into actionable trade signals.

The SignalGenerator is the integration layer: it receives the latest feature
data, queries the HMM engine for the current regime, calls the
StrategyOrchestrator to generate per-symbol allocation signals, filters them
through the RiskManager, and emits TradeSignal objects ready for the
OrderExecutor.

Pipeline (one bar)
------------------
1. fit_if_needed()   -- retrain HMM on full history if stale
2. HMMEngine.predict()           --> RegimeState
3. StrategyOrchestrator.generate_signals()  --> list[Signal]
4. RiskManager.validate_signal() --> RiskDecision  (per signal)
5. Convert approved Signal --> TradeSignal
6. Diff current vs target weights to classify BUY / SELL / REBALANCE / CLOSE

Periodic retraining
-------------------
If ``refit_interval`` bars have elapsed since the last fit, the engine is
retrained on the full feature history passed to fit_if_needed().  The old
regime_infos are discarded and the orchestrator's strategy map is rebuilt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import pandas as pd

from core.hmm_engine import HMMEngine, RegimeState
from core.regime_strategies import Direction, Signal, StrategyOrchestrator, TrendSignal
from core.risk_manager import PortfolioState, RiskDecision, RiskManager

logger = logging.getLogger(__name__)

# Backward-compat re-export: callers that imported AllocationResult or
# RegimeStrategy from this module get sensible aliases at runtime.
AllocationResult = Signal          # Signal IS the allocation result


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class SignalAction(Enum):
    """What the executor should do with this signal."""
    BUY       = auto()
    SELL      = auto()
    HOLD      = auto()
    CLOSE     = auto()      # Exit an existing position entirely
    REBALANCE = auto()      # Adjust an existing position toward the new target


@dataclass
class TradeSignal:
    """
    A single actionable instruction for one symbol.

    Produced by ``SignalGenerator.generate()`` and consumed by
    ``OrderExecutor.submit_order()``.
    """
    symbol:       str
    action:       SignalAction
    target_weight: float              # Desired portfolio weight after execution (0-1)
    position_size_pct: float          # Raw strategy size (pre-risk scaling)
    leverage:     float               # Leverage multiplier from strategy
    confidence:   float               # HMM filtered posterior probability
    regime_label: str                 # Human-readable regime name
    regime_id:    int                 # Raw HMM state index
    stop_price:   Optional[float]     # Initial stop-loss (None => market order without stop)
    limit_price:  Optional[float]     # Entry limit price (None => market order)
    rationale:    str                 # Explanation string for logging / audit
    risk_decision: Optional[RiskDecision] = None  # Full risk check result
    source_signal: Optional[Signal]       = None  # Underlying regime_strategies.Signal


# ---------------------------------------------------------------------------
# SignalGenerator
# ---------------------------------------------------------------------------

class SignalGenerator:
    """
    Orchestrates the full signal pipeline:
    feature ingestion -> regime detection -> allocation strategy ->
    risk filtering -> trade signals.

    Parameters
    ----------
    hmm_engine          : HMMEngine
        Fitted (or to-be-fitted) HMM regime detector.
    orchestrator        : StrategyOrchestrator
        Allocation orchestrator (already initialised with regime_infos if
        available).
    risk_manager        : RiskManager
        Pre-trade risk checker and drawdown monitor.
    symbols             : list[str]
        Universe of tradeable symbols.
    refit_interval      : int
        Number of bars between periodic HMM refits.  0 = never auto-refit.
    rebalance_threshold : float
        Minimum |target_weight - current_weight| to emit a REBALANCE signal.
        Should match StrategyOrchestrator.rebalance_threshold (default 0.10).
    """

    def __init__(
        self,
        hmm_engine:          HMMEngine,
        orchestrator:        StrategyOrchestrator,
        risk_manager:        RiskManager,
        symbols:             list[str],
        refit_interval:      int   = 0,
        rebalance_threshold: float = 0.10,
    ) -> None:
        self.hmm_engine          = hmm_engine
        self.orchestrator        = orchestrator
        self.risk_manager        = risk_manager
        self.symbols             = list(symbols)
        self.refit_interval      = refit_interval
        self.rebalance_threshold = rebalance_threshold

        self._bars_since_refit:    int                     = 0
        self._last_regime:         Optional[RegimeState]   = None
        self._last_signals:        list[Signal]            = []
        self._last_trade_signals:  list[TradeSignal]       = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        features:        pd.DataFrame,
        bars:            dict[str, pd.DataFrame],
        prices:          pd.Series,
        portfolio_state: PortfolioState,
        current_weights: Optional[dict[str, float]] = None,
        price_history:   Optional[pd.DataFrame]     = None,
        quotes:          Optional[dict[str, dict]]  = None,
    ) -> list[TradeSignal]:
        """
        Run the full pipeline and return trade signals for this bar.

        Parameters
        ----------
        features        : Latest feature DataFrame (index=timestamps, cols=features).
                          Passed directly to HMMEngine.predict().
        bars            : OHLCV history per symbol (symbol -> DataFrame).
                          Required by StrategyOrchestrator.generate_signals().
        prices          : Latest close prices indexed by symbol name.
        portfolio_state : Current portfolio snapshot for risk checks.
        current_weights : Live portfolio weights (symbol -> fraction).
                          If None, all signals skip the rebalance filter.
        price_history   : Wide close-price DataFrame (index=dates, cols=symbols)
                          used for 60-day rolling correlation.  Pass None to skip.
        quotes          : Latest bid/ask quotes per symbol for spread check.
                          Format: {sym: {"bid": float, "ask": float}}.
                          Pass None to skip spread check.

        Returns
        -------
        list[TradeSignal]
            Approved signals ordered: CLOSE / SELL first, then BUY / REBALANCE.
        """
        if not self.hmm_engine.is_fitted():
            logger.warning("SignalGenerator.generate: HMM not fitted -- returning []")
            return []

        # --- Step 1: Regime detection ---
        try:
            regime_state = self.hmm_engine.predict(features)
        except Exception as exc:
            logger.error("HMM predict failed: %s", exc)
            return []

        self._last_regime = regime_state
        is_flickering = self.hmm_engine.is_flickering()

        logger.info(
            "Regime: %s (P=%.2f%%) | confirmed=%s flickering=%s",
            regime_state.label,
            regime_state.probability * 100,
            regime_state.is_confirmed,
            is_flickering,
        )

        # --- Step 2: Generate allocation signals ---
        try:
            raw_signals: list[Signal] = self.orchestrator.generate_signals(
                symbols        = self.symbols,
                bars           = bars,
                regime_state   = regime_state,
                is_flickering  = is_flickering,
                current_weights= current_weights,
            )
        except Exception as exc:
            logger.error("StrategyOrchestrator.generate_signals failed: %s", exc)
            return []

        self._last_signals = raw_signals

        # --- Step 3: Close positions that are no longer targeted ---
        trade_signals: list[TradeSignal] = []
        targeted_symbols = {sig.symbol for sig in raw_signals if sig.is_long}

        if current_weights:
            for sym, w in current_weights.items():
                if w > 0.0 and sym not in targeted_symbols:
                    price = float(prices.get(sym, 0.0))
                    ts = _make_close_signal(sym, regime_state, price)
                    trade_signals.append(ts)
                    logger.info("CLOSE signal for %s (no longer targeted)", sym)

        # --- Step 4: Validate each allocation signal via RiskManager ---
        for sig in raw_signals:
            sym   = sig.symbol
            price = float(prices.get(sym, 0.0))

            bid = ask = None
            if quotes and sym in quotes:
                q   = quotes[sym]
                bid = q.get("bid")
                ask = q.get("ask")

            ph: Optional[pd.DataFrame] = None
            if price_history is not None and sym in price_history.columns:
                ph = price_history[[sym]]

            try:
                decision: RiskDecision = self.risk_manager.validate_signal(
                    signal          = sig,
                    portfolio_state = portfolio_state,
                    price_history   = price_history,
                    bid             = bid,
                    ask             = ask,
                )
            except Exception as exc:
                logger.warning("Risk check failed for %s: %s", sym, exc)
                continue

            if not decision.approved:
                logger.info(
                    "REJECTED %s: %s", sym, decision.rejection_reason
                )
                continue

            # Apply any risk-modified size from the decision
            eff_sig = decision.modified_signal if decision.modified_signal is not None else sig
            target_weight = _compute_target_weight(eff_sig, len(self.symbols))

            action = _classify_action(
                sym,
                target_weight,
                current_weights or {},
                sig.is_long,
                self.rebalance_threshold,
            )
            if action == SignalAction.HOLD:
                logger.debug("HOLD %s (drift below threshold)", sym)
                continue

            limit_price = _compute_limit_price(sig, price)

            ts = TradeSignal(
                symbol           = sym,
                action           = action,
                target_weight    = target_weight,
                position_size_pct= eff_sig.position_size_pct,
                leverage         = eff_sig.leverage,
                confidence       = regime_state.probability,
                regime_label     = regime_state.label,
                regime_id        = regime_state.state_id,
                stop_price       = eff_sig.stop_loss if eff_sig.stop_loss > 0 else None,
                limit_price      = limit_price,
                rationale        = eff_sig.reasoning,
                risk_decision    = decision,
                source_signal    = sig,
            )
            trade_signals.append(ts)

        # Sort: exits first, entries last
        trade_signals.sort(key=lambda s: _action_priority(s.action))

        # Auto-refit counter
        self._bars_since_refit += 1

        self._last_trade_signals = trade_signals
        logger.info(
            "SignalGenerator: %d trade signals emitted this bar", len(trade_signals)
        )
        return trade_signals

    def fit_if_needed(self, features: pd.DataFrame) -> bool:
        """
        Fit the HMM engine if it has not yet been fitted, or if
        ``refit_interval`` bars have elapsed since the last fit.

        After fitting, the orchestrator's strategy map is rebuilt from the
        new regime_infos so that vol-rank assignments reflect the updated model.

        Parameters
        ----------
        features : pd.DataFrame
            Full historical feature data available up to the current bar.

        Returns
        -------
        bool
            True if a fit was performed, False if the model was already current.
        """
        should_fit = (
            not self.hmm_engine.is_fitted()
            or (
                self.refit_interval > 0
                and self._bars_since_refit >= self.refit_interval
            )
        )

        if not should_fit:
            return False

        logger.info(
            "SignalGenerator: fitting HMM (%d bars, bars_since_refit=%d)",
            len(features),
            self._bars_since_refit,
        )
        try:
            self.hmm_engine.fit(features)
            regime_infos = self.hmm_engine._regime_infos  # populated by fit()
            self.orchestrator.update_regime_infos(regime_infos)
            self._bars_since_refit = 0
            logger.info(
                "HMM fitted: n_states=%d",
                self.hmm_engine._model.n_components
                if self.hmm_engine._model else 0,
            )
            return True
        except Exception as exc:
            logger.error("HMM fit failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def last_regime(self) -> Optional[RegimeState]:
        """Most recently detected regime state, or None before the first bar."""
        return self._last_regime

    @property
    def last_signals(self) -> list[Signal]:
        """Raw strategy signals from the most recent generate() call."""
        return list(self._last_signals)

    @property
    def last_trade_signals(self) -> list[TradeSignal]:
        """Approved TradeSignals from the most recent generate() call."""
        return list(self._last_trade_signals)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_signals_from_allocation(
        self,
        raw_signals:     list[Signal],
        current_weights: dict[str, float],
    ) -> list[TradeSignal]:
        """
        Diff target vs current weights without a full pipeline run.
        Useful for testing / offline analysis.
        """
        out: list[TradeSignal] = []
        for sig in raw_signals:
            target = _compute_target_weight(sig, len(self.symbols))
            action = _classify_action(
                sig.symbol,
                target,
                current_weights,
                sig.is_long,
                self.rebalance_threshold,
            )
            if action == SignalAction.HOLD:
                continue
            price = sig.entry_price
            ts = TradeSignal(
                symbol           = sig.symbol,
                action           = action,
                target_weight    = target,
                position_size_pct= sig.position_size_pct,
                leverage         = sig.leverage,
                confidence       = sig.confidence,
                regime_label     = sig.regime_name,
                regime_id        = sig.regime_id,
                stop_price       = sig.stop_loss if sig.stop_loss > 0 else None,
                limit_price      = _compute_limit_price(sig, price),
                rationale        = sig.reasoning,
                source_signal    = sig,
            )
            out.append(ts)
        return out

    def _compute_stop_price(
        self, symbol: str, prices: pd.Series, atr: Optional[float]
    ) -> Optional[float]:
        """
        Compute an initial stop-loss price based on a 2x ATR distance below
        the current close.  Returns None if ATR or price is unavailable.
        """
        price = prices.get(symbol)
        if price is None or atr is None or atr <= 0:
            return None
        return float(price) - 2.0 * float(atr)


# =============================================================================
# Module-level helpers
# =============================================================================


def _compute_target_weight(sig: Signal, n_symbols: int) -> float:
    """
    Translate a Signal's position_size_pct into a per-symbol target weight.

    The strategy sets position_size_pct as the TOTAL desired allocation
    (e.g. 0.95 for LowVolBull across the full universe).  Divide by n_symbols
    to get each symbol's share.
    """
    if not sig.is_long:
        return 0.0
    n = max(n_symbols, 1)
    return sig.position_size_pct / n


def _classify_action(
    symbol:          str,
    target_weight:   float,
    current_weights: dict[str, float],
    is_long:         bool,
    threshold:       float,
) -> SignalAction:
    """
    Determine whether this symbol needs a BUY, SELL, REBALANCE, CLOSE, or HOLD.

    Rules
    -----
    - target == 0 and currently held  -> CLOSE
    - target == 0 and not held        -> HOLD  (already flat)
    - currently not held and target > 0 -> BUY
    - currently held and drift > threshold -> REBALANCE
    - else                            -> HOLD
    """
    current = current_weights.get(symbol, 0.0)

    if not is_long or target_weight == 0.0:
        return SignalAction.CLOSE if current > 0.0 else SignalAction.HOLD

    if current <= 0.0:
        return SignalAction.BUY

    drift = abs(target_weight - current)
    if drift >= threshold:
        return SignalAction.REBALANCE if current > 0.0 else SignalAction.BUY

    return SignalAction.HOLD


def _compute_limit_price(sig: Signal, price: float) -> Optional[float]:
    """
    Return the entry limit price, or None for a market order.

    The strategies only supply a stop_loss; the order executor will add its
    own 0.1 % slip for buys.  We propagate None here so the executor can
    apply its own _LIMIT_SLIP_FRAC without double-counting.
    """
    return None  # OrderExecutor applies its own +0.1% slip


def _make_close_signal(
    symbol: str, regime_state: RegimeState, price: float
) -> TradeSignal:
    """Build a CLOSE TradeSignal for a symbol that dropped out of the universe."""
    return TradeSignal(
        symbol           = symbol,
        action           = SignalAction.CLOSE,
        target_weight    = 0.0,
        position_size_pct= 0.0,
        leverage         = 1.0,
        confidence       = regime_state.probability,
        regime_label     = regime_state.label,
        regime_id        = regime_state.state_id,
        stop_price       = None,
        limit_price      = None,
        rationale        = (
            f"Position closed: regime changed to {regime_state.label} "
            f"and symbol no longer in target allocation."
        ),
    )


def _action_priority(action: SignalAction) -> int:
    """Lower number = higher priority (exits before entries)."""
    order = {
        SignalAction.CLOSE:     0,
        SignalAction.SELL:      1,
        SignalAction.REBALANCE: 2,
        SignalAction.BUY:       3,
        SignalAction.HOLD:      4,
    }
    return order.get(action, 9)
