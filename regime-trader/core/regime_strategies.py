"""
regime_strategies.py — Volatility-based allocation strategies.

Design philosophy
-----------------
The HMM is a volatility classifier.  The strategy layer converts its output
into position sizes.  The core insight is asymmetric:

  Low vol  → be FULLY INVESTED  (calm markets trend up ~70 % of the time)
  Mid vol  → stay invested if trend intact, reduce if trend broken
  High vol → REDUCE, but stay 60 % long to catch V-shaped rebounds

The system is ALWAYS LONG, NEVER SHORT.  Shorting was tested extensively in
walk-forward backtesting and consistently destroyed returns because:

  1. Markets have long-term upward drift.
  2. V-shaped recoveries happen 2-3 bars before the HMM detects them.
  3. Short positions during rebounds wipe out crash gains.

The correct response to high volatility is REDUCING allocation, not reversing.

Volatility rank mapping
-----------------------
Regimes are ranked 0.0 (calmest) → 1.0 (most turbulent) by ``expected_volatility``
from ``RegimeInfo`` — independently of the label sort (which is by return).
A "BULL" label does NOT imply low vol.

  position ≤ 0.33  →  LowVolBullStrategy
  0.33 < pos < 0.67 →  MidVolCautiousStrategy
  position ≥ 0.67  →  HighVolDefensiveStrategy

Module layout
-------------
Enums/constants  : Direction, TrendSignal, LABEL_TO_STRATEGY
Signal           : per-symbol allocation dataclass
BaseStrategy     : ABC defining the generate_signal interface
LowVolBullStrategy, MidVolCautiousStrategy, HighVolDefensiveStrategy
Aliases          : CrashDefensiveStrategy, BearTrendStrategy
StrategyOrchestrator : vol-rank mapping + signal generation
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange

from core.hmm_engine import RegimeInfo, RegimeState

logger = logging.getLogger(__name__)


# =============================================================================
# Enums
# =============================================================================

class Direction(Enum):
    """Position direction.  Always LONG or flat (FLAT = 0 % allocation)."""
    LONG = "LONG"
    FLAT = "FLAT"


class TrendSignal(Enum):
    """
    Directional trend used by MidVolCautiousStrategy.
    Kept as a public enum for backward compatibility with callers that import it.
    """
    UPTREND = auto()
    DOWNTREND = auto()
    NEUTRAL = auto()


# =============================================================================
# Signal dataclass
# =============================================================================

@dataclass
class Signal:
    """
    A single per-symbol allocation instruction produced by a strategy.

    All sizes are fractions of total portfolio equity (pre-leverage).
    ``effective_exposure`` gives the true notional as a fraction of equity.
    """
    symbol: str
    direction: Direction
    confidence: float                  # HMM posterior P(state | obs)
    entry_price: float                 # Current close price at signal generation
    stop_loss: float                   # Initial stop-loss price
    position_size_pct: float           # Fraction of portfolio deployed (0.60–0.95)
    leverage: float                    # Leverage multiplier (1.0 or 1.25)
    regime_id: int                     # Raw HMM state index
    regime_name: str                   # Human-readable label (e.g. "BEAR")
    regime_probability: float          # HMM posterior for this state
    timestamp: Optional[pd.Timestamp]  # Bar timestamp
    reasoning: str                     # Human-readable explanation
    strategy_name: str                 # "LowVolBull" | "MidVolCautious" | "HighVolDefensive"
    take_profit: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def is_long(self) -> bool:
        """True when the signal is to hold a long position."""
        return self.direction == Direction.LONG

    @property
    def effective_exposure(self) -> float:
        """
        Notional exposure as a fraction of equity (position_size_pct × leverage).

        A 95 % allocation at 1.25× leverage = 1.1875 effective exposure.
        """
        return self.position_size_pct * self.leverage if self.is_long else 0.0

    @property
    def weight_per_symbol(self) -> float:
        """
        Per-symbol target weight when part of an N-symbol portfolio.

        Callers should divide ``position_size_pct`` by the number of symbols
        they hold concurrently; this property is a reminder that
        ``position_size_pct`` is the TOTAL allocation, not per-symbol.
        """
        return self.position_size_pct  # divided by n_symbols by the orchestrator


# =============================================================================
# BaseStrategy — Abstract Base Class
# =============================================================================

class BaseStrategy(ABC):
    """
    Abstract base for all volatility-regime allocation strategies.

    Each concrete subclass implements ``generate_signal`` for a single
    (symbol, bars, regime_state) tuple.  The orchestrator calls this for
    every symbol in the universe.

    Subclasses share helper methods for ATR and EMA computation.  These
    helpers use only past data (causal) — they rely on pandas rolling/ewm
    which are causal by default.
    """

    #: Minimum OHLCV bars required to compute ATR and EMA reliably.
    MIN_BARS: int = 60

    #: ATR look-back period (Wilder smoothing).
    ATR_WINDOW: int = 14

    #: EMA period used for trend detection and stops.
    EMA_WINDOW: int = 50

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier shown in logs and signal metadata."""
        ...

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        """
        Generate an allocation signal for a single symbol.

        Parameters
        ----------
        symbol : str
            Ticker being evaluated.
        bars : pd.DataFrame
            OHLCV history ending at the current bar.
            Must have columns: ``open``, ``high``, ``low``, ``close``, ``volume``.
            Must contain at least ``MIN_BARS`` rows.
        regime_state : RegimeState
            Current detected regime from the HMM engine.

        Returns
        -------
        Signal | None
            None if bar data is insufficient or columns are missing.
        """
        ...

    # ------------------------------------------------------------------
    # Shared indicator helpers (strictly causal)
    # ------------------------------------------------------------------

    def _compute_atr(self, bars: pd.DataFrame) -> float:
        """
        Latest ATR value using Wilder smoothing (ta library).

        Returns ``np.nan`` if insufficient data; callers fall back to a
        price-fraction estimate (e.g. 1 % of close).

        Parameters
        ----------
        bars : pd.DataFrame

        Returns
        -------
        float
        """
        if len(bars) < self.ATR_WINDOW + 1:
            return np.nan
        indicator = AverageTrueRange(
            high=bars["high"],
            low=bars["low"],
            close=bars["close"],
            window=self.ATR_WINDOW,
            fillna=True,
        )
        val = float(indicator.average_true_range().iloc[-1])
        return val if not np.isnan(val) else np.nan

    def _compute_ema(self, bars: pd.DataFrame) -> float:
        """
        Latest close EMA(``EMA_WINDOW``) using exponential smoothing.

        Parameters
        ----------
        bars : pd.DataFrame

        Returns
        -------
        float
        """
        return float(bars["close"].ewm(span=self.EMA_WINDOW, adjust=False).mean().iloc[-1])

    def _above_ema(self, close: float, ema: float) -> bool:
        """Return True when ``close`` is strictly above ``ema``."""
        return close > ema

    def _validate_bars(self, bars: pd.DataFrame, symbol: str) -> bool:
        """
        Return False (and log a warning) if ``bars`` lacks the required
        columns or has fewer rows than ``MIN_BARS``.

        Parameters
        ----------
        bars : pd.DataFrame
        symbol : str

        Returns
        -------
        bool
        """
        if len(bars) < self.MIN_BARS:
            logger.warning(
                "%s: only %d bars for %s (need %d) — skipping signal.",
                self.name, len(bars), symbol, self.MIN_BARS,
            )
            return False
        required = {"high", "low", "close"}
        missing = required - set(c.lower() for c in bars.columns)
        if missing:
            logger.warning(
                "%s: missing columns %s for %s — skipping signal.",
                self.name, missing, symbol,
            )
            return False
        return True


# =============================================================================
# LowVolBullStrategy
# =============================================================================

class LowVolBullStrategy(BaseStrategy):
    """
    Strategy for the lowest-volatility regimes.

    Rationale
    ---------
    Calm markets trend upward roughly 70 % of the time.  Being fully invested
    with modest leverage in these conditions is where most of the long-run
    compounding comes from.

    Parameters
    ----------
    allocation : float
        Fraction of portfolio to deploy (default 0.95).
    leverage : float
        Leverage multiplier (default 1.25).

    Stop logic
    ----------
    ``stop = max(close - 3 × ATR,  EMA50 - 0.5 × ATR)``

    Uses the *tighter* of two stops:
    - ATR-based trailing stop: wide enough to ride normal daily swings.
    - EMA-based structural stop: exits if price breaches the trend line.
    """

    ALLOCATION: float = 0.95
    LEVERAGE: float = 1.25
    ATR_STOP_MULT: float = 3.0   # Price − N×ATR as a trailing stop
    EMA_STOP_MULT: float = 0.5   # EMA50 − M×ATR as a structural stop

    @property
    def name(self) -> str:
        return "LowVolBull"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if not self._validate_bars(bars, symbol):
            return None

        close = float(bars["close"].iloc[-1])
        atr = self._compute_atr(bars)
        ema50 = self._compute_ema(bars)

        if np.isnan(atr):
            logger.debug("%s: ATR NaN for %s — using 1 %% close fallback.", self.name, symbol)
            atr = close * 0.01

        # Tighter of the two stops (max value = closer to current price)
        atr_stop = close - self.ATR_STOP_MULT * atr
        ema_stop = ema50 - self.EMA_STOP_MULT * atr
        stop_loss = max(atr_stop, ema_stop)

        reasoning = (
            f"{self.name} | {regime_state.label} (P={regime_state.probability:.2f}) | "
            f"allocation={self.ALLOCATION*100:.0f}% leverage={self.LEVERAGE}x | "
            f"stop=max(close-3ATR={atr_stop:.2f}, EMA50-0.5ATR={ema_stop:.2f})={stop_loss:.2f}"
        )

        logger.debug(reasoning)

        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=regime_state.probability,
            entry_price=close,
            stop_loss=stop_loss,
            take_profit=None,
            position_size_pct=self.ALLOCATION,
            leverage=self.LEVERAGE,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=reasoning,
            strategy_name=self.name,
            metadata={
                "atr": round(atr, 4),
                "ema50": round(ema50, 4),
                "atr_stop": round(atr_stop, 4),
                "ema_stop": round(ema_stop, 4),
                "vol_regime": "LOW",
            },
        )


# =============================================================================
# MidVolCautiousStrategy
# =============================================================================

class MidVolCautiousStrategy(BaseStrategy):
    """
    Strategy for middle-volatility regimes.

    Allocation is conditional on whether the trend is intact:

    +--------------------------+------------+----------+
    | Condition                | Allocation | Leverage |
    +--------------------------+------------+----------+
    | close > EMA50 (uptrend) |    95 %    |   1.0×   |
    | close ≤ EMA50 (broken)  |    60 %    |   1.0×   |
    +--------------------------+------------+----------+

    Stop
    ----
    ``stop = EMA50 − 0.5 × ATR``

    A single EMA-based stop regardless of trend direction — exits when price
    drops meaningfully below the medium-term trend line.
    """

    ALLOC_UPTREND: float = 0.95
    ALLOC_NO_TREND: float = 0.60
    LEVERAGE: float = 1.0
    EMA_STOP_MULT: float = 0.5

    @property
    def name(self) -> str:
        return "MidVolCautious"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if not self._validate_bars(bars, symbol):
            return None

        close = float(bars["close"].iloc[-1])
        atr = self._compute_atr(bars)
        ema50 = self._compute_ema(bars)

        if np.isnan(atr):
            logger.debug("%s: ATR NaN for %s — using 1 %% close fallback.", self.name, symbol)
            atr = close * 0.01

        trend_intact = self._above_ema(close, ema50)
        allocation = self.ALLOC_UPTREND if trend_intact else self.ALLOC_NO_TREND
        trend_str = "UPTREND (price > EMA50)" if trend_intact else "NO-TREND (price ≤ EMA50)"

        stop_loss = ema50 - self.EMA_STOP_MULT * atr

        reasoning = (
            f"{self.name} | {regime_state.label} (P={regime_state.probability:.2f}) | "
            f"{trend_str} => allocation={allocation*100:.0f}% leverage={self.LEVERAGE}x | "
            f"stop=EMA50-0.5ATR={stop_loss:.2f}"
        )

        logger.debug(reasoning)

        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=regime_state.probability,
            entry_price=close,
            stop_loss=stop_loss,
            take_profit=None,
            position_size_pct=allocation,
            leverage=self.LEVERAGE,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=reasoning,
            strategy_name=self.name,
            metadata={
                "atr": round(atr, 4),
                "ema50": round(ema50, 4),
                "trend_intact": trend_intact,
                "trend": trend_str,
                "vol_regime": "MID",
            },
        )


# =============================================================================
# HighVolDefensiveStrategy
# =============================================================================

class HighVolDefensiveStrategy(BaseStrategy):
    """
    Strategy for the highest-volatility regimes.

    Why stay 60 % long instead of shorting?
    ----------------------------------------
    V-shaped recoveries occur 2-3 bars BEFORE the HMM detects them.  A short
    position during a rebound wipes out gains from the initial crash hedge.
    Reducing from 95 % → 60 % caps drawdown while still participating in the
    recovery.

    Stop
    ----
    ``stop = EMA50 − 1.0 × ATR``

    A wider stop than MidVol (1.0× vs 0.5× ATR) to avoid being stopped out
    by the elevated daily swings typical of high-volatility regimes.
    """

    ALLOCATION: float = 0.60
    LEVERAGE: float = 1.0
    EMA_STOP_MULT: float = 1.0   # Wider stop: high vol means wider true-range bars

    @property
    def name(self) -> str:
        return "HighVolDefensive"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if not self._validate_bars(bars, symbol):
            return None

        close = float(bars["close"].iloc[-1])
        atr = self._compute_atr(bars)
        ema50 = self._compute_ema(bars)

        if np.isnan(atr):
            # Wider fallback for high-vol — 1.5 % of close
            logger.debug("%s: ATR NaN for %s — using 1.5 %% close fallback.", self.name, symbol)
            atr = close * 0.015

        stop_loss = ema50 - self.EMA_STOP_MULT * atr

        reasoning = (
            f"{self.name} | {regime_state.label} (P={regime_state.probability:.2f}) | "
            f"defensive allocation={self.ALLOCATION*100:.0f}% leverage={self.LEVERAGE}x | "
            f"stop=EMA50-1ATR={stop_loss:.2f} | "
            f"holding {self.ALLOCATION*100:.0f}% to catch V-shaped rebound"
        )

        logger.debug(reasoning)

        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=regime_state.probability,
            entry_price=close,
            stop_loss=stop_loss,
            take_profit=None,
            position_size_pct=self.ALLOCATION,
            leverage=self.LEVERAGE,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=reasoning,
            strategy_name=self.name,
            metadata={
                "atr": round(atr, 4),
                "ema50": round(ema50, 4),
                "vol_regime": "HIGH",
            },
        )


# =============================================================================
# Backward-compatible aliases
# =============================================================================

#: Alias: HighVolDefensiveStrategy (used for crash regimes in legacy code).
CrashDefensiveStrategy = HighVolDefensiveStrategy

#: Alias: HighVolDefensiveStrategy (used for bear-trend regimes in legacy code).
BearTrendStrategy = HighVolDefensiveStrategy


# =============================================================================
# Label → Strategy mapping  (fallback / backward compatibility)
# =============================================================================

#: Maps every possible HMM label to a strategy CLASS.
#: The ``StrategyOrchestrator`` uses vol-rank as the primary mapping and
#: falls back to this dict only when a label is not found in the vol-rank map.
LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = {
    "CRASH": HighVolDefensiveStrategy,
    "STRONG_BEAR": HighVolDefensiveStrategy,
    "WEAK_BEAR": MidVolCautiousStrategy,
    "BEAR": MidVolCautiousStrategy,
    "NEUTRAL": MidVolCautiousStrategy,
    "WEAK_BULL": MidVolCautiousStrategy,
    "BULL": LowVolBullStrategy,
    "STRONG_BULL": LowVolBullStrategy,
    "EUPHORIA": LowVolBullStrategy,
    "UNKNOWN": MidVolCautiousStrategy,   # safe default
}


# =============================================================================
# StrategyOrchestrator
# =============================================================================

class StrategyOrchestrator:
    """
    Maps HMM regime states to strategy instances using VOLATILITY RANK.

    The volatility rank is computed by sorting ``RegimeInfo`` objects by
    ``expected_volatility`` (ascending), then assigning a [0, 1] position:

        position = rank_index / (n_regimes − 1)

    This sort is INDEPENDENT of the label sort (which is by expected return).
    A "BULL" label does NOT imply low vol — the orchestrator ignores labels
    and works exclusively from vol rank.

    Uncertainty mode
    ----------------
    Triggered when ANY of the following is true:
    - HMM posterior < ``min_confidence``
    - ``regime_state.is_confirmed`` is False (stability filter still pending)
    - ``is_flickering`` argument is True

    In uncertainty mode: position_size_pct is halved, leverage forced to 1.0×,
    and ``[UNCERTAINTY — size halved]`` is appended to the reasoning.

    Rebalancing threshold
    ---------------------
    When ``current_weights`` is provided to ``generate_signals``, signals that
    would change a symbol's weight by less than ``rebalance_threshold`` are
    suppressed.  This prevents churn from minor probability fluctuations.

    Parameters
    ----------
    regime_infos : dict[int, RegimeInfo]
        From ``HMMEngine._regime_infos`` after fitting.
    min_confidence : float
        Posterior probability below which uncertainty mode activates (default 0.55).
    rebalance_threshold : float
        Minimum weight drift to trigger a rebalance (default 0.10 = 10 pp).
    """

    # Vol rank boundaries — determined empirically and from the spec
    LOW_VOL_CUTOFF: float = 0.33
    HIGH_VOL_CUTOFF: float = 0.67

    def __init__(
        self,
        regime_infos: dict[int, RegimeInfo],
        min_confidence: float = 0.55,
        rebalance_threshold: float = 0.10,
    ) -> None:
        self.min_confidence = min_confidence
        self.rebalance_threshold = rebalance_threshold

        # One singleton instance per strategy class — reused across all symbols
        self._strategies: dict[str, BaseStrategy] = {
            "low": LowVolBullStrategy(),
            "mid": MidVolCautiousStrategy(),
            "high": HighVolDefensiveStrategy(),
        }

        # Populated by update_regime_infos()
        self._regime_infos: dict[int, RegimeInfo] = {}
        self._vol_ranks: dict[int, float] = {}        # state_id → [0, 1]
        self._strategy_map: dict[int, BaseStrategy] = {}  # state_id → strategy

        self.update_regime_infos(regime_infos)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_signals(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool = False,
        current_weights: Optional[dict[str, float]] = None,
    ) -> list[Signal]:
        """
        Generate allocation signals for every symbol in ``symbols``.

        Steps
        -----
        1. Select strategy by vol rank of ``regime_state.state_id``.
        2. Determine whether uncertainty mode is active.
        3. For each symbol, call ``strategy.generate_signal``.
        4. Apply uncertainty scaling if active.
        5. Suppress signals below the rebalance threshold (when current_weights given).

        Parameters
        ----------
        symbols : list[str]
            Universe of tradeable symbols.
        bars : dict[str, pd.DataFrame]
            OHLCV history per symbol (symbol → DataFrame).
        regime_state : RegimeState
            Current regime from ``HMMEngine.predict``.
        is_flickering : bool
            From ``HMMEngine.is_flickering()``.  Forces uncertainty mode.
        current_weights : dict[str, float] | None
            Live portfolio weights (symbol → fraction of equity).
            If None, all signals are returned without the rebalance filter.

        Returns
        -------
        list[Signal]
            One entry per symbol that passes the rebalance threshold.
        """
        strategy = self._get_strategy_for_regime(regime_state.state_id)
        uncertain = self._is_uncertain(regime_state, is_flickering)
        n_symbols = max(len(symbols), 1)

        signals: list[Signal] = []
        for sym in symbols:
            sym_bars = bars.get(sym)
            if sym_bars is None or sym_bars.empty:
                logger.warning("generate_signals: no bar data for %s — skipping.", sym)
                continue

            sig = strategy.generate_signal(sym, sym_bars, regime_state)
            if sig is None:
                continue

            if uncertain:
                sig = self._apply_uncertainty_scaling(sig)

            if current_weights is not None:
                if not self._needs_rebalance(sym, sig, current_weights, n_symbols):
                    logger.debug(
                        "Skipping %s rebalance: drift < %.0f %%.",
                        sym, self.rebalance_threshold * 100,
                    )
                    continue

            signals.append(sig)

        logger.info(
            "Signals: %d/%d symbols | strategy=%s regime=%s uncertain=%s",
            len(signals), len(symbols), strategy.name, regime_state.label, uncertain,
        )
        return signals

    def update_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """
        Rebuild the vol-rank → strategy mapping after HMM retraining.

        Must be called whenever ``HMMEngine.fit`` is called, since a new fit
        may change state counts, volatility orderings, or both.

        Parameters
        ----------
        regime_infos : dict[int, RegimeInfo]
        """
        self._regime_infos = regime_infos
        self._vol_ranks = self._compute_vol_ranks(regime_infos)
        self._strategy_map = self._build_strategy_map()

        summary = {
            info.regime_name: (
                f"vol_rank={self._vol_ranks.get(sid, float('nan')):.2f} "
                f"-> {self._strategy_map.get(sid, self._strategies['mid']).name}"
            )
            for sid, info in regime_infos.items()
        }
        logger.info("StrategyOrchestrator mapping updated: %s", summary)

    def get_strategy_for_label(self, label: str) -> BaseStrategy:
        """
        Return the strategy for a regime label.

        Uses the vol-rank map when the label matches a known regime; falls
        back to ``LABEL_TO_STRATEGY`` for labels not in the current HMM.

        Parameters
        ----------
        label : str

        Returns
        -------
        BaseStrategy
        """
        for sid, info in self._regime_infos.items():
            if info.regime_name == label:
                return self._strategy_map.get(sid, self._strategies["mid"])
        # Fallback
        cls = LABEL_TO_STRATEGY.get(label, MidVolCautiousStrategy)
        return cls()

    def get_vol_rank(self, state_id: int) -> Optional[float]:
        """
        Return the volatility rank position [0, 1] for a given state ID.

        0.0 = calmest regime, 1.0 = most turbulent.

        Parameters
        ----------
        state_id : int

        Returns
        -------
        float | None
        """
        return self._vol_ranks.get(state_id)

    def get_regime_strategy_summary(self) -> pd.DataFrame:
        """
        Return a DataFrame summarising regime → vol rank → strategy assignments.

        Useful for audit logging and dashboard display.

        Returns
        -------
        pd.DataFrame
            Columns: regime_id, label, expected_vol, vol_rank, strategy,
            max_leverage, recommended_strategy.
        """
        rows = []
        for sid, info in self._regime_infos.items():
            rows.append({
                "regime_id": sid,
                "label": info.regime_name,
                "expected_vol": round(info.expected_volatility, 4),
                "vol_rank": round(self._vol_ranks.get(sid, np.nan), 3),
                "strategy": self._strategy_map.get(sid, self._strategies["mid"]).name,
                "max_leverage": info.max_leverage_allowed,
                "recommended_strategy": info.recommended_strategy_type,
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("vol_rank").reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Private — vol rank & strategy mapping
    # ------------------------------------------------------------------

    def _compute_vol_ranks(self, regime_infos: dict[int, RegimeInfo]) -> dict[int, float]:
        """
        Assign a [0, 1] rank position to each regime sorted by expected_volatility.

        Parameters
        ----------
        regime_infos : dict[int, RegimeInfo]

        Returns
        -------
        dict[int, float]
            state_id → position (0.0 = lowest vol, 1.0 = highest vol).
        """
        n = len(regime_infos)
        if n == 0:
            return {}

        sorted_items = sorted(
            regime_infos.items(),
            key=lambda kv: kv[1].expected_volatility,
        )

        ranks: dict[int, float] = {}
        for idx, (sid, _) in enumerate(sorted_items):
            ranks[sid] = 0.0 if n == 1 else idx / (n - 1)

        return ranks

    def _build_strategy_map(self) -> dict[int, BaseStrategy]:
        """
        Assign a strategy singleton to each regime based on its vol rank position.

        Returns
        -------
        dict[int, BaseStrategy]
            state_id → strategy instance.
        """
        return {
            sid: self._strategy_for_position(pos)
            for sid, pos in self._vol_ranks.items()
        }

    def _strategy_for_position(self, position: float) -> BaseStrategy:
        """
        Map a [0, 1] vol rank position to the appropriate strategy singleton.

        Parameters
        ----------
        position : float

        Returns
        -------
        BaseStrategy
        """
        if position <= self.LOW_VOL_CUTOFF:
            return self._strategies["low"]
        elif position >= self.HIGH_VOL_CUTOFF:
            return self._strategies["high"]
        else:
            return self._strategies["mid"]

    def _get_strategy_for_regime(self, state_id: int) -> BaseStrategy:
        """
        Look up the assigned strategy for a state_id, with a safe fallback.

        Parameters
        ----------
        state_id : int

        Returns
        -------
        BaseStrategy
        """
        strategy = self._strategy_map.get(state_id)
        if strategy is None:
            logger.warning(
                "state_id=%d not in strategy map; defaulting to MidVolCautious.",
                state_id,
            )
            return self._strategies["mid"]
        return strategy

    # ------------------------------------------------------------------
    # Private — uncertainty mode
    # ------------------------------------------------------------------

    def _is_uncertain(self, regime_state: RegimeState, is_flickering: bool) -> bool:
        """
        Return True if uncertainty mode should be activated.

        Triggers when any of:
        - Posterior probability < min_confidence
        - Regime not yet confirmed by stability filter
        - Flicker rate exceeds threshold

        Parameters
        ----------
        regime_state : RegimeState
        is_flickering : bool

        Returns
        -------
        bool
        """
        return (
            regime_state.probability < self.min_confidence
            or not regime_state.is_confirmed
            or is_flickering
        )

    def _apply_uncertainty_scaling(self, signal: Signal) -> Signal:
        """
        Halve position_size_pct and force leverage to 1.0× in uncertainty mode.

        Appends ``[UNCERTAINTY — size halved]`` to ``signal.reasoning`` so the
        condition is visible in logs and dashboard.

        Parameters
        ----------
        signal : Signal

        Returns
        -------
        Signal
            A new Signal instance with scaled-down sizing.
        """
        return Signal(
            symbol=signal.symbol,
            direction=signal.direction,
            confidence=signal.confidence,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            position_size_pct=signal.position_size_pct * 0.5,
            leverage=1.0,
            regime_id=signal.regime_id,
            regime_name=signal.regime_name,
            regime_probability=signal.regime_probability,
            timestamp=signal.timestamp,
            reasoning=signal.reasoning + " [UNCERTAINTY — size halved]",
            strategy_name=signal.strategy_name,
            metadata={**signal.metadata, "uncertainty_mode": True},
        )

    # ------------------------------------------------------------------
    # Private — rebalancing
    # ------------------------------------------------------------------

    def _needs_rebalance(
        self,
        symbol: str,
        signal: Signal,
        current_weights: dict[str, float],
        n_symbols: int,
    ) -> bool:
        """
        Return True if the proposed signal changes the symbol's weight by at
        least ``rebalance_threshold``.

        Target weight per symbol = ``signal.position_size_pct / n_symbols``
        (pre-leverage, as a fraction of total equity).

        Parameters
        ----------
        symbol : str
        signal : Signal
        current_weights : dict[str, float]
        n_symbols : int
            Number of symbols in the universe (used to distribute allocation).

        Returns
        -------
        bool
        """
        target_weight = (
            signal.position_size_pct / n_symbols if signal.is_long else 0.0
        )
        current_weight = current_weights.get(symbol, 0.0)
        drift = abs(target_weight - current_weight)
        return drift >= self.rebalance_threshold
