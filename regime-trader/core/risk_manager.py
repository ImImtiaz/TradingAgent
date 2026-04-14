"""
risk_manager.py -- Position sizing, leverage enforcement, and drawdown controls.

Architecture
------------
The RiskManager operates INDEPENDENTLY of the HMM.  Even if the HMM fails
completely, circuit breakers fire on actual P&L.  Defense in depth.

The RiskManager has ABSOLUTE VETO POWER over any signal.  validate_signal()
is the single entry point; it modifies or rejects signals before they reach
the broker.

Check order (validate_signal)
------------------------------
1.  Lock-file / circuit-breaker halt
2.  Stop-loss present (required -- no stop = instant rejection)
3.  Daily trade-count limit
4.  Duplicate-order guard (60-second window)
5.  Max concurrent positions
6.  Bid-ask spread check (< 0.5 %)
7.  Stop-loss-distance sizing  →  weight_from_risk
8.  Overnight gap risk          →  weight_from_gap
9.  Max single-position cap (15 %)
10. Total exposure cap (80 %)
11. Minimum position ($100)
12. Leverage rules
13. Sector exposure cap (30 %)
14. Rolling 60-day correlation check (reduce at 0.70, reject at 0.85)
15. REDUCED-mode 50 % haircut
16. Final minimum ($100) after all scaling
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOCK_FILE_DEFAULT = "trading_halted.lock"

_BREAKER_DESCRIPTIONS: dict[str, str] = {
    "DAILY_REDUCE":  "Daily DD={dd:.2f}% -- sizes halved for rest of day",
    "DAILY_HALT":    "Daily DD={dd:.2f}% -- positions closed, halted for rest of day",
    "WEEKLY_REDUCE": "Weekly DD={dd:.2f}% -- sizes halved for rest of week",
    "WEEKLY_HALT":   "Weekly DD={dd:.2f}% -- positions closed, halted for rest of week",
    "PEAK_HALT":     "Peak DD={dd:.2f}% -- trading HALTED (lock file written)",
}


# =============================================================================
# Enumerations
# =============================================================================


class CircuitBreakerStatus(Enum):
    NORMAL  = "NORMAL"    # All limits within bounds, full trading allowed
    REDUCED = "REDUCED"   # Drawdown threshold crossed, sizes halved
    HALTED  = "HALTED"    # All new entries blocked until session reset or manual unlock


# Backward-compat alias used in old tests/references
RiskStatus = CircuitBreakerStatus


# =============================================================================
# Data types
# =============================================================================


@dataclass
class Position:
    """Represents a live open position in the portfolio."""
    symbol:       str
    shares:       int
    avg_cost:     float    # average fill price
    market_price: float    # latest mark-to-market price
    market_value: float    # shares * market_price
    stop_loss:    float    # current stop price (must be > 0)
    sector:       str = "UNKNOWN"

    @property
    def unrealized_pnl(self) -> float:
        return (self.market_price - self.avg_cost) * self.shares

    def weight(self, portfolio_equity: float) -> float:
        if portfolio_equity <= 0:
            return 0.0
        return self.market_value / portfolio_equity


@dataclass
class PortfolioState:
    """
    Snapshot of portfolio metrics passed to validate_signal().

    All monetary fields are in USD.
    """
    equity:                   float
    cash:                     float
    buying_power:             float
    positions:                dict[str, Position]       # symbol → Position
    daily_pnl:                float                     # P&L since session open
    weekly_pnl:               float                     # P&L since Monday open
    peak_equity:              float                     # all-time equity high
    drawdown:                 float                     # current DD from peak (fraction)
    circuit_breaker_status:   str                       # "NORMAL" | "REDUCED" | "HALTED"
    flicker_rate:             float                     # HMM transitions per flicker_window
    daily_trade_count:        int = 0
    sector_exposures:         dict[str, float] = field(default_factory=dict)
    last_order_times:         dict[str, datetime] = field(default_factory=dict)

    @property
    def n_open_positions(self) -> int:
        return len(self.positions)

    @property
    def total_exposure(self) -> float:
        """Gross exposure as a fraction of equity."""
        if self.equity <= 0:
            return 0.0
        return sum(p.market_value for p in self.positions.values()) / self.equity


@dataclass
class CircuitBreakerEvent:
    """One recorded circuit-breaker trigger."""
    timestamp:        datetime
    breaker_type:     str            # key into _BREAKER_DESCRIPTIONS
    actual_dd:        float          # drawdown fraction that triggered it
    equity:           float
    positions_closed: list[str]
    hmm_regime:       str            # regime label at trigger time
    description:      str


@dataclass
class RiskDecision:
    """
    Outcome of validate_signal().

    If approved=True, modified_signal holds the (possibly scaled) signal to
    execute.  If approved=False, modified_signal is None and rejection_reason
    explains why.
    """
    approved:               bool
    modified_signal:        object             # Signal | None -- avoids circular import typing
    rejection_reason:       Optional[str]
    modifications:          list[str]          # ordered list of changes applied
    circuit_breaker_active: bool
    position_size_pct:      float             # final approved weight
    leverage:               float             # final approved leverage


# Backward-compat alias
RiskCheckResult = RiskDecision


@dataclass
class DrawdownSnapshot:
    """Intraday drawdown state (backward compat -- used by legacy callers)."""
    equity_peak:   float
    equity_current: float
    daily_high:    float
    daily_start:   float
    weekly_start:  float
    daily_dd:      float = 0.0
    weekly_dd:     float = 0.0
    dd_from_peak:  float = 0.0


# =============================================================================
# CircuitBreaker
# =============================================================================


class CircuitBreaker:
    """
    Tracks daily, weekly, and peak drawdowns and transitions through
    NORMAL → REDUCED → HALTED states.

    The HALTED state for peak drawdowns writes a ``trading_halted.lock``
    file that requires MANUAL deletion to resume trading.

    Parameters
    ----------
    daily_reduce  : float  Daily DD fraction that halves sizes (0.02).
    daily_halt    : float  Daily DD fraction that halts trading (0.03).
    weekly_reduce : float  Weekly DD fraction that halves sizes (0.05).
    weekly_halt   : float  Weekly DD fraction that halts trading (0.07).
    peak_halt     : float  Peak DD fraction that halts indefinitely (0.10).
    lock_file     : str    Path to write when peak_halt fires.
    """

    def __init__(
        self,
        daily_reduce:  float = 0.02,
        daily_halt:    float = 0.03,
        weekly_reduce: float = 0.05,
        weekly_halt:   float = 0.07,
        peak_halt:     float = 0.10,
        lock_file:     str   = _LOCK_FILE_DEFAULT,
    ) -> None:
        self.daily_reduce  = daily_reduce
        self.daily_halt    = daily_halt
        self.weekly_reduce = weekly_reduce
        self.weekly_halt   = weekly_halt
        self.peak_halt     = peak_halt
        self.lock_file     = lock_file

        self._daily_start_equity:  float = 0.0
        self._weekly_start_equity: float = 0.0
        self._peak_equity:         float = 0.0
        self._daily_dd:            float = 0.0
        self._weekly_dd:           float = 0.0
        self._peak_dd:             float = 0.0
        self._status: CircuitBreakerStatus = CircuitBreakerStatus.NORMAL
        self._history: list[CircuitBreakerEvent] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        equity:          float,
        regime:          str        = "UNKNOWN",
        positions_open:  list[str]  = None,
    ) -> CircuitBreakerStatus:
        """
        Ingest a new equity reading and re-evaluate circuit-breaker state.

        Parameters
        ----------
        equity         : Current portfolio equity.
        regime         : HMM regime label at this bar (for audit log).
        positions_open : Symbols currently open (logged if halt fires).

        Returns
        -------
        CircuitBreakerStatus
        """
        if positions_open is None:
            positions_open = []

        # Update running peak
        if equity > self._peak_equity:
            self._peak_equity = equity

        # Recompute drawdowns
        self._daily_dd  = self._dd(equity, self._daily_start_equity)
        self._weekly_dd = self._dd(equity, self._weekly_start_equity)
        self._peak_dd   = self._dd(equity, self._peak_equity)

        old = self._status

        # Evaluate state in descending severity order
        if self._peak_dd >= self.peak_halt:
            if old != CircuitBreakerStatus.HALTED:
                self._trigger("PEAK_HALT", self._peak_dd, equity, positions_open, regime)
                self._write_lock_file()
            self._status = CircuitBreakerStatus.HALTED

        elif self._daily_dd >= self.daily_halt:
            if old != CircuitBreakerStatus.HALTED:
                self._trigger("DAILY_HALT", self._daily_dd, equity, positions_open, regime)
            self._status = CircuitBreakerStatus.HALTED

        elif self._weekly_dd >= self.weekly_halt:
            if old != CircuitBreakerStatus.HALTED:
                self._trigger("WEEKLY_HALT", self._weekly_dd, equity, positions_open, regime)
            self._status = CircuitBreakerStatus.HALTED

        elif self._daily_dd >= self.daily_reduce:
            if old == CircuitBreakerStatus.NORMAL:
                self._trigger("DAILY_REDUCE", self._daily_dd, equity, positions_open, regime)
            self._status = CircuitBreakerStatus.REDUCED

        elif self._weekly_dd >= self.weekly_reduce:
            if old == CircuitBreakerStatus.NORMAL:
                self._trigger("WEEKLY_REDUCE", self._weekly_dd, equity, positions_open, regime)
            self._status = CircuitBreakerStatus.REDUCED

        else:
            # Automatically recover REDUCED → NORMAL when drawdown heals.
            # HALTED stays HALTED -- requires explicit reset_daily / reset_weekly.
            if old == CircuitBreakerStatus.REDUCED:
                self._status = CircuitBreakerStatus.NORMAL
                logger.info("Circuit breaker: drawdown healed -- REDUCED -> NORMAL")

        return self._status

    def check(self) -> CircuitBreakerStatus:
        """
        Return current status.

        Also checks for the lock file on disk -- if it exists the status is
        HALTED regardless of internal state (e.g. after a restart).
        """
        if Path(self.lock_file).exists():
            return CircuitBreakerStatus.HALTED
        return self._status

    def reset_daily(self, equity: float) -> None:
        """
        Reset daily drawdown baseline at market open.

        Clears REDUCED and daily-HALT states.  Does NOT clear a peak-HALT
        (lock file) -- that requires manual deletion of the lock file.
        """
        self._daily_start_equity = equity
        self._daily_dd = 0.0
        if self._status in (CircuitBreakerStatus.REDUCED, CircuitBreakerStatus.HALTED):
            # Only recover if the lock file is gone (i.e. not a peak-halt)
            if not Path(self.lock_file).exists():
                prev = self._status
                self._status = CircuitBreakerStatus.NORMAL
                logger.info(
                    "Circuit breaker: daily reset -- %s -> NORMAL (equity=%.2f)",
                    prev.value, equity,
                )

    def reset_weekly(self, equity: float) -> None:
        """
        Reset weekly drawdown baseline at Monday market open.

        Clears REDUCED and weekly-HALT states.  Does NOT clear a peak-HALT.
        """
        self._weekly_start_equity = equity
        self._weekly_dd = 0.0
        if self._status in (CircuitBreakerStatus.REDUCED, CircuitBreakerStatus.HALTED):
            if not Path(self.lock_file).exists():
                self._status = CircuitBreakerStatus.NORMAL
                logger.info(
                    "Circuit breaker: weekly reset -- NORMAL restored (equity=%.2f)", equity
                )

    def get_history(self) -> list[CircuitBreakerEvent]:
        """Return a copy of the trigger history list."""
        return self._history.copy()

    # daily / weekly / peak drawdown read-only properties
    @property
    def daily_dd(self) -> float:
        return self._daily_dd

    @property
    def weekly_dd(self) -> float:
        return self._weekly_dd

    @property
    def peak_dd(self) -> float:
        return self._peak_dd

    @property
    def status(self) -> CircuitBreakerStatus:
        return self._status

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dd(equity: float, baseline: float) -> float:
        if baseline <= 0:
            return 0.0
        return max(0.0, (baseline - equity) / baseline)

    def _trigger(
        self,
        breaker_type:    str,
        dd:              float,
        equity:          float,
        positions_closed: list[str],
        regime:          str,
    ) -> None:
        tmpl = _BREAKER_DESCRIPTIONS.get(breaker_type, breaker_type)
        desc = tmpl.format(dd=dd * 100)
        event = CircuitBreakerEvent(
            timestamp=datetime.utcnow(),
            breaker_type=breaker_type,
            actual_dd=dd,
            equity=equity,
            positions_closed=list(positions_closed),
            hmm_regime=regime,
            description=desc,
        )
        self._history.append(event)
        logger.warning(
            "CIRCUIT BREAKER [%s] | dd=%.2f%% | equity=$%.2f | regime=%s | positions=%s",
            breaker_type, dd * 100, equity, regime, positions_closed,
        )

    def _write_lock_file(self) -> None:
        try:
            with open(self.lock_file, "w") as fh:
                fh.write(
                    f"Trading halted at {datetime.utcnow().isoformat()}Z\n"
                    f"Peak drawdown: {self._peak_dd:.2%}\n"
                    f"Delete this file manually to resume trading.\n"
                )
            logger.critical(
                "Lock file written: %s -- manual deletion required to resume.", self.lock_file
            )
        except OSError as exc:
            logger.error("Failed to write lock file %s: %s", self.lock_file, exc)


# =============================================================================
# RiskManager
# =============================================================================


class RiskManager:
    """
    Enforces per-trade and portfolio-level risk limits.

    ``validate_signal(signal, portfolio_state)`` is the single entry point.
    It has ABSOLUTE VETO POWER -- no order reaches the broker without passing
    every check listed in the module docstring.

    Parameters
    ----------
    All thresholds mirror settings.yaml ``risk:`` section.
    max_sector_exposure : float
        Maximum notional fraction in one sector (default 0.30).
    correlation_reduce : float
        60-day rolling correlation above which position is halved (default 0.70).
    correlation_reject : float
        60-day rolling correlation above which trade is rejected (default 0.85).
    gap_multiplier : float
        Assumed overnight gap-through multiple of stop distance (default 3.0).
    max_overnight_portfolio_loss : float
        Maximum fraction of portfolio lost if gap multiplier hits (default 0.02).
    min_position_dollars : float
        Minimum dollar value for any approved position (default 100.0).
    lock_file : str
        Path for the peak-DD lock file (default "trading_halted.lock").
    """

    def __init__(
        self,
        max_risk_per_trade:           float = 0.01,
        max_exposure:                 float = 0.80,
        max_leverage:                 float = 1.25,
        max_single_position:          float = 0.15,
        max_concurrent:               int   = 5,
        max_daily_trades:             int   = 20,
        daily_dd_reduce:              float = 0.02,
        daily_dd_halt:                float = 0.03,
        weekly_dd_reduce:             float = 0.05,
        weekly_dd_halt:               float = 0.07,
        max_dd_from_peak:             float = 0.10,
        max_sector_exposure:          float = 0.30,
        correlation_reduce:           float = 0.70,
        correlation_reject:           float = 0.85,
        gap_multiplier:               float = 3.0,
        max_overnight_portfolio_loss: float = 0.02,
        min_position_dollars:         float = 100.0,
        lock_file:                    str   = _LOCK_FILE_DEFAULT,
    ) -> None:
        self.max_risk_per_trade           = max_risk_per_trade
        self.max_exposure                 = max_exposure
        self.max_leverage                 = max_leverage
        self.max_single_position          = max_single_position
        self.max_concurrent               = max_concurrent
        self.max_daily_trades             = max_daily_trades
        self.max_sector_exposure          = max_sector_exposure
        self.correlation_reduce           = correlation_reduce
        self.correlation_reject           = correlation_reject
        self.gap_multiplier               = gap_multiplier
        self.max_overnight_portfolio_loss = max_overnight_portfolio_loss
        self.min_position_dollars         = min_position_dollars

        self.circuit_breaker = CircuitBreaker(
            daily_reduce  = daily_dd_reduce,
            daily_halt    = daily_dd_halt,
            weekly_reduce = weekly_dd_reduce,
            weekly_halt   = weekly_dd_halt,
            peak_halt     = max_dd_from_peak,
            lock_file     = lock_file,
        )

        # Internal state
        self._daily_trade_count:  int = 0
        self._last_order_times:   dict[str, datetime] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_signal(
        self,
        signal,                                  # core.regime_strategies.Signal
        portfolio_state:     PortfolioState,
        price_history:       Optional[pd.DataFrame] = None,
        bid:                 Optional[float]        = None,
        ask:                 Optional[float]        = None,
        tradeable:           bool                   = True,
    ) -> RiskDecision:
        """
        Validate (and optionally scale) a proposed signal before execution.

        Parameters
        ----------
        signal          : Signal from StrategyOrchestrator.
        portfolio_state : Current portfolio snapshot.
        price_history   : Last 60+ bars of close prices (columns = symbols)
                          used for rolling correlation.  Pass None to skip.
        bid / ask       : Live quotes for spread check.  Pass None to skip.
        tradeable       : False if the broker reports the symbol is not
                          currently tradeable.

        Returns
        -------
        RiskDecision
        """
        from core.regime_strategies import Direction  # local import avoids any circular risk

        mods:     list[str] = []
        equity:   float     = portfolio_state.equity

        # ----------------------------------------------------------------
        # Check 0 -- lock file / circuit breaker halt
        # ----------------------------------------------------------------
        cb_status = self.circuit_breaker.check()
        if cb_status == CircuitBreakerStatus.HALTED:
            reason = (
                f"trading_halted.lock exists -- delete to resume"
                if Path(self.circuit_breaker.lock_file).exists()
                else "circuit breaker HALTED"
            )
            return self._reject(signal, reason, cb_status)

        # ----------------------------------------------------------------
        # FLAT / exit signals bypass entry checks -- always approve
        # ----------------------------------------------------------------
        if hasattr(signal, "direction") and signal.direction == Direction.FLAT:
            return self._approve(signal, mods, cb_status)

        # ----------------------------------------------------------------
        # Check 1 -- tradeable status
        # ----------------------------------------------------------------
        if not tradeable:
            return self._reject(signal, f"REJECTED: {signal.symbol} not tradeable", cb_status)

        # ----------------------------------------------------------------
        # Check 2 -- stop-loss required
        # ----------------------------------------------------------------
        stop = getattr(signal, "stop_loss", None) or 0.0
        entry = getattr(signal, "entry_price", 0.0) or 0.0
        if stop <= 0 or entry <= 0:
            return self._reject(
                signal,
                "REJECTED: stop-loss missing or zero -- all entries require a valid stop-loss",
                cb_status,
            )
        if stop >= entry:
            return self._reject(
                signal,
                f"REJECTED: stop-loss ({stop:.2f}) >= entry ({entry:.2f}) -- invalid",
                cb_status,
            )

        # ----------------------------------------------------------------
        # Check 3 -- daily trade count
        # ----------------------------------------------------------------
        if self._daily_trade_count >= self.max_daily_trades:
            return self._reject(
                signal,
                f"REJECTED: daily trade limit ({self.max_daily_trades}) reached",
                cb_status,
            )

        # ----------------------------------------------------------------
        # Check 4 -- duplicate order guard (60-second window)
        # ----------------------------------------------------------------
        last_ts = self._last_order_times.get(signal.symbol)
        if last_ts is not None:
            secs = (datetime.utcnow() - last_ts).total_seconds()
            if secs < 60.0:
                return self._reject(
                    signal,
                    f"REJECTED: duplicate order for {signal.symbol} ({secs:.0f}s < 60s gap)",
                    cb_status,
                )

        # ----------------------------------------------------------------
        # Check 5 -- max concurrent positions
        # ----------------------------------------------------------------
        n_open = portfolio_state.n_open_positions
        is_new = signal.symbol not in portfolio_state.positions
        if is_new and n_open >= self.max_concurrent:
            return self._reject(
                signal,
                f"REJECTED: max concurrent positions ({self.max_concurrent}) reached",
                cb_status,
            )

        # ----------------------------------------------------------------
        # Check 6 -- bid-ask spread (< 0.5 %)
        # ----------------------------------------------------------------
        if bid is not None and ask is not None and bid > 0:
            spread_pct = (ask - bid) / bid
            if spread_pct > 0.005:
                return self._reject(
                    signal,
                    f"REJECTED: bid-ask spread {spread_pct:.3%} > 0.5%",
                    cb_status,
                )

        # ----------------------------------------------------------------
        # Check 7 -- position sizing via stop-loss-distance (1 % portfolio risk)
        # ----------------------------------------------------------------
        stop_distance = entry - stop   # always positive (checked above)
        dollar_risk   = equity * self.max_risk_per_trade
        shares_risk   = dollar_risk / stop_distance
        weight_risk   = (shares_risk * entry) / equity if equity > 0 else 0.0

        # Start from the signal's requested size, cap by risk model
        approved_weight = float(getattr(signal, "position_size_pct", weight_risk))
        if approved_weight > weight_risk:
            mods.append(
                f"size {approved_weight:.1%} -> {weight_risk:.1%} "
                f"(1% risk cap: ${dollar_risk:.0f} / ${stop_distance:.2f} stop-dist)"
            )
            approved_weight = weight_risk

        # ----------------------------------------------------------------
        # Check 8 -- overnight gap risk  (3× stop-distance gap <= 2 % portfolio)
        # ----------------------------------------------------------------
        gap_distance_pct = self.gap_multiplier * stop_distance / entry
        if gap_distance_pct > 0:
            max_weight_gap = self.max_overnight_portfolio_loss / gap_distance_pct
            if approved_weight > max_weight_gap:
                mods.append(
                    f"size {approved_weight:.1%} -> {max_weight_gap:.1%} "
                    f"(overnight gap risk: {self.gap_multiplier:.0f}x stop-through <= "
                    f"{self.max_overnight_portfolio_loss:.0%} portfolio)"
                )
                approved_weight = max_weight_gap

        # ----------------------------------------------------------------
        # Check 9 -- max single-position cap
        # ----------------------------------------------------------------
        if approved_weight > self.max_single_position:
            mods.append(
                f"size {approved_weight:.1%} -> {self.max_single_position:.1%} "
                f"(max single position {self.max_single_position:.0%})"
            )
            approved_weight = self.max_single_position

        # ----------------------------------------------------------------
        # Check 10 -- total exposure cap
        # ----------------------------------------------------------------
        current_exp = portfolio_state.total_exposure
        available   = self.max_exposure - current_exp
        if approved_weight > available:
            if available <= 0.001:
                return self._reject(
                    signal,
                    f"REJECTED: total exposure cap ({self.max_exposure:.0%}) reached "
                    f"(current={current_exp:.1%})",
                    cb_status,
                )
            mods.append(
                f"size {approved_weight:.1%} -> {available:.1%} "
                f"(total exposure cap {self.max_exposure:.0%}, current={current_exp:.1%})"
            )
            approved_weight = available

        # ----------------------------------------------------------------
        # Check 11 -- minimum position ($100)
        # ----------------------------------------------------------------
        if approved_weight * equity < self.min_position_dollars:
            return self._reject(
                signal,
                f"REJECTED: position ${approved_weight * equity:.2f} < "
                f"${self.min_position_dollars:.0f} minimum",
                cb_status,
            )

        # ----------------------------------------------------------------
        # Check 12 -- leverage rules
        # ----------------------------------------------------------------
        approved_leverage = float(getattr(signal, "leverage", 1.0))
        cb_active         = (cb_status != CircuitBreakerStatus.NORMAL)
        high_flicker      = portfolio_state.flicker_rate > 0.20

        force_1x = (
            cb_active
            or n_open >= 3
            or high_flicker
            or not getattr(signal, "metadata", {}).get("regime_confirmed", True)
        )
        if force_1x and approved_leverage > 1.0:
            reasons = []
            if cb_active:         reasons.append("circuit-breaker active")
            if n_open >= 3:       reasons.append(f"{n_open} positions open")
            if high_flicker:      reasons.append("high flicker rate")
            mods.append(
                f"leverage {approved_leverage:.2f}x -> 1.0x ({', '.join(reasons)})"
            )
            approved_leverage = 1.0

        if approved_leverage > self.max_leverage:
            mods.append(f"leverage capped at {self.max_leverage:.2f}x")
            approved_leverage = self.max_leverage

        # ----------------------------------------------------------------
        # Check 13 -- sector exposure cap
        # ----------------------------------------------------------------
        sector  = (
            getattr(signal, "metadata", {}).get("sector", "UNKNOWN")
            if hasattr(signal, "metadata")
            else "UNKNOWN"
        )
        if portfolio_state.sector_exposures and equity > 0:
            sect_val = portfolio_state.sector_exposures.get(sector, 0.0)
            sect_pct = sect_val / equity
            if sect_pct >= self.max_sector_exposure:
                return self._reject(
                    signal,
                    f"REJECTED: sector '{sector}' exposure {sect_pct:.1%} >= "
                    f"{self.max_sector_exposure:.0%} cap",
                    cb_status,
                )
            # Partial cap: don't let this trade push sector over the limit
            remaining_sector = self.max_sector_exposure - sect_pct
            if approved_weight > remaining_sector:
                mods.append(
                    f"size {approved_weight:.1%} -> {remaining_sector:.1%} "
                    f"(sector cap: '{sector}' at {sect_pct:.1%})"
                )
                approved_weight = remaining_sector

        # ----------------------------------------------------------------
        # Check 14 -- rolling 60-day correlation with existing positions
        # ----------------------------------------------------------------
        if price_history is not None and portfolio_state.positions:
            corr_action = self._check_correlation(
                signal.symbol, portfolio_state.positions, price_history
            )
            if corr_action == "REJECT":
                return self._reject(
                    signal,
                    f"REJECTED: {signal.symbol} correlation > {self.correlation_reject:.0%} "
                    f"with existing position",
                    cb_status,
                )
            elif corr_action == "REDUCE":
                mods.append(
                    f"size halved (correlation > {self.correlation_reduce:.0%} "
                    f"with existing position)"
                )
                approved_weight *= 0.5

        # ----------------------------------------------------------------
        # Check 15 -- REDUCED-mode 50 % haircut
        # ----------------------------------------------------------------
        if cb_status == CircuitBreakerStatus.REDUCED:
            mods.append("size halved, leverage -> 1.0x (circuit-breaker REDUCED mode)")
            approved_weight  *= 0.5
            approved_leverage = 1.0

        # ----------------------------------------------------------------
        # Final minimum check (after all scaling)
        # ----------------------------------------------------------------
        if approved_weight * equity < self.min_position_dollars:
            return self._reject(
                signal,
                f"REJECTED: position ${approved_weight * equity:.2f} < "
                f"${self.min_position_dollars:.0f} after risk scaling",
                cb_status,
            )

        # ----------------------------------------------------------------
        # Build the approved (possibly modified) signal
        # ----------------------------------------------------------------
        mod_signal = self._clone_signal(signal, approved_weight, approved_leverage, mods)
        return RiskDecision(
            approved               = True,
            modified_signal        = mod_signal,
            rejection_reason       = None,
            modifications          = mods,
            circuit_breaker_active = cb_active,
            position_size_pct      = approved_weight,
            leverage               = approved_leverage,
        )

    def update_equity(
        self,
        equity:    float,
        regime:    str              = "UNKNOWN",
        positions: list[str]        = None,
        timestamp: Optional[datetime] = None,
    ) -> CircuitBreakerStatus:
        """
        Ingest a new equity reading, update circuit-breaker state, and
        update the legacy DrawdownSnapshot for backward compat.

        Parameters
        ----------
        equity    : Current portfolio total equity in USD.
        regime    : HMM regime label at this bar.
        positions : Open symbol list (for circuit-breaker logs).
        timestamp : Bar timestamp (unused beyond logging).

        Returns
        -------
        CircuitBreakerStatus
        """
        return self.circuit_breaker.update(equity, regime, positions or [])

    def record_fill(self, symbol: str) -> None:
        """
        Increment the daily trade counter and record fill timestamp.
        Call after each confirmed broker fill.
        """
        self._daily_trade_count += 1
        self._last_order_times[symbol] = datetime.utcnow()
        logger.debug(
            "Fill recorded: %s | daily_trades=%d", symbol, self._daily_trade_count
        )

    def reset_daily(self, equity: float = 0.0) -> None:
        """
        Reset intraday counters.  Call at market open each day.
        """
        self._daily_trade_count = 0
        self.circuit_breaker.reset_daily(equity)
        logger.info("RiskManager: daily reset complete")

    def reset_weekly(self, equity: float = 0.0) -> None:
        """
        Reset weekly drawdown baseline.  Call at Monday market open.
        """
        self.circuit_breaker.reset_weekly(equity)
        logger.info("RiskManager: weekly reset complete")

    @classmethod
    def from_config(cls, config: dict) -> "RiskManager":
        """
        Construct a RiskManager from the ``risk:`` section of settings.yaml.

        Parameters
        ----------
        config : dict
            The ``risk`` dict loaded from settings.yaml.
        """
        return cls(
            max_risk_per_trade  = config.get("max_risk_per_trade",  0.01),
            max_exposure        = config.get("max_exposure",        0.80),
            max_leverage        = config.get("max_leverage",        1.25),
            max_single_position = config.get("max_single_position", 0.15),
            max_concurrent      = config.get("max_concurrent",        5),
            max_daily_trades    = config.get("max_daily_trades",      20),
            daily_dd_reduce     = config.get("daily_dd_reduce",    0.02),
            daily_dd_halt       = config.get("daily_dd_halt",      0.03),
            weekly_dd_reduce    = config.get("weekly_dd_reduce",   0.05),
            weekly_dd_halt      = config.get("weekly_dd_halt",     0.07),
            max_dd_from_peak    = config.get("max_dd_from_peak",   0.10),
        )

    # ------------------------------------------------------------------
    # Legacy API (backward compat for old callers using check_order)
    # ------------------------------------------------------------------

    def check_order(
        self,
        symbol:          str,
        requested_weight: float,
        stop_price:       Optional[float],
        equity:           float,
        current_weights:  dict[str, float],
        open_positions:   dict[str, float],
    ) -> RiskDecision:
        """
        Backward-compatible wrapper around validate_signal().
        New callers should use validate_signal() directly.
        """
        from core.regime_strategies import Direction, Signal

        # Build a minimal Signal from the raw parameters
        entry_price = sum(open_positions.values()) / len(open_positions) if open_positions else 100.0
        stop = stop_price or (entry_price * 0.97)

        dummy_signal = Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=1.0,
            entry_price=entry_price,
            stop_loss=stop,
            position_size_pct=requested_weight,
            leverage=1.0,
            regime_id=0,
            regime_name="UNKNOWN",
            regime_probability=1.0,
            timestamp=None,
            reasoning="check_order compat",
            strategy_name="LEGACY",
        )
        positions = {
            s: Position(
                symbol=s,
                shares=1,
                avg_cost=v,
                market_price=v,
                market_value=v,
                stop_loss=v * 0.95,
            )
            for s, v in open_positions.items()
        }
        state = PortfolioState(
            equity=equity,
            cash=equity - sum(open_positions.values()),
            buying_power=equity,
            positions=positions,
            daily_pnl=0.0,
            weekly_pnl=0.0,
            peak_equity=equity,
            drawdown=0.0,
            circuit_breaker_status=self.circuit_breaker.status.value,
            flicker_rate=0.0,
        )
        return self.validate_signal(dummy_signal, state)

    # ------------------------------------------------------------------
    # Legacy properties
    # ------------------------------------------------------------------

    @property
    def status(self) -> CircuitBreakerStatus:
        """Current circuit-breaker status."""
        return self.circuit_breaker.check()

    @property
    def drawdown(self) -> DrawdownSnapshot:
        """Backward-compat DrawdownSnapshot."""
        cb = self.circuit_breaker
        peak = cb._peak_equity
        return DrawdownSnapshot(
            equity_peak    = peak,
            equity_current = peak * (1 - cb._peak_dd) if peak > 0 else 0.0,
            daily_high     = cb._daily_start_equity,
            daily_start    = cb._daily_start_equity,
            weekly_start   = cb._weekly_start_equity,
            daily_dd       = cb._daily_dd,
            weekly_dd      = cb._weekly_dd,
            dd_from_peak   = cb._peak_dd,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reject(
        self,
        signal,
        reason:    str,
        cb_status: CircuitBreakerStatus = CircuitBreakerStatus.NORMAL,
    ) -> RiskDecision:
        logger.info("RiskManager REJECT [%s]: %s", getattr(signal, "symbol", "?"), reason)
        return RiskDecision(
            approved               = False,
            modified_signal        = None,
            rejection_reason       = reason,
            modifications          = [],
            circuit_breaker_active = cb_status != CircuitBreakerStatus.NORMAL,
            position_size_pct      = 0.0,
            leverage               = 0.0,
        )

    def _approve(
        self,
        signal,
        modifications: list[str],
        cb_status:     CircuitBreakerStatus,
    ) -> RiskDecision:
        sz  = float(getattr(signal, "position_size_pct", 0.0))
        lev = float(getattr(signal, "leverage", 1.0))
        return RiskDecision(
            approved               = True,
            modified_signal        = signal,
            rejection_reason       = None,
            modifications          = modifications,
            circuit_breaker_active = cb_status != CircuitBreakerStatus.NORMAL,
            position_size_pct      = sz,
            leverage               = lev,
        )

    def _clone_signal(
        self,
        signal,
        approved_weight:   float,
        approved_leverage: float,
        mods:              list[str],
    ):
        """
        Return a shallow copy of signal with updated position_size_pct,
        leverage, and reasoning.  Handles both dataclasses and dicts.
        """
        import copy
        s = copy.copy(signal)
        s.position_size_pct = approved_weight
        s.leverage          = approved_leverage
        if mods:
            existing = getattr(s, "reasoning", "")
            s.reasoning = existing + f" [RISK: {'; '.join(mods)}]"
        return s

    def _check_correlation(
        self,
        symbol:    str,
        positions: dict[str, Position],
        prices:    pd.DataFrame,
    ) -> str:
        """
        Compute 60-day rolling correlation between ``symbol`` and all open
        positions.

        Returns
        -------
        "OK" | "REDUCE" | "REJECT"
        """
        if symbol not in prices.columns:
            return "OK"

        sym_ret = prices[symbol].pct_change().dropna().tail(60)
        max_corr = 0.0

        for pos_sym in positions:
            if pos_sym not in prices.columns or pos_sym == symbol:
                continue
            pos_ret = prices[pos_sym].pct_change().dropna().tail(60)
            aligned = pd.concat([sym_ret, pos_ret], axis=1, join="inner").dropna()
            if len(aligned) < 10:
                continue
            corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            max_corr = max(max_corr, abs(corr))

        if max_corr >= self.correlation_reject:
            logger.info(
                "Correlation REJECT: %s max_corr=%.2f (threshold %.2f)",
                symbol, max_corr, self.correlation_reject,
            )
            return "REJECT"
        if max_corr >= self.correlation_reduce:
            logger.info(
                "Correlation REDUCE: %s max_corr=%.2f (threshold %.2f)",
                symbol, max_corr, self.correlation_reduce,
            )
            return "REDUCE"
        return "OK"
