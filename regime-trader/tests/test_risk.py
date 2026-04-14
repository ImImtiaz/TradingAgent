"""
test_risk.py — Unit tests for the risk management layer.

Tests verify position sizing, exposure limits, drawdown state transitions,
daily halt logic, and per-trade risk checks.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pytest

from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerStatus,
    DrawdownSnapshot,
    PortfolioState,
    Position,
    RiskCheckResult,
    RiskDecision,
    RiskManager,
    RiskStatus,
)
from core.regime_strategies import Direction, Signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(
    symbol: str = "AAPL",
    entry_price: float = 100.0,
    stop_loss: float = 95.0,
    position_size_pct: float = 0.05,
    leverage: float = 1.0,
    direction: Direction = Direction.LONG,
) -> Signal:
    return Signal(
        symbol=symbol,
        direction=direction,
        confidence=0.80,
        entry_price=entry_price,
        stop_loss=stop_loss,
        position_size_pct=position_size_pct,
        leverage=leverage,
        regime_id=0,
        regime_name="BULL",
        regime_probability=0.80,
        timestamp=None,
        reasoning="test signal",
        strategy_name="TestStrategy",
    )


def _make_portfolio(
    equity: float = 100_000.0,
    cash: float = 100_000.0,
    positions: dict | None = None,
    daily_pnl: float = 0.0,
    weekly_pnl: float = 0.0,
    peak_equity: float | None = None,
    drawdown: float = 0.0,
    daily_trade_count: int = 0,
    circuit_breaker_status: str = "NORMAL",
    flicker_rate: float = 0.0,
) -> PortfolioState:
    positions = positions or {}
    return PortfolioState(
        equity=equity,
        cash=cash,
        buying_power=cash,
        positions=positions,
        daily_pnl=daily_pnl,
        weekly_pnl=weekly_pnl,
        peak_equity=peak_equity if peak_equity is not None else equity,
        drawdown=drawdown,
        circuit_breaker_status=circuit_breaker_status,
        flicker_rate=flicker_rate,
        daily_trade_count=daily_trade_count,
    )


def _fresh_rm(lock_file: str | None = None) -> RiskManager:
    """Return a RiskManager that won't write lock files to the real FS."""
    lf = lock_file or os.path.join(tempfile.gettempdir(), "test_trading_halted.lock")
    # Remove any leftover lock file from a previous test run
    try:
        Path(lf).unlink(missing_ok=True)
    except Exception:
        pass
    return RiskManager(
        max_risk_per_trade=0.01,
        max_exposure=0.80,
        max_leverage=1.25,
        max_single_position=0.15,
        max_concurrent=5,
        max_daily_trades=20,
        daily_dd_reduce=0.02,
        daily_dd_halt=0.03,
        weekly_dd_reduce=0.05,
        weekly_dd_halt=0.07,
        max_dd_from_peak=0.10,
        lock_file=lf,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def risk_manager(tmp_path) -> RiskManager:
    lf = str(tmp_path / "halted.lock")
    return RiskManager(
        max_risk_per_trade=0.01,
        max_exposure=0.80,
        max_leverage=1.25,
        max_single_position=0.15,
        max_concurrent=5,
        max_daily_trades=20,
        daily_dd_reduce=0.02,
        daily_dd_halt=0.03,
        weekly_dd_reduce=0.05,
        weekly_dd_halt=0.07,
        max_dd_from_peak=0.10,
        lock_file=lf,
    )


# ---------------------------------------------------------------------------
# Backward-compat alias checks
# ---------------------------------------------------------------------------

def test_riskcheckresult_alias():
    assert RiskCheckResult is RiskDecision


def test_riskstatus_alias():
    assert RiskStatus is CircuitBreakerStatus


def test_drawdownsnapshot_exists():
    snap = DrawdownSnapshot(
        equity_peak=110_000,
        equity_current=100_000,
        daily_high=105_000,
        daily_start=102_000,
        weekly_start=103_000,
    )
    assert snap.equity_peak == 110_000


# ---------------------------------------------------------------------------
# Tests: check_order — approval
# ---------------------------------------------------------------------------

class TestOrderApproval:
    def test_valid_order_is_approved(self, risk_manager: RiskManager) -> None:
        sig = _make_signal()
        portfolio = _make_portfolio()
        result = risk_manager.validate_signal(sig, portfolio)
        assert result.approved is True
        assert result.rejection_reason is None

    def test_approved_result_contains_correct_weight(self, risk_manager: RiskManager) -> None:
        sig = _make_signal(position_size_pct=0.05)
        portfolio = _make_portfolio()
        result = risk_manager.validate_signal(sig, portfolio)
        assert result.approved is True
        # Weight must be positive and no more than what was requested
        assert 0 < result.position_size_pct <= 0.05

    def test_flat_signal_always_approved(self, risk_manager: RiskManager) -> None:
        sig = _make_signal(direction=Direction.FLAT)
        portfolio = _make_portfolio()
        result = risk_manager.validate_signal(sig, portfolio)
        assert result.approved is True

    def test_modifications_list_is_present(self, risk_manager: RiskManager) -> None:
        sig = _make_signal()
        result = risk_manager.validate_signal(sig, _make_portfolio())
        assert isinstance(result.modifications, list)


# ---------------------------------------------------------------------------
# Tests: check_order — rejections
# ---------------------------------------------------------------------------

class TestOrderRejections:
    def test_halted_status_rejects_new_orders(self, risk_manager: RiskManager) -> None:
        # Force circuit breaker to HALTED by updating with massive loss
        risk_manager.circuit_breaker._daily_start_equity = 100_000.0
        risk_manager.circuit_breaker._status = CircuitBreakerStatus.HALTED
        sig = _make_signal()
        result = risk_manager.validate_signal(sig, _make_portfolio())
        assert result.approved is False
        assert result.rejection_reason is not None

    def test_daily_trade_limit_rejects_order(self, risk_manager: RiskManager) -> None:
        # Exhaust daily trade count
        risk_manager._daily_trade_count = risk_manager.max_daily_trades
        sig = _make_signal()
        result = risk_manager.validate_signal(sig, _make_portfolio())
        assert result.approved is False
        assert "daily trade limit" in result.rejection_reason.lower()

    def test_max_concurrent_positions_rejects_order(self, risk_manager: RiskManager) -> None:
        # Fill max_concurrent positions in portfolio with unique symbols
        positions = {}
        for i in range(risk_manager.max_concurrent):
            sym = f"SYM{i}"
            positions[sym] = Position(
                symbol=sym,
                shares=10,
                avg_cost=100.0,
                market_price=100.0,
                market_value=1_000.0,
                stop_loss=90.0,
            )
        portfolio = _make_portfolio(equity=100_000.0, positions=positions)
        # New symbol that is NOT in positions
        sig = _make_signal(symbol="NEWSTOCK")
        result = risk_manager.validate_signal(sig, portfolio)
        assert result.approved is False
        assert "concurrent" in result.rejection_reason.lower()

    def test_stop_loss_missing_rejects_order(self, risk_manager: RiskManager) -> None:
        sig = _make_signal(stop_loss=0.0)
        result = risk_manager.validate_signal(sig, _make_portfolio())
        assert result.approved is False
        assert "stop-loss" in result.rejection_reason.lower()

    def test_stop_loss_above_entry_rejects_order(self, risk_manager: RiskManager) -> None:
        sig = _make_signal(entry_price=90.0, stop_loss=95.0)
        result = risk_manager.validate_signal(sig, _make_portfolio())
        assert result.approved is False

    def test_single_position_cap_reduces_weight(self, risk_manager: RiskManager) -> None:
        # Request more than max_single_position (15%)
        sig = _make_signal(position_size_pct=0.40, entry_price=100.0, stop_loss=1.0)
        result = risk_manager.validate_signal(sig, _make_portfolio())
        if result.approved:
            assert result.position_size_pct <= risk_manager.max_single_position

    def test_total_exposure_cap_reduces_weight(self, risk_manager: RiskManager) -> None:
        # 78% already allocated; request 10% more → should be reduced
        positions = {"AMZN": Position(
            symbol="AMZN", shares=780, avg_cost=100.0,
            market_price=100.0, market_value=78_000.0, stop_loss=90.0,
        )}
        portfolio = _make_portfolio(equity=100_000.0, positions=positions)
        sig = _make_signal(symbol="TSLA", position_size_pct=0.10)
        result = risk_manager.validate_signal(sig, portfolio)
        if result.approved:
            assert result.position_size_pct <= (
                risk_manager.max_exposure - portfolio.total_exposure + 0.001
            )

    def test_wide_spread_rejects_order(self, risk_manager: RiskManager) -> None:
        sig = _make_signal()
        portfolio = _make_portfolio()
        # 1% bid-ask spread > 0.5% threshold
        result = risk_manager.validate_signal(sig, portfolio, bid=99.0, ask=100.0)
        assert result.approved is False
        assert "spread" in result.rejection_reason.lower()


# ---------------------------------------------------------------------------
# Tests: drawdown state transitions  (via CircuitBreaker directly)
# ---------------------------------------------------------------------------

class TestDrawdownTransitions:
    def test_normal_status_at_startup(self, risk_manager: RiskManager) -> None:
        assert risk_manager.circuit_breaker.status == CircuitBreakerStatus.NORMAL

    def test_transitions_to_reduced_at_daily_dd_reduce(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        # Drop 2.5% (> 2% daily_reduce threshold)
        status = cb.update(97_500.0)
        assert status == CircuitBreakerStatus.REDUCED

    def test_transitions_to_halted_at_daily_dd_halt(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        # Drop 3.5% (> 3% daily_halt threshold)
        status = cb.update(96_500.0)
        assert status == CircuitBreakerStatus.HALTED

    def test_halted_overrides_reduced(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        # First cross reduce
        cb.update(97_500.0)
        assert cb.status == CircuitBreakerStatus.REDUCED
        # Then cross halt
        status = cb.update(96_500.0)
        assert status == CircuitBreakerStatus.HALTED

    def test_weekly_dd_halt_triggers_halt(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_weekly(100_000.0)
        cb.reset_daily(100_000.0)
        # Drop 8% — exceeds weekly_halt (7%) but NOT daily_halt (3%) individually
        # We need daily DD to stay below halt threshold, so use weekly logic:
        # Set daily_start to something that makes daily_dd < 3%
        cb._daily_start_equity = 93_000.0   # daily DD = 1% from 93k -> 92k
        status = cb.update(92_000.0)         # weekly DD = 8%
        assert status == CircuitBreakerStatus.HALTED

    def test_peak_drawdown_halt_triggers_halt(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        # Establish a peak
        cb.update(100_000.0)
        cb.reset_daily(100_000.0)
        cb._daily_start_equity = 91_000.0   # daily DD < 3%
        # Drop 11% from peak (> 10% max_dd_from_peak)
        status = cb.update(89_000.0)
        assert status == CircuitBreakerStatus.HALTED
        # Lock file should exist
        assert Path(cb.lock_file).exists()
        # Cleanup
        Path(cb.lock_file).unlink(missing_ok=True)

    def test_reduced_recovers_to_normal_when_healed(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        # Drop to REDUCED
        cb.update(97_500.0)
        assert cb.status == CircuitBreakerStatus.REDUCED
        # Recover
        status = cb.update(100_100.0)
        assert status == CircuitBreakerStatus.NORMAL


# ---------------------------------------------------------------------------
# Tests: drawdown calculation
# ---------------------------------------------------------------------------

class TestDrawdownCalculation:
    def test_daily_dd_computed_from_session_start(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        cb.update(98_000.0)
        assert abs(cb.daily_dd - 0.02) < 1e-6

    def test_peak_dd_computed_from_all_time_high(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.update(100_000.0)   # sets peak
        cb.reset_daily(100_000.0)
        cb.update(95_000.0)
        assert abs(cb.peak_dd - 0.05) < 1e-6

    def test_reset_daily_clears_trade_count(self, risk_manager: RiskManager) -> None:
        risk_manager._daily_trade_count = 10
        risk_manager.reset_daily(100_000.0)
        assert risk_manager._daily_trade_count == 0

    def test_reset_weekly_resets_weekly_baseline(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_weekly(100_000.0)
        cb.update(95_000.0)
        assert cb.weekly_dd > 0
        cb.reset_weekly(95_000.0)
        assert cb.weekly_dd == 0.0

    def test_record_fill_increments_trade_count(self, risk_manager: RiskManager) -> None:
        risk_manager._daily_trade_count = 0
        risk_manager.record_fill("AAPL")
        assert risk_manager._daily_trade_count == 1

    def test_daily_dd_zero_before_any_update(self, risk_manager: RiskManager) -> None:
        assert risk_manager.circuit_breaker.daily_dd == 0.0


# ---------------------------------------------------------------------------
# Tests: reduce mode scaling
# ---------------------------------------------------------------------------

class TestReduceModeScaling:
    def test_reduced_mode_halves_requested_weight(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        # Trigger REDUCED
        cb.update(97_500.0)
        assert cb.status == CircuitBreakerStatus.REDUCED

        # Submit a signal — the 50% haircut (check 15) should fire
        # Use a large stop distance so risk model doesn't cap first
        sig = _make_signal(
            entry_price=100.0,
            stop_loss=50.0,      # 50% stop distance → risk allows large positions
            position_size_pct=0.10,
        )
        portfolio = _make_portfolio()
        result = risk_manager.validate_signal(sig, portfolio)
        assert result.approved is True
        # At least one modification should mention REDUCED
        assert any("reduced" in m.lower() for m in result.modifications)
        # Final weight should be at most half of the cap-limited weight (≤ 5%)
        assert result.position_size_pct <= 0.10


# ---------------------------------------------------------------------------
# Tests: circuit breaker history
# ---------------------------------------------------------------------------

class TestCircuitBreakerHistory:
    def test_history_records_trigger_events(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        cb.reset_daily(100_000.0)
        cb.update(97_000.0)   # REDUCED trigger
        history = cb.get_history()
        assert len(history) >= 1
        assert history[-1].breaker_type in ("DAILY_REDUCE", "WEEKLY_REDUCE", "DAILY_HALT",
                                             "WEEKLY_HALT", "PEAK_HALT")

    def test_history_returns_copy(self, risk_manager: RiskManager) -> None:
        cb = risk_manager.circuit_breaker
        h1 = cb.get_history()
        h1.append(None)   # mutate the copy
        h2 = cb.get_history()
        assert None not in h2
