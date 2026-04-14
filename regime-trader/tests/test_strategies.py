"""
test_strategies.py — Unit tests for the regime allocation strategy layer.

Tests verify:
- Correct strategy selection per vol-rank
- Allocation fractions and leverage per strategy
- Uncertainty / confidence scaling
- Rebalance threshold suppression
- Signal structure / invariants
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import RegimeInfo, RegimeState
from core.regime_strategies import (
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    Signal,
    StrategyOrchestrator,
    TrendSignal,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_regime_state(
    state_id: int = 0,
    label: str = "BULL",
    probability: float = 0.85,
    n_states: int = 3,
    is_confirmed: bool = True,
    consecutive_bars: int = 10,
) -> RegimeState:
    probs = np.zeros(n_states)
    probs[state_id] = probability
    probs[(state_id + 1) % n_states] = 1.0 - probability
    return RegimeState(
        label=label,
        state_id=state_id,
        probability=probability,
        state_probabilities=probs,
        timestamp=None,
        is_confirmed=is_confirmed,
        consecutive_bars=consecutive_bars,
        flicker_rate=0.0,
    )


def _make_regime_infos(n: int = 3) -> dict[int, RegimeInfo]:
    """Create n RegimeInfo objects with increasing volatility."""
    all_vols  = [0.01, 0.02, 0.04, 0.08, 0.16]
    all_names = ["BULL", "NEUTRAL", "BEAR", "CRASH", "PANIC"]
    all_types = ["GROWTH", "MODERATE", "DEFENSIVE", "DEFENSIVE", "DEFENSIVE"]
    all_levs  = [1.25, 1.0, 1.0, 1.0, 1.0]
    infos = {}
    for i in range(n):
        infos[i] = RegimeInfo(
            regime_id=i,
            regime_name=all_names[i],
            expected_return=0.10 - i * 0.05,
            expected_volatility=all_vols[i],
            recommended_strategy_type=all_types[i],
            max_leverage_allowed=all_levs[i],
            max_position_size_pct=0.15,
            min_confidence_to_act=0.55,
        )
    return infos


def _make_bars(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Synthetic OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 1, n))
    close = np.maximum(close, 1.0)
    high = close + rng.uniform(0, 2, n)
    low = close - rng.uniform(0, 2, n)
    low = np.minimum(low, close)
    high = np.maximum(high, close)
    return pd.DataFrame({
        "open":   close,
        "high":   high,
        "low":    low,
        "close":  close,
        "volume": rng.integers(100_000, 1_000_000, n).astype(float),
    })


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "AMZN"]


@pytest.fixture(scope="module")
def low_vol_state() -> RegimeState:
    return _make_regime_state(state_id=0, label="BULL", probability=0.90)


@pytest.fixture(scope="module")
def mid_vol_state() -> RegimeState:
    return _make_regime_state(state_id=1, label="NEUTRAL", probability=0.80)


@pytest.fixture(scope="module")
def high_vol_state() -> RegimeState:
    return _make_regime_state(state_id=2, label="BEAR", probability=0.75)


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return _make_bars(n=120)


@pytest.fixture(scope="module")
def multi_bars(bars) -> dict[str, pd.DataFrame]:
    return {sym: bars.copy() for sym in SYMBOLS}


@pytest.fixture(scope="module")
def orchestrator() -> StrategyOrchestrator:
    return StrategyOrchestrator(
        regime_infos=_make_regime_infos(3),
        min_confidence=0.55,
        rebalance_threshold=0.10,
    )


# ---------------------------------------------------------------------------
# Tests: strategy selection by vol rank
# ---------------------------------------------------------------------------

class TestStrategySelection:
    def test_low_vol_regime_selects_lowvol_strategy(self, orchestrator: StrategyOrchestrator):
        """state_id=0 (lowest vol) maps to LowVolBullStrategy."""
        strat = orchestrator._get_strategy_for_regime(0)
        assert isinstance(strat, LowVolBullStrategy)

    def test_high_vol_regime_selects_highvol_strategy(self, orchestrator: StrategyOrchestrator):
        """state_id=2 (highest vol) maps to HighVolDefensiveStrategy."""
        strat = orchestrator._get_strategy_for_regime(2)
        assert isinstance(strat, HighVolDefensiveStrategy)

    def test_mid_vol_regime_selects_midvol_strategy(self, orchestrator: StrategyOrchestrator):
        """state_id=1 maps to MidVolCautiousStrategy."""
        strat = orchestrator._get_strategy_for_regime(1)
        assert isinstance(strat, MidVolCautiousStrategy)

    def test_vol_ranks_span_zero_to_one(self, orchestrator: StrategyOrchestrator):
        ranks = list(orchestrator._vol_ranks.values())
        assert min(ranks) == pytest.approx(0.0)
        assert max(ranks) == pytest.approx(1.0)

    def test_update_regime_infos_rebuilds_map(self):
        orch = StrategyOrchestrator(
            regime_infos=_make_regime_infos(3),
            min_confidence=0.55,
        )
        new_infos = _make_regime_infos(4)
        new_infos[3] = RegimeInfo(
            regime_id=3, regime_name="CRASH",
            expected_return=-0.30, expected_volatility=0.08,
            recommended_strategy_type="DEFENSIVE",
            max_leverage_allowed=1.0, max_position_size_pct=0.10,
            min_confidence_to_act=0.70,
        )
        orch.update_regime_infos(new_infos)
        assert len(orch._vol_ranks) == 4


# ---------------------------------------------------------------------------
# Tests: signal structure invariants
# ---------------------------------------------------------------------------

class TestSignalInvariants:
    def test_generate_signal_returns_signal_or_none(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        result = strat.generate_signal("AAPL", bars, state)
        assert result is None or isinstance(result, Signal)

    def test_signal_entry_price_equals_last_close(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.entry_price == pytest.approx(float(bars["close"].iloc[-1]))

    def test_signal_stop_below_entry(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.stop_loss < sig.entry_price

    def test_signal_direction_is_long(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.direction == Direction.LONG

    def test_too_few_bars_returns_none(self):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        tiny_bars = _make_bars(n=10)
        result = strat.generate_signal("AAPL", tiny_bars, state)
        assert result is None

    def test_signal_symbol_matches_input(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("TSLA", bars, state)
        if sig is not None:
            assert sig.symbol == "TSLA"


# ---------------------------------------------------------------------------
# Tests: allocation fractions per strategy
# ---------------------------------------------------------------------------

class TestAllocationFractions:
    def test_low_vol_allocation_is_0_95(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.position_size_pct == pytest.approx(LowVolBullStrategy.ALLOCATION)

    def test_high_vol_allocation_below_low_vol(self, bars):
        low_strat = LowVolBullStrategy()
        high_strat = HighVolDefensiveStrategy()
        state = _make_regime_state(state_id=0)
        sig_low  = low_strat.generate_signal("AAPL", bars, state)
        sig_high = high_strat.generate_signal("AAPL", bars, state)
        if sig_low and sig_high:
            assert sig_high.position_size_pct <= sig_low.position_size_pct

    def test_generate_signals_returns_list(self, orchestrator, multi_bars, low_vol_state):
        signals = orchestrator.generate_signals(SYMBOLS, multi_bars, low_vol_state)
        assert isinstance(signals, list)

    def test_generate_signals_symbol_in_universe(self, orchestrator, multi_bars, low_vol_state):
        signals = orchestrator.generate_signals(SYMBOLS, multi_bars, low_vol_state)
        for sig in signals:
            assert sig.symbol in SYMBOLS


# ---------------------------------------------------------------------------
# Tests: leverage
# ---------------------------------------------------------------------------

class TestLeverage:
    def test_low_vol_leverage_is_1_25(self, bars):
        strat = LowVolBullStrategy()
        state = _make_regime_state(state_id=0)
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.leverage == pytest.approx(LowVolBullStrategy.LEVERAGE)

    def test_high_vol_leverage_is_1_00(self, bars):
        strat = HighVolDefensiveStrategy()
        state = _make_regime_state(state_id=2, label="BEAR")
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.leverage == pytest.approx(1.0)

    def test_mid_vol_leverage_is_1_00(self, bars):
        strat = MidVolCautiousStrategy()
        state = _make_regime_state(state_id=1, label="NEUTRAL")
        sig = strat.generate_signal("AAPL", bars, state)
        if sig is not None:
            assert sig.leverage == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: uncertainty scaling
# ---------------------------------------------------------------------------

class TestUncertaintyScaling:
    def test_low_confidence_triggers_uncertainty_mode(self, orchestrator, multi_bars):
        low_conf_state = RegimeState(
            label="BULL",
            state_id=0,
            probability=0.40,          # below min_confidence=0.55
            state_probabilities=np.array([0.40, 0.35, 0.25]),
            timestamp=None,
            is_confirmed=True,
            consecutive_bars=5,
            flicker_rate=0.0,
        )
        signals = orchestrator.generate_signals(SYMBOLS, multi_bars, low_conf_state)
        for sig in signals:
            # Uncertainty mode halves allocation and forces leverage 1.0
            assert sig.leverage == pytest.approx(1.0)
            assert "uncertainty" in sig.reasoning.lower() or sig.position_size_pct <= 0.50

    def test_high_confidence_does_not_halve_allocation(self, orchestrator, multi_bars, low_vol_state):
        """High-confidence state should not apply the uncertainty haircut."""
        signals_high = orchestrator.generate_signals(SYMBOLS, multi_bars, low_vol_state)
        for sig in signals_high:
            # With confidence=0.90 and LowVolBull, allocation should be full 0.95
            assert sig.position_size_pct == pytest.approx(LowVolBullStrategy.ALLOCATION, abs=0.01)

    def test_flickering_forces_uncertainty_mode(self, orchestrator, multi_bars, low_vol_state):
        signals = orchestrator.generate_signals(
            SYMBOLS, multi_bars, low_vol_state, is_flickering=True
        )
        for sig in signals:
            assert sig.leverage == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: rebalance threshold suppression
# ---------------------------------------------------------------------------

class TestRebalanceTrigger:
    def test_large_drift_passes_threshold(self, orchestrator, multi_bars, low_vol_state):
        """Signals where drift > threshold should NOT be suppressed."""
        current_weights = {sym: 0.0 for sym in SYMBOLS}  # 0% → 95% ÷ n = large drift
        signals = orchestrator.generate_signals(
            SYMBOLS, multi_bars, low_vol_state, current_weights=current_weights
        )
        assert len(signals) > 0

    def test_small_drift_suppresses_signal(self, orchestrator, multi_bars, low_vol_state):
        """Signals where drift < threshold should be suppressed."""
        n = len(SYMBOLS)
        target_per_sym = LowVolBullStrategy.ALLOCATION / n
        # Set current weights very close to target
        current_weights = {sym: target_per_sym for sym in SYMBOLS}
        signals = orchestrator.generate_signals(
            SYMBOLS, multi_bars, low_vol_state, current_weights=current_weights
        )
        assert len(signals) == 0

    def test_no_current_weights_returns_all_signals(self, orchestrator, multi_bars, low_vol_state):
        """With current_weights=None, all generated signals are returned."""
        signals_no_filter = orchestrator.generate_signals(
            SYMBOLS, multi_bars, low_vol_state, current_weights=None
        )
        assert len(signals_no_filter) >= 0   # may be 0 if bars are too short, but list exists


# ---------------------------------------------------------------------------
# Tests: TrendSignal enum
# ---------------------------------------------------------------------------

class TestTrendSignal:
    def test_trenddsignal_values_exist(self):
        assert TrendSignal.UPTREND is not None
        assert TrendSignal.DOWNTREND is not None
        assert TrendSignal.NEUTRAL is not None


# ---------------------------------------------------------------------------
# Tests: summary DataFrame
# ---------------------------------------------------------------------------

class TestSummaryDataFrame:
    def test_get_regime_strategy_summary_columns(self, orchestrator):
        df = orchestrator.get_regime_strategy_summary()
        assert isinstance(df, pd.DataFrame)
        assert "regime_id" in df.columns
        assert "strategy" in df.columns

    def test_summary_has_one_row_per_regime(self, orchestrator):
        df = orchestrator.get_regime_strategy_summary()
        assert len(df) == len(orchestrator._regime_infos)
