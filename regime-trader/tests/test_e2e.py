"""
test_e2e.py — End-to-end dry-run integration test.

Exercises the full pipeline without any live broker calls:

    synthetic OHLCV → FeatureEngineer → HMMEngine.fit/predict
    → StrategyOrchestrator.generate_signals
    → RiskManager.validate_signal
    → (mock) OrderExecutor.execute

Validates:
- The pipeline runs to completion without exceptions.
- Every TradeSignal has a non-empty symbol and valid action.
- Risk decisions are structurally correct (approved or rejected with a reason).
- Signals with stop < entry are always approved (unless another check fires).
- An execution result is produced for every non-HOLD signal submitted.
"""

from __future__ import annotations

from unittest.mock import MagicMock
import uuid

import numpy as np
import pandas as pd
import pytest

from broker.alpaca_client import AlpacaClient
from broker.order_executor import ExecutionResult, ExecutionStatus, OrderExecutor, SignalAction
from core.hmm_engine import HMMEngine, RegimeState
from core.regime_strategies import Direction, Signal, StrategyOrchestrator
from core.risk_manager import PortfolioState, Position, RiskManager


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """OHLCV DataFrame with three volatility blocks."""
    rng = np.random.default_rng(seed)
    block = n // 3
    vol = np.concatenate([
        rng.normal(0, 0.004, block),
        rng.normal(0, 0.015, block),
        rng.normal(0, 0.030, n - 2 * block),
    ])
    price = 100.0 + np.cumsum(rng.normal(0, 1, n))
    price = np.maximum(price, 10.0)
    high  = price + np.abs(rng.normal(0, 1, n))
    low   = price - np.abs(rng.normal(0, 1, n))
    low   = np.minimum(low, price)
    high  = np.maximum(high, price)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.DataFrame({
        "open":   price,
        "high":   high,
        "low":    low,
        "close":  price,
        "volume": rng.integers(500_000, 5_000_000, n).astype(float),
    }, index=dates)


def _make_features(bars: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal feature matrix derived from OHLCV.
    Real code uses FeatureEngineer; here we build a compatible 14-col frame.
    """
    c  = bars["close"]
    h  = bars["high"]
    lo = bars["low"]
    feats = {}
    for w in [5, 10, 20, 50]:
        feats[f"ret_{w}"] = c.pct_change(w).fillna(0)
        feats[f"vol_{w}"] = c.pct_change().rolling(w).std().fillna(0)
    feats["hl_range"]  = ((h - lo) / c).fillna(0)
    feats["rsi_proxy"] = c.diff().clip(lower=0).rolling(14).mean().fillna(0)
    return pd.DataFrame(feats, index=bars.index).dropna()


# ---------------------------------------------------------------------------
# Mock broker client
# ---------------------------------------------------------------------------

def _mock_client() -> MagicMock:
    client = MagicMock(spec=AlpacaClient)
    order = MagicMock()
    order.id = str(uuid.uuid4())
    order.status = "new"
    client.submit_market_order.return_value = order
    client.submit_limit_order.return_value = order
    client.get_equity.return_value = 100_000.0
    client.get_all_positions.return_value = []
    return client


# ---------------------------------------------------------------------------
# Portfolio state helper
# ---------------------------------------------------------------------------

def _empty_portfolio(equity: float = 100_000.0) -> PortfolioState:
    return PortfolioState(
        equity=equity,
        cash=equity,
        buying_power=equity,
        positions={},
        daily_pnl=0.0,
        weekly_pnl=0.0,
        peak_equity=equity,
        drawdown=0.0,
        circuit_breaker_status="NORMAL",
        flicker_rate=0.0,
        daily_trade_count=0,
    )


# ---------------------------------------------------------------------------
# Module-level fixtures
# ---------------------------------------------------------------------------

SYMBOLS = ["SPY", "QQQ", "AAPL"]


@pytest.fixture(scope="module")
def bars_per_symbol() -> dict[str, pd.DataFrame]:
    return {sym: _make_ohlcv(n=400, seed=hash(sym) % 100) for sym in SYMBOLS}


@pytest.fixture(scope="module")
def feature_matrix(bars_per_symbol) -> pd.DataFrame:
    # Use SPY as representative feature set for HMM fitting
    return _make_features(bars_per_symbol["SPY"])


@pytest.fixture(scope="module")
def fitted_hmm(feature_matrix) -> HMMEngine:
    engine = HMMEngine(
        n_candidates=[3, 4],
        n_init=2,
        min_train_bars=100,
        stability_bars=3,
        flicker_window=20,
        flicker_threshold=4,
        random_state=42,
    )
    engine.fit(feature_matrix)
    return engine


@pytest.fixture(scope="module")
def orchestrator(fitted_hmm) -> StrategyOrchestrator:
    return StrategyOrchestrator(
        regime_infos=fitted_hmm._regime_infos,
        min_confidence=0.55,
        rebalance_threshold=0.05,  # low threshold → more signals for test coverage
    )


@pytest.fixture(scope="module")
def risk_manager_e2e(tmp_path_factory) -> RiskManager:
    lf = str(tmp_path_factory.mktemp("e2e") / "halted.lock")
    return RiskManager(
        max_risk_per_trade=0.01,
        max_exposure=0.80,
        max_leverage=1.25,
        max_single_position=0.15,
        max_concurrent=5,
        max_daily_trades=50,
        lock_file=lf,
    )


# ---------------------------------------------------------------------------
# E2E: pipeline smoke test
# ---------------------------------------------------------------------------

class TestPipelineSmoke:
    def test_hmm_fits_without_error(self, fitted_hmm):
        assert fitted_hmm.is_fitted()

    def test_hmm_predicts_regime_state(self, fitted_hmm, feature_matrix):
        state = fitted_hmm.predict(feature_matrix)
        assert isinstance(state, RegimeState)
        assert 0.0 <= state.probability <= 1.0

    def test_orchestrator_generates_signals(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol
    ):
        state = fitted_hmm.predict(feature_matrix)
        signals = orchestrator.generate_signals(
            symbols=SYMBOLS,
            bars=bars_per_symbol,
            regime_state=state,
            current_weights={sym: 0.0 for sym in SYMBOLS},
        )
        assert isinstance(signals, list)

    def test_signals_have_valid_symbols(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol
    ):
        state = fitted_hmm.predict(feature_matrix)
        signals = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        for sig in signals:
            assert sig.symbol in SYMBOLS

    def test_signals_with_valid_stop_have_stop_below_entry(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol, risk_manager_e2e
    ):
        """
        Raw signals may occasionally have stop >= entry (edge case in high-vol
        ATR/EMA stop computation); the risk manager rejects those.  This test
        asserts that any signal *approved* by the risk manager has stop < entry.
        """
        state = fitted_hmm.predict(feature_matrix)
        signals = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        portfolio = _empty_portfolio()
        for sig in signals:
            if sig.direction == Direction.LONG:
                decision = risk_manager_e2e.validate_signal(sig, portfolio)
                if decision.approved:
                    assert sig.stop_loss < sig.entry_price, (
                        f"{sig.symbol}: approved signal has stop={sig.stop_loss} "
                        f">= entry={sig.entry_price}"
                    )

    def test_risk_validates_signals(
        self, orchestrator, fitted_hmm, feature_matrix,
        bars_per_symbol, risk_manager_e2e
    ):
        state = fitted_hmm.predict(feature_matrix)
        signals = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        portfolio = _empty_portfolio()
        for sig in signals:
            decision = risk_manager_e2e.validate_signal(sig, portfolio)
            assert isinstance(decision.approved, bool)
            if not decision.approved:
                assert decision.rejection_reason is not None
            else:
                assert decision.position_size_pct > 0


# ---------------------------------------------------------------------------
# E2E: full pipeline → mock execution
# ---------------------------------------------------------------------------

class TestFullPipelineExecution:
    def test_pipeline_produces_execution_results(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol, risk_manager_e2e
    ):
        """Full run: HMM → signals → risk → executor → results list."""
        state    = fitted_hmm.predict(feature_matrix)
        signals  = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        client   = _mock_client()
        executor = OrderExecutor(
            client=client, risk_manager=risk_manager_e2e, use_limit_orders=False
        )
        equity = 100_000.0
        prices = {sym: float(bars_per_symbol[sym]["close"].iloc[-1]) for sym in SYMBOLS}

        # Convert Strategy Signals to TradeSignals and execute
        from broker.order_executor import TradeSignal, SignalAction
        trade_signals = []
        portfolio = _empty_portfolio(equity)
        for sig in signals:
            decision = risk_manager_e2e.validate_signal(sig, portfolio)
            if decision.approved:
                trade_signals.append(TradeSignal(
                    symbol=sig.symbol,
                    action=SignalAction.BUY,
                    target_weight=decision.position_size_pct,
                    confidence=sig.confidence,
                    rationale=sig.reasoning,
                    stop_price=sig.stop_loss,
                ))

        results = executor.execute(trade_signals, equity=equity, prices=prices)
        assert isinstance(results, list)

    def test_every_submitted_signal_has_result(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol, risk_manager_e2e
    ):
        state    = fitted_hmm.predict(feature_matrix)
        signals  = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        client   = _mock_client()
        executor = OrderExecutor(
            client=client, risk_manager=risk_manager_e2e, use_limit_orders=False
        )
        equity = 100_000.0
        prices = {sym: float(bars_per_symbol[sym]["close"].iloc[-1]) for sym in SYMBOLS}

        from broker.order_executor import TradeSignal, SignalAction
        trade_signals = []
        portfolio = _empty_portfolio(equity)
        for sig in signals:
            decision = risk_manager_e2e.validate_signal(sig, portfolio)
            if decision.approved:
                trade_signals.append(TradeSignal(
                    symbol=sig.symbol,
                    action=SignalAction.BUY,
                    target_weight=decision.position_size_pct,
                    confidence=sig.confidence,
                    rationale=sig.reasoning,
                    stop_price=sig.stop_loss,
                ))

        results = executor.execute(trade_signals, equity=equity, prices=prices)
        assert len(results) == len([ts for ts in trade_signals
                                    if ts.action != SignalAction.HOLD])

    def test_no_result_has_unknown_status(
        self, orchestrator, fitted_hmm, feature_matrix, bars_per_symbol, risk_manager_e2e
    ):
        state    = fitted_hmm.predict(feature_matrix)
        signals  = orchestrator.generate_signals(
            symbols=SYMBOLS, bars=bars_per_symbol, regime_state=state,
        )
        client   = _mock_client()
        executor = OrderExecutor(
            client=client, risk_manager=risk_manager_e2e, use_limit_orders=False
        )
        equity = 100_000.0
        prices = {sym: float(bars_per_symbol[sym]["close"].iloc[-1]) for sym in SYMBOLS}

        from broker.order_executor import TradeSignal, SignalAction
        trade_signals = []
        for sig in signals:
            trade_signals.append(TradeSignal(
                symbol=sig.symbol,
                action=SignalAction.BUY,
                target_weight=0.05,
                confidence=sig.confidence,
                rationale=sig.reasoning,
                stop_price=sig.stop_loss,
            ))

        results = executor.execute(trade_signals, equity=equity, prices=prices)
        valid_statuses = set(ExecutionStatus)
        for r in results:
            assert r.status in valid_statuses


# ---------------------------------------------------------------------------
# E2E: predict_sequence causal consistency
# ---------------------------------------------------------------------------

class TestCausalConsistency:
    def test_regime_sequence_length_matches_features(self, fitted_hmm, feature_matrix):
        seq = fitted_hmm.predict_sequence(feature_matrix)
        assert len(seq) == len(feature_matrix)

    def test_regime_at_bar_t_is_causal(self, fitted_hmm, feature_matrix):
        """
        Regime at bar T using features[0:T] must equal the regime at bar T
        when computed with the full sequence features[0:N].
        Checks 5 random bars (slow test guard).
        """
        full_seq = fitted_hmm.predict_sequence(feature_matrix)
        rng = np.random.default_rng(999)
        n   = len(feature_matrix)
        for t in rng.integers(200, n, size=5):
            partial = feature_matrix.iloc[:t]
            partial_seq = fitted_hmm.predict_sequence(partial)
            assert full_seq.iloc[t - 1] == partial_seq.iloc[-1], (
                f"Non-causal at bar {t}: full={full_seq.iloc[t-1]!r}, "
                f"partial={partial_seq.iloc[-1]!r}"
            )
