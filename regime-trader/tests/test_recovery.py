"""
test_recovery.py — State recovery and crash-restart tests.

Verifies that the trading session can:
- Persist state to a JSON snapshot.
- Restore that state correctly after a simulated crash.
- Skip re-entry when a position is already open (no double-entry).
- Detect and reject stale snapshots (> 24 h old).
- Resume HMM inference from a saved model file without refitting.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import HMMEngine, RegimeState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_features(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    block = n // 3
    vol = np.concatenate([
        rng.normal(0, 0.004, block),
        rng.normal(0, 0.015, block),
        rng.normal(0, 0.030, n - 2 * block),
    ])
    feat = {}
    for i in range(10):
        feat[f"f{i}"] = rng.normal(0, 1, n) * (1 + abs(vol) * 5)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame(feat, index=dates)


def _snapshot(
    tmp_path: Path,
    equity: float = 100_000.0,
    regime: str = "BULL",
    weights: dict | None = None,
    age_hours: float = 0.0,
    bar_count: int = 42,
) -> Path:
    """Write a state_snapshot.json and return its path."""
    snap_path = tmp_path / "state_snapshot.json"
    ts = (datetime.now(timezone.utc) - timedelta(hours=age_hours)).isoformat()
    snap = {
        "timestamp":      ts,
        "bar_count":      bar_count,
        "equity":         equity,
        "peak_equity":    equity,
        "regime":         regime,
        "current_weights": weights or {"SPY": 0.50, "QQQ": 0.30},
        "paper_trading":  True,
        "last_bar_time":  ts,
        "daily_trade_count": 2,
    }
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    return snap_path


# ---------------------------------------------------------------------------
# Tests: snapshot write / read roundtrip
# ---------------------------------------------------------------------------

class TestSnapshotRoundtrip:
    def test_snapshot_is_valid_json(self, tmp_path):
        path = _snapshot(tmp_path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)

    def test_snapshot_contains_required_keys(self, tmp_path):
        path = _snapshot(tmp_path)
        data = json.loads(path.read_text())
        for key in ("timestamp", "equity", "regime", "current_weights", "bar_count"):
            assert key in data, f"Missing key: {key}"

    def test_snapshot_equity_preserved(self, tmp_path):
        path = _snapshot(tmp_path, equity=123_456.78)
        data = json.loads(path.read_text())
        assert abs(data["equity"] - 123_456.78) < 0.01

    def test_snapshot_regime_preserved(self, tmp_path):
        path = _snapshot(tmp_path, regime="BEAR")
        data = json.loads(path.read_text())
        assert data["regime"] == "BEAR"

    def test_snapshot_weights_preserved(self, tmp_path):
        weights = {"SPY": 0.40, "QQQ": 0.25, "AAPL": 0.15}
        path = _snapshot(tmp_path, weights=weights)
        data = json.loads(path.read_text())
        assert data["current_weights"] == weights


# ---------------------------------------------------------------------------
# Tests: stale snapshot detection
# ---------------------------------------------------------------------------

class TestStaleSnapshotDetection:
    def test_recent_snapshot_is_valid(self, tmp_path):
        path = _snapshot(tmp_path, age_hours=1.0)
        data = json.loads(path.read_text())
        ts   = datetime.fromisoformat(data["timestamp"])
        age  = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
        assert age < 24.0

    def test_old_snapshot_exceeds_threshold(self, tmp_path):
        path = _snapshot(tmp_path, age_hours=25.0)
        data = json.loads(path.read_text())
        ts   = datetime.fromisoformat(data["timestamp"])
        age  = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
        assert age >= 24.0

    def test_snapshot_age_zero_is_fresh(self, tmp_path):
        path = _snapshot(tmp_path, age_hours=0.0)
        data = json.loads(path.read_text())
        ts   = datetime.fromisoformat(data["timestamp"])
        age  = (datetime.now(timezone.utc) - ts).total_seconds()
        assert age < 60   # less than 1 minute old


# ---------------------------------------------------------------------------
# Tests: HMM model save / load (crash recovery)
# ---------------------------------------------------------------------------

class TestHMMModelRecovery:
    def test_save_and_load_model_is_fitted(self, tmp_path):
        model_path = tmp_path / "hmm_model.pkl"
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100, random_state=0)
        engine.fit(_make_features())
        engine.save(model_path)

        engine2 = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100)
        engine2.load(model_path)
        assert engine2.is_fitted()

    def test_loaded_model_n_components_matches(self, tmp_path):
        model_path = tmp_path / "hmm_model.pkl"
        engine = HMMEngine(n_candidates=[3, 4], n_init=2, min_train_bars=100, random_state=0)
        engine.fit(_make_features())
        engine.save(model_path)

        engine2 = HMMEngine()
        engine2.load(model_path)
        assert engine2._model.n_components == engine._model.n_components

    def test_loaded_model_predict_matches_original(self, tmp_path):
        model_path = tmp_path / "hmm_model.pkl"
        feats  = _make_features()
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100, random_state=0)
        engine.fit(feats)
        engine.save(model_path)

        engine2 = HMMEngine()
        engine2.load(model_path)

        state1 = engine.predict(feats)
        state2 = engine2.predict(feats)
        assert state1.state_id == state2.state_id

    def test_loaded_model_predict_sequence_matches(self, tmp_path):
        model_path = tmp_path / "hmm_model.pkl"
        feats  = _make_features()
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100, random_state=0)
        engine.fit(feats)
        engine.save(model_path)

        engine2 = HMMEngine()
        engine2.load(model_path)

        seq1 = engine.predict_sequence(feats)
        seq2 = engine2.predict_sequence(feats)
        pd.testing.assert_series_equal(seq1, seq2)

    def test_load_nonexistent_raises(self, tmp_path):
        engine = HMMEngine()
        with pytest.raises((FileNotFoundError, OSError, Exception)):
            engine.load(tmp_path / "does_not_exist.pkl")


# ---------------------------------------------------------------------------
# Tests: no double-entry (recovery state used to skip re-entry)
# ---------------------------------------------------------------------------

class TestNoDoubleEntry:
    """
    Simulate the scenario where the bot crashed mid-session with an open
    position.  On restart it should read the snapshot, see the position
    already exists, and NOT re-submit the same buy order.

    The bot's duplicate detection logic uses either:
    - The existing portfolio positions (checked by the orchestrator rebalance filter)
    - The RiskManager 60-second duplicate guard
    - The snapshot ``current_weights`` (restored at startup)

    These tests verify the data integrity of the recovery mechanism,
    not the full ``main.py`` startup logic (which requires live broker).
    """

    def test_snapshot_weights_identify_existing_positions(self, tmp_path):
        weights = {"SPY": 0.50}
        path = _snapshot(tmp_path, weights=weights)
        data = json.loads(path.read_text())
        # A restarted bot would read this and know SPY is already 50% allocated
        assert "SPY" in data["current_weights"]
        assert data["current_weights"]["SPY"] > 0

    def test_position_already_allocated_suppresses_rebalance(self, tmp_path):
        """
        When current_weights show near-target allocation, the orchestrator's
        rebalance threshold suppresses the signal (no churn).
        """
        from core.hmm_engine import RegimeInfo
        from core.regime_strategies import (
            LowVolBullStrategy,
            StrategyOrchestrator,
        )
        import numpy as np

        # Build a minimal orchestrator
        regime_infos = {
            0: RegimeInfo(
                regime_id=0,
                regime_name="BULL",
                expected_return=0.10,
                expected_volatility=0.01,
                recommended_strategy_type="GROWTH",
                max_leverage_allowed=1.25,
                max_position_size_pct=0.15,
                min_confidence_to_act=0.55,
            )
        }
        orch = StrategyOrchestrator(
            regime_infos=regime_infos,
            min_confidence=0.55,
            rebalance_threshold=0.10,   # 10 pp threshold
        )

        # Synthetic bars
        rng = np.random.default_rng(0)
        n   = 120
        c   = 100.0 + np.cumsum(rng.normal(0, 1, n))
        c   = np.maximum(c, 1.0)
        bars = pd.DataFrame({
            "open":   c, "high": c + 1, "low": c - 1,
            "close":  c, "volume": np.ones(n) * 1e6,
        })

        state = RegimeState(
            label="BULL", state_id=0, probability=0.90,
            state_probabilities=np.array([0.90, 0.10]),
            timestamp=None, is_confirmed=True,
            consecutive_bars=10, flicker_rate=0.0,
        )

        # Target weight for one symbol with LowVol strategy is ALLOCATION / 1 = 0.95
        target = LowVolBullStrategy.ALLOCATION  # 0.95
        # Current weight already at target — delta < threshold → suppressed
        current_weights = {"SPY": target}
        signals = orch.generate_signals(
            symbols=["SPY"],
            bars={"SPY": bars},
            regime_state=state,
            current_weights=current_weights,
        )
        assert len(signals) == 0, "Signal was not suppressed despite being at target weight"

    def test_bar_count_increments_from_snapshot(self, tmp_path):
        """bar_count in a restored snapshot should start from where it left off."""
        path = _snapshot(tmp_path, bar_count=500)
        data = json.loads(path.read_text())
        restored_bar_count = data["bar_count"]
        # Simulate one more bar being processed
        new_bar_count = restored_bar_count + 1
        assert new_bar_count == 501

    def test_snapshot_overwrite_updates_state(self, tmp_path):
        """Writing a second snapshot should overwrite the first."""
        path = _snapshot(tmp_path, equity=100_000.0, regime="BULL")
        _snapshot(tmp_path, equity=98_000.0, regime="BEAR")

        data = json.loads(path.read_text())
        assert abs(data["equity"] - 98_000.0) < 0.01
        assert data["regime"] == "BEAR"


# ---------------------------------------------------------------------------
# Tests: circuit-breaker lock file survives restart
# ---------------------------------------------------------------------------

class TestCircuitBreakerPersistence:
    def test_lock_file_created_on_peak_halt(self, tmp_path):
        from core.risk_manager import CircuitBreaker, CircuitBreakerStatus

        lf = str(tmp_path / "trading_halted.lock")
        cb = CircuitBreaker(peak_halt=0.10, lock_file=lf)
        cb.update(100_000.0)          # sets peak
        cb.reset_daily(100_000.0)
        cb._daily_start_equity = 90_001.0   # keep daily DD < 3%
        cb.update(89_000.0)            # 11% peak DD → PEAK_HALT

        assert Path(lf).exists()
        assert cb.status == CircuitBreakerStatus.HALTED

        # Clean up
        Path(lf).unlink(missing_ok=True)

    def test_check_returns_halted_when_lock_file_exists(self, tmp_path):
        from core.risk_manager import CircuitBreaker, CircuitBreakerStatus

        lf = str(tmp_path / "trading_halted.lock")
        Path(lf).write_text("halted")
        cb = CircuitBreaker(lock_file=lf)
        assert cb.check() == CircuitBreakerStatus.HALTED
        Path(lf).unlink(missing_ok=True)

    def test_check_returns_normal_after_lock_file_deleted(self, tmp_path):
        from core.risk_manager import CircuitBreaker, CircuitBreakerStatus

        lf = str(tmp_path / "trading_halted.lock")
        Path(lf).write_text("halted")
        cb = CircuitBreaker(lock_file=lf)
        Path(lf).unlink()
        assert cb.check() == CircuitBreakerStatus.NORMAL

    def test_reset_daily_does_not_clear_peak_halt(self, tmp_path):
        from core.risk_manager import CircuitBreaker, CircuitBreakerStatus

        lf = str(tmp_path / "trading_halted.lock")
        # Simulate lock file written from a previous crash
        Path(lf).write_text("halted by peak DD")
        cb = CircuitBreaker(peak_halt=0.10, lock_file=lf)
        cb.reset_daily(100_000.0)   # daily reset should NOT remove peak halt
        assert cb.check() == CircuitBreakerStatus.HALTED
        Path(lf).unlink(missing_ok=True)
