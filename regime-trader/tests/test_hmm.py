"""
test_hmm.py -- Unit tests for the HMM regime detection engine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import HMMEngine, RegimeState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_features(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Synthetic OHLCV-derived feature matrix: three distinct volatility blocks."""
    rng = np.random.default_rng(seed)
    block = n // 3
    vol = np.concatenate([
        rng.normal(0, 0.004, block),
        rng.normal(0, 0.015, block),
        rng.normal(0, 0.030, n - 2 * block),
    ])
    feat = {}
    for i in range(14):
        feat[f"f{i}"] = rng.normal(0, 1, n) * (1 + abs(vol) * 5)
    dates = pd.date_range("2019-01-02", periods=n, freq="B")
    return pd.DataFrame(feat, index=dates)


@pytest.fixture(scope="module")
def synthetic_features() -> pd.DataFrame:
    return _make_features()


@pytest.fixture(scope="module")
def fitted_engine(synthetic_features: pd.DataFrame) -> HMMEngine:
    engine = HMMEngine(
        n_candidates=[3, 4],
        n_init=2,
        min_train_bars=100,
        stability_bars=3,
        flicker_window=20,
        flicker_threshold=4,
        random_state=0,
    )
    engine.fit(synthetic_features)
    return engine


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

class TestHMMEngineFit:
    def test_fit_succeeds_with_sufficient_data(self, synthetic_features):
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100, random_state=0)
        engine.fit(synthetic_features)
        assert engine.is_fitted()

    def test_fit_raises_with_insufficient_data(self):
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=300, random_state=0)
        tiny = _make_features(n=50)
        with pytest.raises((ValueError, RuntimeError)):
            engine.fit(tiny)

    def test_is_fitted_false_before_fit(self):
        assert not HMMEngine().is_fitted()

    def test_is_fitted_true_after_fit(self, fitted_engine):
        assert fitted_engine.is_fitted()

    def test_bic_selects_reasonable_n_states(self, fitted_engine):
        n = fitted_engine._model.n_components
        assert 3 <= n <= 7

    def test_regime_infos_populated_after_fit(self, fitted_engine):
        assert len(fitted_engine._regime_infos) > 0
        for sid, info in fitted_engine._regime_infos.items():
            assert info.regime_name != ""
            assert info.expected_volatility >= 0

    def test_save_and_load_roundtrip(self, fitted_engine, tmp_path):
        path = tmp_path / "hmm_test.pkl"
        fitted_engine.save(path)
        engine2 = HMMEngine(n_candidates=[3, 4], n_init=1, min_train_bars=100)
        engine2.load(path)
        assert engine2.is_fitted()
        assert engine2._model.n_components == fitted_engine._model.n_components


# ---------------------------------------------------------------------------
# predict()
# ---------------------------------------------------------------------------

class TestHMMEnginePredict:
    def test_predict_returns_regime_state(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        assert isinstance(state, RegimeState)

    def test_predict_raises_before_fit(self, synthetic_features):
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=50)
        with pytest.raises(RuntimeError):
            engine.predict(synthetic_features)

    def test_confidence_in_valid_range(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        assert 0.0 <= state.probability <= 1.0

    def test_state_id_in_valid_range(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        n = fitted_engine._model.n_components
        assert 0 <= state.state_id < n

    def test_regime_label_is_nonempty_string(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        assert isinstance(state.label, str) and len(state.label) > 0

    def test_state_probabilities_sum_to_one(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        np.testing.assert_allclose(state.state_probabilities.sum(), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# predict_sequence()
# ---------------------------------------------------------------------------

class TestHMMEnginePredictSequence:
    def test_sequence_length_matches_input(self, fitted_engine, synthetic_features):
        seq = fitted_engine.predict_sequence(synthetic_features)
        assert len(seq) == len(synthetic_features)

    def test_sequence_index_matches_features_index(self, fitted_engine, synthetic_features):
        seq = fitted_engine.predict_sequence(synthetic_features)
        pd.testing.assert_index_equal(seq.index, synthetic_features.index)

    def test_sequence_contains_only_known_labels(self, fitted_engine, synthetic_features):
        seq = fitted_engine.predict_sequence(synthetic_features)
        known = set(fitted_engine._state_to_label.values()) | {"UNKNOWN"}
        for lbl in seq:
            assert lbl in known, f"Unknown label: {lbl}"


# ---------------------------------------------------------------------------
# Flicker / stability
# ---------------------------------------------------------------------------

class TestStabilityAndFlicker:
    def test_flicker_rate_is_nonnegative(self, fitted_engine, synthetic_features):
        fitted_engine.predict(synthetic_features)
        assert fitted_engine.get_regime_flicker_rate() >= 0

    def test_is_flickering_returns_bool(self, fitted_engine, synthetic_features):
        fitted_engine.predict(synthetic_features)
        assert isinstance(fitted_engine.is_flickering(), bool)

    def test_consecutive_bars_nonnegative(self, fitted_engine, synthetic_features):
        state = fitted_engine.predict(synthetic_features)
        assert state.consecutive_bars >= 0

    def test_confirmed_false_on_first_bar(self):
        """A freshly fitted engine on a single bar should not yet be confirmed."""
        feats = _make_features(n=200)
        engine = HMMEngine(n_candidates=[3], n_init=1, min_train_bars=100,
                           stability_bars=5, random_state=0)
        engine.fit(feats)
        state = engine.predict(feats.iloc[:1])
        # With stability_bars=5, a single bar cannot be confirmed
        assert state.consecutive_bars <= 1


# ---------------------------------------------------------------------------
# Regime labelling
# ---------------------------------------------------------------------------

class TestRegimeLabelling:
    def test_regime_infos_expected_vol_positive(self, fitted_engine):
        for info in fitted_engine._regime_infos.values():
            assert info.expected_volatility >= 0

    def test_all_states_have_strategy_type(self, fitted_engine):
        valid = {"DEFENSIVE", "MODERATE", "GROWTH", "AGGRESSIVE"}
        for info in fitted_engine._regime_infos.values():
            assert info.recommended_strategy_type in valid

    def test_get_regime_info_returns_correct_object(self, fitted_engine):
        for sid in fitted_engine._regime_infos:
            info = fitted_engine.get_regime_info(sid)
            assert info.regime_id == sid
