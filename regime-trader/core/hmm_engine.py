"""
hmm_engine.py — Hidden Markov Model regime detection engine.

Design philosophy
-----------------
The HMM is a **volatility classifier**.  It identifies whether the market is
in a calm, moderate, or turbulent environment.  It does NOT predict direction.
The strategy layer consumes regime labels and maps them to allocation targets.

Critical implementation note — no look-ahead bias
--------------------------------------------------
``model.predict()`` from hmmlearn runs the Viterbi algorithm over the *entire*
observation sequence.  Viterbi is a smoothing algorithm: the label at bar T is
revised using observations from bars T+1 … T_end.  Using Viterbi in a
backtester is look-ahead bias that inflates out-of-sample performance.

This module implements the **forward algorithm** (filtered inference) instead.
The filtered distribution at bar T is:

    P(state_T | obs_1, …, obs_T)

computed using only observations available at T.  This is the correct
inference procedure for real-time / backtesting use.

See ``predict_regime_filtered`` and ``_forward_pass`` for the implementation.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm as hmmlib
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regime label maps keyed by n_states
# Labels are ordered from worst (lowest expected return) to best.
# ---------------------------------------------------------------------------
_LABEL_MAPS: dict[int, list[str]] = {
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
}


# =============================================================================
# Public data types
# =============================================================================

@dataclass
class RegimeInfo:
    """
    Static metadata about a single HMM hidden state.

    Computed once after model fitting and cached.  The strategy layer uses
    ``expected_volatility`` (not the label) to make allocation decisions.
    """
    regime_id: int                    # Raw HMM state index (0-based)
    regime_name: str                  # Human-readable label (e.g. "BEAR")
    expected_return: float            # Annualised expected return estimated from HMM means
    expected_volatility: float        # Annualised expected vol estimated from HMM covariance
    recommended_strategy_type: str    # "DEFENSIVE" | "MODERATE" | "GROWTH" | "AGGRESSIVE"
    max_leverage_allowed: float       # Hard leverage ceiling for this regime
    max_position_size_pct: float      # Max single-position weight (fraction)
    min_confidence_to_act: float      # Minimum posterior P(state) before placing orders


@dataclass
class RegimeState:
    """
    Dynamic snapshot of the current regime at a single point in time.

    Returned by ``HMMEngine.predict``; updated every bar.
    """
    label: str                             # Regime name (e.g. "BEAR")
    state_id: int                          # Raw HMM state index
    probability: float                     # P(state_id | obs_1:T) — filtered posterior
    state_probabilities: np.ndarray        # Full filtered distribution across all states
    timestamp: Optional[pd.Timestamp]      # Bar timestamp (None when timestamp unavailable)
    is_confirmed: bool                     # True after stability_bars consecutive bars
    consecutive_bars: int                  # How many consecutive bars this regime has held
    flicker_rate: float                    # Regime transitions per flicker_window bars
    info: Optional[RegimeInfo] = None      # Full metadata (populated when model is fitted)


# =============================================================================
# HMM Engine
# =============================================================================

class HMMEngine:
    """
    Gaussian HMM for market regime detection using filtered (causal) inference.

    Usage
    -----
    .. code-block:: python

        engine = HMMEngine()
        engine.fit(feature_df)                       # train on historical data
        state = engine.predict(feature_df)           # current regime (live bar)
        regimes = engine.predict_sequence(feature_df)# batch (backtest)
        engine.save(Path("model.pkl"))               # persist to disk
        engine.load(Path("model.pkl"))               # restore

    Parameters
    ----------
    n_candidates : list[int]
        State counts evaluated during BIC model selection (default [3,4,5,6,7]).
    n_init : int
        Random EM restarts per candidate — higher values reduce local-minima risk.
    covariance_type : str
        Covariance structure passed to hmmlearn ("full" recommended).
    min_train_bars : int
        Minimum bars required before fitting (default 504 ≈ 2 years daily).
    stability_bars : int
        Consecutive bars a regime must persist before it is "confirmed".
    flicker_window : int
        Rolling window (bars) for computing the flicker rate.
    flicker_threshold : int
        Max regime changes per ``flicker_window`` before uncertainty mode.
    min_confidence : float
        Minimum filtered posterior to accept a regime label.
    random_state : int
        Seed for reproducible EM initialisation.
    """

    def __init__(
        self,
        n_candidates: list[int] | None = None,
        n_init: int = 10,
        covariance_type: str = "full",
        min_train_bars: int = 504,
        stability_bars: int = 3,
        flicker_window: int = 20,
        flicker_threshold: int = 4,
        min_confidence: float = 0.55,
        random_state: int = 42,
    ) -> None:
        self.n_candidates: list[int] = n_candidates or [3, 4, 5, 6, 7]
        self.n_init = n_init
        self.covariance_type = covariance_type
        self.min_train_bars = min_train_bars
        self.stability_bars = stability_bars
        self.flicker_window = flicker_window
        self.flicker_threshold = flicker_threshold
        self.min_confidence = min_confidence
        self.random_state = random_state

        # Fitted model artefacts
        self._model: Optional[hmmlib.GaussianHMM] = None
        self._scaler: StandardScaler = StandardScaler()
        self._state_to_label: dict[int, str] = {}
        self._regime_infos: dict[int, RegimeInfo] = {}
        self._best_bic: float = np.inf
        self._best_n_states: int = 0
        self._feature_names: list[str] = []
        self._training_date: Optional[str] = None

        # Stability filter state (maintained across predict() calls)
        self._stable_state: Optional[int] = None    # confirmed regime
        self._candidate_state: Optional[int] = None # challenger state
        self._candidate_bars: int = 0

        # Flicker tracking
        self._label_history: list[str] = []         # rolling history of CONFIRMED labels

        # Forward-algorithm cache for incremental live updates
        self._cached_log_alpha: Optional[np.ndarray] = None  # shape (n_states,)
        self._cache_n_obs: int = 0                            # observations processed

    # ==========================================================================
    # Training
    # ==========================================================================

    def fit(self, features: pd.DataFrame) -> None:
        """
        Fit the HMM on the supplied feature DataFrame.

        Steps
        -----
        1. Validate minimum bar count.
        2. Scale features with a new ``StandardScaler`` (fit on this data only).
        3. BIC search over ``n_candidates``: best model is retained.
        4. Map raw states → regime labels (sorted by mean return, ascending).
        5. Build ``RegimeInfo`` metadata for each state.
        6. Reset stability-filter and cache state.

        Parameters
        ----------
        features : pd.DataFrame
            Rows = time steps, columns = pre-z-scored HMM features.
            Must contain at least ``min_train_bars`` rows.

        Raises
        ------
        ValueError
            If fewer than ``min_train_bars`` rows are supplied.
        RuntimeError
            If no candidate model converges.
        """
        n = len(features)
        if n < self.min_train_bars:
            raise ValueError(
                f"Need at least {self.min_train_bars} bars to train; got {n}."
            )

        self._feature_names = list(features.columns)
        X_raw = features.values.astype(float)

        # Fit scaler on training data only
        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X_raw)

        # BIC search
        best_n = self._select_n_states(X)
        best_model = self._fit_model(X, best_n)
        if best_model is None:
            raise RuntimeError("All HMM candidates failed to converge.")

        self._model = best_model
        self._best_n_states = best_n

        # Label states by expected return (ascending)
        self._state_to_label = self._map_states_to_labels()

        # Build RegimeInfo cache
        self._regime_infos = {
            sid: self._build_regime_info(sid)
            for sid in range(self._model.n_components)
        }

        # Reset runtime state
        self._stable_state = None
        self._candidate_state = None
        self._candidate_bars = 0
        self._label_history = []
        self._cached_log_alpha = None
        self._cache_n_obs = 0
        self._training_date = datetime.now().isoformat()

        logger.info(
            "HMM fitted: n_states=%d, BIC=%.2f, labels=%s",
            best_n,
            self._best_bic,
            list(self._state_to_label.values()),
        )

    def save(self, path: Path) -> None:
        """
        Persist the fitted model and all metadata to ``path`` using pickle.

        Parameters
        ----------
        path : Path
        """
        if self._model is None:
            raise RuntimeError("Cannot save: model has not been fitted.")
        payload = {
            "model": self._model,
            "scaler": self._scaler,
            "state_to_label": self._state_to_label,
            "regime_infos": self._regime_infos,
            "best_bic": self._best_bic,
            "best_n_states": self._best_n_states,
            "feature_names": self._feature_names,
            "training_date": self._training_date,
            "config": {
                "n_candidates": self.n_candidates,
                "n_init": self.n_init,
                "covariance_type": self.covariance_type,
                "min_train_bars": self.min_train_bars,
                "stability_bars": self.stability_bars,
                "flicker_window": self.flicker_window,
                "flicker_threshold": self.flicker_threshold,
                "min_confidence": self.min_confidence,
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("HMM model saved to %s", path)

    def load(self, path: Path) -> None:
        """
        Restore a previously saved model from ``path``.

        Parameters
        ----------
        path : Path

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        self._model = payload["model"]
        self._scaler = payload["scaler"]
        self._state_to_label = payload["state_to_label"]
        self._regime_infos = payload.get("regime_infos", {})
        self._best_bic = payload.get("best_bic", np.inf)
        self._best_n_states = payload.get("best_n_states", 0)
        self._feature_names = payload.get("feature_names", [])
        self._training_date = payload.get("training_date")
        # Reset runtime state after load
        self._stable_state = None
        self._candidate_state = None
        self._candidate_bars = 0
        self._label_history = []
        self._cached_log_alpha = None
        self._cache_n_obs = 0
        logger.info(
            "HMM model loaded from %s  (n_states=%d, trained=%s)",
            path,
            self._best_n_states,
            self._training_date,
        )

    def is_fitted(self) -> bool:
        """Return True if the model has been successfully fitted."""
        return self._model is not None

    # ==========================================================================
    # Inference — CAUSAL (forward algorithm only)
    # ==========================================================================

    def predict_regime_filtered(
        self, features: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run the forward algorithm on the full observation sequence and return
        the **filtered** state distribution at every bar.

        The filtered distribution at time T is:

            γ_T[j] = P(state_T = j | obs_1, …, obs_T)

        computed using ONLY observations up to and including T.  Future
        observations play no role — this is strictly causal.

        DO NOT use ``hmmlearn.predict()`` (Viterbi) in backtests: Viterbi
        revises past labels using future data, introducing look-ahead bias.

        Cache behaviour
        ---------------
        After each call the final log-alpha vector is cached.  Subsequent
        single-step calls via ``predict()`` (live trading) can reuse this
        cache for O(1) incremental updates instead of reprocessing the full
        history.

        Parameters
        ----------
        features : pd.DataFrame
            Shape ``(T, n_features)``.  Features must already be z-scored.

        Returns
        -------
        states : np.ndarray, shape (T,)
            argmax of the filtered distribution at each bar.
        probs : np.ndarray, shape (T, n_states)
            Normalised filtered distributions γ_t for each bar.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        self._assert_fitted()
        X = self._scaler.transform(features.values.astype(float))
        states, probs, log_alpha_final = self._forward_pass(X)

        # Cache the last alpha for incremental live-trading updates
        self._cached_log_alpha = log_alpha_final
        self._cache_n_obs = len(X)

        return states, probs

    def predict(self, features: pd.DataFrame) -> RegimeState:
        """
        Predict the regime for the **most recent bar** of ``features``.

        Applies the stability filter and flicker-rate check before returning
        the final ``RegimeState``.  In live trading, pass a rolling window of
        the last ``N`` bars (e.g., the trailing 60 days); in backtesting,
        prefer ``predict_sequence`` for efficiency.

        Parameters
        ----------
        features : pd.DataFrame
            Rolling window of feature data ending at the current bar.

        Returns
        -------
        RegimeState
            Current regime with confidence, stability flags, and metadata.
        """
        self._assert_fitted()
        states, probs = self.predict_regime_filtered(features)

        raw_state = int(states[-1])
        raw_prob = float(probs[-1, raw_state])
        full_probs = probs[-1].copy()

        # Stability filter
        stable_state, is_confirmed = self._apply_stability_filter(raw_state)

        # Use stable state for final label
        label = self._state_to_label.get(stable_state, "UNKNOWN")
        stable_prob = float(probs[-1, stable_state])

        # Flicker check — override confidence if flickering
        flicker = self._compute_flicker_rate()
        if self.is_flickering():
            logger.debug("HMM flicker detected (rate=%.1f). Reducing effective confidence.", flicker)
            stable_prob *= 0.5

        # Update label history for flicker tracking (only confirmed labels)
        if is_confirmed:
            self._update_label_history(label)

        # Log regime changes
        if is_confirmed and len(self._label_history) >= 2:
            if self._label_history[-1] != self._label_history[-2]:
                logger.warning(
                    "Regime change confirmed: %s → %s  (P=%.3f)",
                    self._label_history[-2],
                    label,
                    stable_prob,
                )

        ts = features.index[-1] if hasattr(features.index[-1], "year") else None

        return RegimeState(
            label=label,
            state_id=stable_state,
            probability=stable_prob,
            state_probabilities=full_probs,
            timestamp=ts,
            is_confirmed=is_confirmed,
            consecutive_bars=self._candidate_bars if not is_confirmed else self._count_consecutive(label),
            flicker_rate=flicker,
            info=self._regime_infos.get(stable_state),
        )

    def predict_sequence(self, features: pd.DataFrame) -> pd.Series:
        """
        Decode the full filtered regime sequence for a historical DataFrame.

        Used in backtesting — applies the forward algorithm once over the
        entire window in O(T) time and returns a ``pd.Series`` of regime
        label strings aligned to ``features.index``.

        Stability filter and flicker suppression are NOT applied here (they
        depend on rolling history that may span across folds).  Use the raw
        labels for backtest analytics; the live ``predict`` path applies
        filters.

        Parameters
        ----------
        features : pd.DataFrame

        Returns
        -------
        pd.Series
            Named ``"regime"``, indexed like ``features``, values are label
            strings (e.g. ``"BEAR"``, ``"BULL"``).
        """
        self._assert_fitted()
        states, _ = self.predict_regime_filtered(features)
        labels = [self._state_to_label.get(int(s), "UNKNOWN") for s in states]
        return pd.Series(labels, index=features.index, name="regime")

    def predict_regime_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Return the full filtered posterior distribution for every bar.

        Parameters
        ----------
        features : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Columns = regime labels, rows = ``features.index``,
            values = P(state | obs_1:t).
        """
        self._assert_fitted()
        _, probs = self.predict_regime_filtered(features)
        n_states = self._model.n_components  # type: ignore[union-attr]
        cols = [self._state_to_label.get(i, str(i)) for i in range(n_states)]
        return pd.DataFrame(probs, index=features.index, columns=cols)

    # ==========================================================================
    # Stability & flicker public API
    # ==========================================================================

    def get_regime_stability(self) -> int:
        """
        Return the number of consecutive bars the current confirmed regime has
        held.  Returns 0 if no regime has been confirmed yet.
        """
        return self._count_consecutive(
            self._state_to_label.get(self._stable_state or -1, "")
        )

    def detect_regime_change(self) -> bool:
        """
        Return True only if the current confirmed regime differs from the one
        two bars ago (a freshly confirmed change).
        """
        if len(self._label_history) < 2:
            return False
        return self._label_history[-1] != self._label_history[-2]

    def get_regime_flicker_rate(self) -> float:
        """Return the rolling regime-change count over ``flicker_window`` bars."""
        return self._compute_flicker_rate()

    def is_flickering(self) -> bool:
        """True if the flicker rate exceeds ``flicker_threshold``."""
        return self._compute_flicker_rate() > self.flicker_threshold

    # ==========================================================================
    # Metadata
    # ==========================================================================

    def get_regime_info(self, state_id: int) -> RegimeInfo:
        """
        Return the ``RegimeInfo`` dataclass for a given raw state index.

        Parameters
        ----------
        state_id : int

        Returns
        -------
        RegimeInfo

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        KeyError
            If ``state_id`` is not a valid state.
        """
        self._assert_fitted()
        if state_id not in self._regime_infos:
            raise KeyError(f"state_id {state_id} not found.  Valid: {list(self._regime_infos)}")
        return self._regime_infos[state_id]

    def get_transition_matrix(self) -> pd.DataFrame:
        """
        Return the learned transition matrix as a labelled DataFrame.

        Rows = from-state, columns = to-state.

        Returns
        -------
        pd.DataFrame
        """
        self._assert_fitted()
        n = self._model.n_components  # type: ignore[union-attr]
        labels = [self._state_to_label.get(i, str(i)) for i in range(n)]
        return pd.DataFrame(
            self._model.transmat_,  # type: ignore[union-attr]
            index=labels,
            columns=labels,
        )

    # ==========================================================================
    # Private — BIC model selection
    # ==========================================================================

    def _select_n_states(self, X: np.ndarray) -> int:
        """
        Evaluate each candidate state count, compute BIC, and return the
        winner (lowest BIC).

        Parameters
        ----------
        X : np.ndarray
            Scaled feature array (n_samples, n_features).

        Returns
        -------
        int
            Optimal number of hidden states.

        Raises
        ------
        RuntimeError
            If no candidate converges.
        """
        best_bic = np.inf
        best_n = self.n_candidates[0]
        results: list[tuple[int, float]] = []

        for n in self.n_candidates:
            model = self._fit_model(X, n)
            if model is None:
                logger.warning("n_states=%d: failed to converge, skipping.", n)
                continue
            try:
                ll = model.score(X)
            except Exception as exc:
                logger.warning("n_states=%d: score failed (%s), skipping.", n, exc)
                continue
            bic = self._bic(ll, n, X.shape[0], X.shape[1])
            results.append((n, bic))
            logger.info("  BIC candidate: n_states=%d  BIC=%.2f", n, bic)
            if bic < best_bic:
                best_bic = bic
                best_n = n

        if not results:
            raise RuntimeError("All HMM BIC candidates failed to converge.")

        self._best_bic = best_bic
        logger.info("BIC selected: n_states=%d  BIC=%.2f", best_n, best_bic)
        return best_n

    def _fit_model(
        self, X: np.ndarray, n_states: int
    ) -> Optional[hmmlib.GaussianHMM]:
        """
        Fit a GaussianHMM with ``n_init`` random restarts and return the
        run with the highest log-likelihood.

        Parameters
        ----------
        X : np.ndarray
        n_states : int

        Returns
        -------
        GaussianHMM | None
            Best-fitting model, or None if all restarts fail.
        """
        best_model: Optional[hmmlib.GaussianHMM] = None
        best_ll: float = -np.inf

        for seed_offset in range(self.n_init):
            try:
                model = hmmlib.GaussianHMM(
                    n_components=n_states,
                    covariance_type=self.covariance_type,
                    n_iter=200,
                    tol=1e-4,
                    random_state=self.random_state + seed_offset,
                    verbose=False,
                )
                model.fit(X)
                ll = model.score(X)
                logger.debug(
                    "  n_states=%d  seed=%d  ll=%.2f  converged=%s",
                    n_states,
                    seed_offset,
                    ll,
                    model.monitor_.converged,
                )
                if ll > best_ll:
                    best_ll = ll
                    best_model = model
            except Exception as exc:
                logger.debug("  n_states=%d  seed=%d  failed: %s", n_states, seed_offset, exc)

        return best_model

    # ==========================================================================
    # Private — forward algorithm
    # ==========================================================================

    def _forward_pass(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run the full forward algorithm in log-space over the observation
        sequence X.

        Implementation
        --------------
        We maintain the **normalised** log-alpha vector at each step to
        prevent underflow.  The normalisation constant is discarded (we only
        need the filtered distribution, not the exact likelihood).

        α_t[j] ∝ P(state_t=j | obs_1:t)

        Step 0:
            log α_0[j] = log π_j + log_emission(obs_0, j)

        Step t > 0:
            log α_t[j] = logsumexp_i( log α_{t-1}[i] + log A[i,j] )
                         + log_emission(obs_t, j)

        After computing each α_t, subtract logsumexp(α_t) to normalise.

        Parameters
        ----------
        X : np.ndarray
            Shape (T, n_features).  Must be pre-scaled.

        Returns
        -------
        states : np.ndarray, shape (T,)
        probs  : np.ndarray, shape (T, n_states)
        log_alpha_final : np.ndarray, shape (n_states,)
            Normalised log-alpha at the last time step (used for caching).
        """
        assert self._model is not None
        T = len(X)
        n = self._model.n_components

        log_startprob = np.log(np.clip(self._model.startprob_, 1e-300, None))
        log_transmat = np.log(np.clip(self._model.transmat_, 1e-300, None))  # (n, n)

        # Log emission probabilities: shape (T, n)
        log_emit = self._compute_log_emission(X)

        # Allocate
        log_alpha = np.empty((T, n), dtype=float)

        # --- Step 0 ---
        log_alpha[0] = log_startprob + log_emit[0]
        log_alpha[0] -= logsumexp(log_alpha[0])  # normalise

        # --- Steps 1 … T-1 ---
        for t in range(1, T):
            # log_alpha[t-1] has shape (n,)
            # log_transmat has shape (n, n) where [i,j] = log P(i→j)
            # We need: for each j, logsumexp_i( log_alpha[t-1,i] + log_transmat[i,j] )
            # Broadcasting: log_alpha[t-1, :, None] + log_transmat  → (n, n)
            # logsumexp over axis=0 → shape (n,) = log predicted alpha before emission
            log_predicted = logsumexp(log_alpha[t - 1, :, None] + log_transmat, axis=0)
            log_alpha[t] = log_predicted + log_emit[t]
            # Normalise at every step (prevents underflow in long sequences)
            log_scale = logsumexp(log_alpha[t])
            log_alpha[t] -= log_scale

        # Convert to probabilities
        probs = np.exp(log_alpha)  # already normalised row-wise
        states = np.argmax(probs, axis=1)

        return states, probs, log_alpha[-1].copy()

    def _forward_step(self, obs: np.ndarray) -> np.ndarray:
        """
        Perform a single incremental forward step using the cached log-alpha.

        Used in live trading to update the filtered distribution for a new
        bar without reprocessing the entire history.

        Parameters
        ----------
        obs : np.ndarray
            Shape (n_features,).  Must be pre-scaled.

        Returns
        -------
        np.ndarray
            Updated normalised log-alpha vector, shape (n_states,).

        Raises
        ------
        RuntimeError
            If the cache is empty (``predict_regime_filtered`` must be called
            at least once to initialise the cache).
        """
        assert self._model is not None
        if self._cached_log_alpha is None:
            raise RuntimeError(
                "No cached alpha.  Call predict_regime_filtered first to initialise the cache."
            )
        log_transmat = np.log(np.clip(self._model.transmat_, 1e-300, None))
        log_emit_t = self._compute_log_emission(obs[np.newaxis, :])[0]  # shape (n,)

        log_predicted = logsumexp(
            self._cached_log_alpha[:, None] + log_transmat, axis=0
        )
        log_alpha_t = log_predicted + log_emit_t
        log_alpha_t -= logsumexp(log_alpha_t)

        self._cached_log_alpha = log_alpha_t
        self._cache_n_obs += 1
        return log_alpha_t

    def _compute_log_emission(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the log emission probability of every observation under every
        hidden state using the multivariate Gaussian parameters from the
        fitted model.

        log P(obs_t | state=j) = log N(obs_t ; μ_j, Σ_j)

        Parameters
        ----------
        X : np.ndarray
            Shape (T, n_features).

        Returns
        -------
        np.ndarray
            Shape (T, n_states).
        """
        assert self._model is not None
        T = len(X)
        n = self._model.n_components
        log_emit = np.empty((T, n), dtype=float)

        for j in range(n):
            try:
                rv = multivariate_normal(
                    mean=self._model.means_[j],
                    cov=self._model.covars_[j],
                    allow_singular=True,
                )
                log_emit[:, j] = rv.logpdf(X)
            except Exception as exc:
                logger.debug("log_emission state %d failed: %s", j, exc)
                log_emit[:, j] = -1e300

        return log_emit

    # ==========================================================================
    # Private — stability filter & flicker
    # ==========================================================================

    def _apply_stability_filter(self, raw_state: int) -> tuple[int, bool]:
        """
        Require a state to persist for ``stability_bars`` consecutive bars
        before the reported regime is updated.

        State machine
        -------------
        * If ``raw_state`` matches the current confirmed ``_stable_state``,
          stay confirmed.
        * Otherwise, treat it as a challenger.  If the same challenger
          persists for ``stability_bars`` bars, confirm the change and log
          it as WARNING.

        Parameters
        ----------
        raw_state : int

        Returns
        -------
        (stable_state, is_confirmed) : tuple[int, bool]
        """
        # First ever bar — initialise immediately
        if self._stable_state is None:
            self._stable_state = raw_state
            self._candidate_state = raw_state
            self._candidate_bars = 1
            return raw_state, True

        if raw_state == self._stable_state:
            # Staying in current regime — reset any pending challenger
            self._candidate_state = raw_state
            self._candidate_bars += 1
            return self._stable_state, True

        # New candidate emerging
        if raw_state == self._candidate_state:
            self._candidate_bars += 1
        else:
            # Different challenger — start fresh counter
            self._candidate_state = raw_state
            self._candidate_bars = 1

        if self._candidate_bars >= self.stability_bars:
            # Regime change confirmed
            old_label = self._state_to_label.get(self._stable_state, str(self._stable_state))
            new_label = self._state_to_label.get(raw_state, str(raw_state))
            if raw_state != self._stable_state:
                logger.warning(
                    "Regime change confirmed after %d bars: %s → %s",
                    self._candidate_bars,
                    old_label,
                    new_label,
                )
            self._stable_state = raw_state
            return raw_state, True

        # Transition in progress — report previous confirmed regime
        return self._stable_state, False

    def _compute_flicker_rate(self) -> float:
        """
        Count the number of confirmed label transitions within the last
        ``flicker_window`` history entries.

        Returns
        -------
        float
        """
        history = self._label_history[-self.flicker_window:]
        if len(history) < 2:
            return 0.0
        transitions = sum(1 for i in range(1, len(history)) if history[i] != history[i - 1])
        return float(transitions)

    def _update_label_history(self, label: str) -> None:
        """Append a label to the rolling history (capped at 2× flicker_window)."""
        self._label_history.append(label)
        max_len = self.flicker_window * 2
        if len(self._label_history) > max_len:
            self._label_history = self._label_history[-max_len:]

    def _count_consecutive(self, label: str) -> int:
        """
        Count how many trailing entries in ``_label_history`` match ``label``.
        """
        count = 0
        for lbl in reversed(self._label_history):
            if lbl == label:
                count += 1
            else:
                break
        return count

    # ==========================================================================
    # Private — regime labelling & info
    # ==========================================================================

    def _map_states_to_labels(self) -> dict[int, str]:
        """
        Sort raw HMM states by their mean return (ascending) and assign
        human-readable regime labels.

        The mean return proxy is the first feature dimension (assumed to be
        log_return_1 after z-scoring).

        Returns
        -------
        dict[int, str]
            Raw state index → label string.
        """
        assert self._model is not None
        n = self._model.n_components

        if n not in _LABEL_MAPS:
            raise ValueError(f"No label map for n_states={n}. Valid: {list(_LABEL_MAPS)}")

        labels = _LABEL_MAPS[n]
        # Sort states by mean of first feature (log_return proxy), ascending
        mean_ret = self._model.means_[:, 0]
        sorted_states = np.argsort(mean_ret)  # index 0 = lowest return → "CRASH"

        state_to_label: dict[int, str] = {}
        for rank, state_idx in enumerate(sorted_states):
            state_to_label[int(state_idx)] = labels[rank]

        logger.info(
            "Regime label assignment (by ascending mean return): %s",
            {v: k for k, v in state_to_label.items()},
        )
        return state_to_label

    def _build_regime_info(self, state_id: int) -> RegimeInfo:
        """
        Construct a ``RegimeInfo`` dataclass for the given raw state.

        Expected return and volatility are estimated from the HMM emission
        parameters and annualised assuming the first feature is a daily
        log-return z-score and the diagonal of the covariance matrix
        represents per-feature variance.

        Parameters
        ----------
        state_id : int

        Returns
        -------
        RegimeInfo
        """
        assert self._model is not None
        label = self._state_to_label.get(state_id, "UNKNOWN")

        # Annualised expected return: mean of log_return_1 feature × 252
        # Note: features are z-scored, so the unit is "standard deviations of
        # log_return_1".  We store it as a relative score rather than a true
        # annualised return.
        exp_ret = float(self._model.means_[state_id, 0]) * 252

        # Annualised expected vol: sqrt of variance of log_return_1 × sqrt(252)
        cov = self._model.covars_[state_id]
        if cov.ndim == 2:
            ret_var = float(cov[0, 0])
        else:
            ret_var = float(cov[0])
        exp_vol = float(np.sqrt(max(ret_var, 0.0))) * np.sqrt(252)

        # Map label to strategy metadata
        _DEFENSIVE = ("CRASH", "STRONG_BEAR", "BEAR")
        _MODERATE = ("WEAK_BEAR", "NEUTRAL")
        _GROWTH = ("WEAK_BULL", "BULL")
        _AGGRESSIVE = ("STRONG_BULL", "EUPHORIA")

        if label in _DEFENSIVE:
            strategy = "DEFENSIVE"
            max_lev = 0.5 if label == "CRASH" else 0.75
            max_pos = 0.10 if label == "CRASH" else 0.12
            min_conf = 0.70 if label == "CRASH" else 0.65
        elif label in _MODERATE:
            strategy = "MODERATE"
            max_lev = 1.0
            max_pos = 0.13 if label == "WEAK_BEAR" else 0.15
            min_conf = 0.60 if label == "WEAK_BEAR" else 0.55
        elif label in _GROWTH:
            strategy = "GROWTH"
            max_lev = 1.15
            max_pos = 0.15
            min_conf = 0.55
        elif label in _AGGRESSIVE:
            strategy = "AGGRESSIVE"
            max_lev = 1.25
            max_pos = 0.15
            min_conf = 0.55
        else:
            strategy = "MODERATE"
            max_lev = 1.0
            max_pos = 0.15
            min_conf = 0.55

        return RegimeInfo(
            regime_id=state_id,
            regime_name=label,
            expected_return=exp_ret,
            expected_volatility=exp_vol,
            recommended_strategy_type=strategy,
            max_leverage_allowed=max_lev,
            max_position_size_pct=max_pos,
            min_confidence_to_act=min_conf,
        )

    # ==========================================================================
    # Private — BIC helpers
    # ==========================================================================

    def _bic(
        self,
        log_likelihood: float,
        n_states: int,
        n_samples: int,
        n_features: int,
    ) -> float:
        """
        Compute BIC for a fitted Gaussian HMM.

            BIC = -2 × log_likelihood + n_params × log(n_samples)

        Number of free parameters (full covariance):
            start probs : n_states - 1
            transition  : n_states × (n_states - 1)
            means       : n_states × n_features
            covariances : n_states × n_features × (n_features + 1) / 2

        Parameters
        ----------
        log_likelihood : float
            Total sequence log-likelihood from ``model.score(X)``.
        n_states : int
        n_samples : int
        n_features : int

        Returns
        -------
        float
            Lower is better.
        """
        n_params = self._n_params(n_states, n_features)
        return -2.0 * log_likelihood + n_params * np.log(n_samples)

    def _n_params(self, n_states: int, n_features: int) -> int:
        """
        Count free parameters for a Gaussian HMM with full covariance.

        Parameters
        ----------
        n_states : int
        n_features : int

        Returns
        -------
        int
        """
        start = n_states - 1
        trans = n_states * (n_states - 1)
        means = n_states * n_features
        covars = n_states * n_features * (n_features + 1) // 2
        return start + trans + means + covars

    # ==========================================================================
    # Incremental inference (backtester / live trading)
    # ==========================================================================

    def warmup_forward_cache(self, features: pd.DataFrame) -> None:
        """
        Run the forward algorithm over ``features`` and store the final
        normalised log-alpha vector in the cache.

        Call this once at the end of the IS period before the OOS simulation
        loop.  Subsequent calls to ``step`` will then update the cache
        incrementally in O(n_states²) per bar instead of re-processing the
        entire IS history.

        Parameters
        ----------
        features : pd.DataFrame
            IS feature data (same columns as used during ``fit``).

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        self._assert_fitted()
        X = self._scaler.transform(features.values.astype(float))
        _, _, log_alpha_final = self._forward_pass(X)
        self._cached_log_alpha = log_alpha_final
        self._cache_n_obs = len(X)
        logger.debug("warmup_forward_cache: cache initialised at %d obs.", len(X))

    def step(
        self,
        obs: pd.Series,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> "RegimeState":
        """
        Incremental single-bar prediction using the cached alpha vector.

        Designed for the OOS simulation loop in the walk-forward backtester
        and for live trading.  After ``warmup_forward_cache`` is called once,
        each subsequent ``step`` costs O(n_states²) — no full-sequence
        reprocessing.

        The stability filter and flicker tracking are updated on every call
        so that the returned ``RegimeState.is_confirmed`` reflects the rolling
        history of confirmed labels across all prior ``step`` calls in this fold.

        Parameters
        ----------
        obs : pd.Series
            Single feature row (same columns as used during ``fit``).
        timestamp : pd.Timestamp | None
            Bar timestamp; attached to the returned ``RegimeState``.

        Returns
        -------
        RegimeState

        Raises
        ------
        RuntimeError
            If called before ``fit`` or before ``warmup_forward_cache``.
        """
        self._assert_fitted()
        if self._cached_log_alpha is None:
            raise RuntimeError(
                "Cache is empty.  Call warmup_forward_cache(is_features) "
                "before the first step()."
            )

        # Scale observation using IS-fitted scaler
        obs_scaled = self._scaler.transform(obs.values.reshape(1, -1))[0]

        # Incremental forward step — O(n_states²)
        log_alpha = self._forward_step(obs_scaled)

        # Normalised filtered probabilities
        probs = np.exp(log_alpha)
        prob_sum = probs.sum()
        if prob_sum > 0:
            probs /= prob_sum
        else:
            probs = np.ones(len(probs)) / len(probs)  # uniform fallback

        raw_state = int(np.argmax(probs))

        # Stability filter (maintains internal _stable_state/_candidate_state)
        stable_state, is_confirmed = self._apply_stability_filter(raw_state)
        label = self._state_to_label.get(stable_state, "UNKNOWN")
        stable_prob = float(probs[stable_state])

        # Flicker penalty
        flicker = self._compute_flicker_rate()
        if self.is_flickering():
            stable_prob *= 0.5

        # Update label history only for confirmed transitions
        if is_confirmed:
            self._update_label_history(label)

        # Warn on confirmed regime changes
        if is_confirmed and len(self._label_history) >= 2:
            if self._label_history[-1] != self._label_history[-2]:
                logger.warning(
                    "step(): regime change confirmed: %s -> %s  (P=%.3f)",
                    self._label_history[-2],
                    label,
                    stable_prob,
                )

        return RegimeState(
            label=label,
            state_id=stable_state,
            probability=stable_prob,
            state_probabilities=probs.copy(),
            timestamp=timestamp,
            is_confirmed=is_confirmed,
            consecutive_bars=self._count_consecutive(label),
            flicker_rate=flicker,
            info=self._regime_infos.get(stable_state),
        )

    # ==========================================================================
    # Private — guards
    # ==========================================================================

    def _assert_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError(
                "HMMEngine has not been fitted.  Call fit(features) first."
            )
