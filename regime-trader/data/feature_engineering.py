"""
feature_engineering.py — Technical indicator computation and feature assembly.

All computations are strictly causal: the value at bar T uses only bars
[0 … T].  Rolling z-score standardisation (252-bar window) is applied to
every raw feature before the matrix is returned, so the HMM engine receives
zero-mean, unit-variance inputs with no look-ahead.

Module layout
-------------
Pure functions (lowercase)
    log_returns, realized_vol, vol_ratio, normalized_volume, volume_trend,
    adx, sma_slope, rsi_zscore, dist_from_sma200, roc, normalized_atr,
    rolling_zscore

FeatureEngineer (class)
    build_hmm_features   — assembles the HMM feature matrix from OHLCV
    build_momentum_scores — per-symbol momentum for strategy ranking
    compute_atr, compute_realised_vol, compute_rsi  — convenience wrappers
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import ADXIndicator, SMAIndicator
from ta.volatility import AverageTrueRange

logger = logging.getLogger(__name__)


# =============================================================================
# Pure feature functions
# =============================================================================

def log_returns(close: pd.Series, period: int = 1) -> pd.Series:
    """
    Compute log returns over ``period`` bars.

    Parameters
    ----------
    close : pd.Series
    period : int

    Returns
    -------
    pd.Series
        Named ``log_return_{period}``.
    """
    return np.log(close).diff(period).rename(f"log_return_{period}")


def realized_vol(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """
    Annualised realised volatility: rolling std of daily log returns.

    Parameters
    ----------
    close : pd.Series
    window : int
        Rolling window in bars.
    annualize : bool
        Multiply by sqrt(252) when True.

    Returns
    -------
    pd.Series
        Named ``realized_vol_{window}``.
    """
    lr = log_returns(close, 1)
    vol = lr.rolling(window, min_periods=max(2, window // 2)).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol.rename(f"realized_vol_{window}")


def vol_ratio(close: pd.Series, fast: int = 5, slow: int = 20) -> pd.Series:
    """
    Ratio of fast to slow realised volatility (regime-expansion proxy).

    > 1.0  → volatility expanding (bearish / stress signal)
    < 1.0  → volatility contracting (calm)

    Parameters
    ----------
    close : pd.Series
    fast : int
    slow : int

    Returns
    -------
    pd.Series
        Named ``vol_ratio``.
    """
    lr = log_returns(close, 1)
    fast_vol = lr.rolling(fast, min_periods=2).std()
    slow_vol = lr.rolling(slow, min_periods=slow // 2).std()
    return (fast_vol / slow_vol.replace(0.0, np.nan)).rename("vol_ratio")


def normalized_volume(volume: pd.Series, window: int = 50) -> pd.Series:
    """
    Volume z-score relative to its own rolling mean and std.

    Parameters
    ----------
    volume : pd.Series
    window : int

    Returns
    -------
    pd.Series
        Named ``volume_zscore``.
    """
    mu = volume.rolling(window, min_periods=window // 2).mean()
    sigma = volume.rolling(window, min_periods=window // 2).std()
    return ((volume - mu) / sigma.replace(0.0, np.nan)).rename("volume_zscore")


def volume_trend(
    volume: pd.Series,
    sma_window: int = 10,
    slope_window: int = 10,
) -> pd.Series:
    """
    Normalised slope of the ``sma_window``-bar SMA of volume, estimated by
    OLS over the trailing ``slope_window`` SMA values.

    The slope is divided by the last SMA value so the result is
    scale-independent across assets.

    Parameters
    ----------
    volume : pd.Series
    sma_window : int
    slope_window : int

    Returns
    -------
    pd.Series
        Named ``volume_trend``.
    """
    vol_sma = volume.rolling(sma_window, min_periods=sma_window // 2).mean()
    x = np.arange(slope_window, dtype=float)

    def _norm_slope(window_vals: np.ndarray) -> float:
        if np.isnan(window_vals).any():
            return np.nan
        last = window_vals[-1]
        if last == 0.0:
            return np.nan
        coeffs = np.polyfit(x, window_vals, 1)
        return float(coeffs[0] / last)

    return vol_sma.rolling(slope_window).apply(_norm_slope, raw=True).rename("volume_trend")


def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """
    Average Directional Index (trend strength, 0–100).

    Uses the ``ta`` library implementation which applies Wilder smoothing.

    Parameters
    ----------
    high, low, close : pd.Series
    window : int

    Returns
    -------
    pd.Series
        Named ``adx_{window}``.
    """
    indicator = ADXIndicator(high=high, low=low, close=close, window=window, fillna=False)
    return indicator.adx().rename(f"adx_{window}")


def sma_slope(close: pd.Series, sma_window: int = 50, slope_window: int = 10) -> pd.Series:
    """
    Normalised OLS slope of the ``sma_window``-bar SMA, estimated over the
    trailing ``slope_window`` SMA values.

    Positive → up-trending; negative → down-trending.

    Parameters
    ----------
    close : pd.Series
    sma_window : int
    slope_window : int

    Returns
    -------
    pd.Series
        Named ``sma{sma_window}_slope``.
    """
    sma = close.rolling(sma_window, min_periods=sma_window // 2).mean()
    x = np.arange(slope_window, dtype=float)

    def _norm_slope(window_vals: np.ndarray) -> float:
        if np.isnan(window_vals).any():
            return np.nan
        last = window_vals[-1]
        if last == 0.0:
            return np.nan
        coeffs = np.polyfit(x, window_vals, 1)
        return float(coeffs[0] / last)

    return sma.rolling(slope_window).apply(_norm_slope, raw=True).rename(f"sma{sma_window}_slope")


def rsi_zscore(
    close: pd.Series,
    rsi_window: int = 14,
    zscore_window: int = 252,
) -> pd.Series:
    """
    RSI(14) further standardised by its own rolling z-score.

    The raw RSI (0–100) is already a bounded oscillator; the additional
    z-score rescales it to approximately N(0, 1) for the HMM.

    Parameters
    ----------
    close : pd.Series
    rsi_window : int
    zscore_window : int

    Returns
    -------
    pd.Series
        Named ``rsi{rsi_window}_zscore``.
    """
    raw_rsi = RSIIndicator(close=close, window=rsi_window, fillna=False).rsi()
    return rolling_zscore(raw_rsi, zscore_window).rename(f"rsi{rsi_window}_zscore")


def dist_from_sma200(close: pd.Series, window: int = 200) -> pd.Series:
    """
    Distance of close from its ``window``-bar SMA, expressed as a fraction
    of the SMA.

    Positive → above SMA (bullish); negative → below (bearish).

    Parameters
    ----------
    close : pd.Series
    window : int

    Returns
    -------
    pd.Series
        Named ``dist_sma{window}``.
    """
    sma = close.rolling(window, min_periods=window // 2).mean()
    return ((close - sma) / sma.replace(0.0, np.nan)).rename(f"dist_sma{window}")


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    """
    Rate-of-Change (momentum): (close_t / close_{t-period}) - 1.

    Parameters
    ----------
    close : pd.Series
    period : int

    Returns
    -------
    pd.Series
        Named ``roc_{period}``.
    """
    return close.pct_change(period).rename(f"roc_{period}")


def normalized_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    ATR divided by close price — scale-free volatility measure suitable
    for multi-asset feature matrices.

    Parameters
    ----------
    high, low, close : pd.Series
    window : int

    Returns
    -------
    pd.Series
        Named ``norm_atr``.
    """
    atr_vals = AverageTrueRange(
        high=high, low=low, close=close, window=window, fillna=False
    ).average_true_range()
    return (atr_vals / close.replace(0.0, np.nan)).rename("norm_atr")


def rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    """
    Standardise ``series`` using a trailing ``window``-bar rolling mean and
    std (strictly causal — no future data).

    NaN is returned for bars where the rolling window has fewer than
    ``window // 2`` valid observations.

    Parameters
    ----------
    series : pd.Series
    window : int

    Returns
    -------
    pd.Series
        Same name and index as input.
    """
    min_p = max(2, window // 2)
    mu = series.rolling(window, min_periods=min_p).mean()
    sigma = series.rolling(window, min_periods=min_p).std()
    result = (series - mu) / sigma.replace(0.0, np.nan)
    return result.rename(series.name)


# =============================================================================
# FeatureEngineer — orchestrator class
# =============================================================================

class FeatureEngineer:
    """
    Assembles the HMM feature matrix and per-symbol momentum scores from raw
    OHLCV data.

    All individual feature functions are pure and causal; this class wires
    them together and manages the rolling z-score standardisation window.

    Parameters
    ----------
    vol_window : int
        Rolling window for realised-volatility estimation (default 20).
    atr_window : int
        ATR period (default 14).
    rsi_window : int
        RSI period (default 14).
    momentum_window : int
        Look-back window for price ROC momentum (default 20).
    correlation_window : int
        Rolling window for cross-asset correlation features (default 60).
    zscore_window : int
        Rolling window for the final z-score standardisation (default 252).
    """

    # Ordered feature column names produced by build_hmm_features.
    # Kept as a class constant so callers can validate shape consistency.
    FEATURE_COLUMNS: list[str] = [
        "log_return_1",
        "log_return_5",
        "log_return_20",
        f"realized_vol_20",
        "vol_ratio",
        "volume_zscore",
        "volume_trend",
        "adx_14",
        "sma50_slope",
        "rsi14_zscore",
        "dist_sma200",
        "roc_10",
        "roc_20",
        "norm_atr",
    ]

    def __init__(
        self,
        vol_window: int = 20,
        atr_window: int = 14,
        rsi_window: int = 14,
        momentum_window: int = 20,
        correlation_window: int = 60,
        zscore_window: int = 252,
    ) -> None:
        self.vol_window = vol_window
        self.atr_window = atr_window
        self.rsi_window = rsi_window
        self.momentum_window = momentum_window
        self.correlation_window = correlation_window
        self.zscore_window = zscore_window

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_hmm_features(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Build the feature matrix passed to ``HMMEngine.fit`` / ``predict``.

        Accepts either:
        * A flat OHLCV DataFrame (columns: ``open``, ``high``, ``low``,
          ``close``, ``volume``).
        * A MultiIndex ``(symbol, field)`` DataFrame — columns are
          automatically flattened by averaging across symbols so the HMM
          sees a single market-level feature set.

        All 14 features are z-scored with a ``zscore_window``-bar rolling
        window.  The returned DataFrame has NaN rows (warm-up period) removed.

        Parameters
        ----------
        prices : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Shape ``(T, 14)`` with columns matching ``FEATURE_COLUMNS``.
            Index is the same date/datetime index as ``prices`` after NaN
            rows are dropped.

        Raises
        ------
        KeyError
            If required OHLCV columns cannot be resolved.
        """
        ohlcv = self._resolve_ohlcv(prices)
        close = ohlcv["close"]
        high = ohlcv["high"]
        low = ohlcv["low"]
        volume: Optional[pd.Series] = ohlcv.get("volume")  # type: ignore[assignment]

        raw: dict[str, pd.Series] = {}

        # --- Returns ---
        raw["log_return_1"] = rolling_zscore(log_returns(close, 1), self.zscore_window)
        raw["log_return_5"] = rolling_zscore(log_returns(close, 5), self.zscore_window)
        raw["log_return_20"] = rolling_zscore(log_returns(close, 20), self.zscore_window)

        # --- Volatility ---
        raw["realized_vol_20"] = rolling_zscore(
            realized_vol(close, self.vol_window), self.zscore_window
        )
        raw["vol_ratio"] = rolling_zscore(vol_ratio(close), self.zscore_window)

        # --- Volume ---
        if volume is not None and not volume.isnull().all():
            raw["volume_zscore"] = rolling_zscore(
                normalized_volume(volume), self.zscore_window
            )
            raw["volume_trend"] = rolling_zscore(
                volume_trend(volume), self.zscore_window
            )
        else:
            # Substitute zeros — HMM will learn these carry no signal
            logger.warning("Volume data unavailable; substituting zeros for volume features.")
            raw["volume_zscore"] = pd.Series(0.0, index=close.index)
            raw["volume_trend"] = pd.Series(0.0, index=close.index)

        # --- Trend ---
        raw["adx_14"] = rolling_zscore(
            adx(high, low, close, self.atr_window), self.zscore_window
        )
        raw["sma50_slope"] = rolling_zscore(sma_slope(close), self.zscore_window)

        # --- Mean reversion ---
        # rsi_zscore already applies the rolling z-score internally
        raw["rsi14_zscore"] = rsi_zscore(close, self.rsi_window, self.zscore_window)
        raw["dist_sma200"] = rolling_zscore(dist_from_sma200(close), self.zscore_window)

        # --- Momentum ---
        raw["roc_10"] = rolling_zscore(roc(close, 10), self.zscore_window)
        raw["roc_20"] = rolling_zscore(roc(close, self.momentum_window), self.zscore_window)

        # --- Range ---
        raw["norm_atr"] = rolling_zscore(
            normalized_atr(high, low, close, self.atr_window), self.zscore_window
        )

        df = pd.DataFrame(raw, index=prices.index)
        n_before = len(df)
        df = df.dropna()
        n_dropped = n_before - len(df)
        if n_dropped:
            logger.debug(
                "build_hmm_features: dropped %d warm-up rows (%.1f%% of input).",
                n_dropped,
                100.0 * n_dropped / n_before,
            )
        return df

    def build_momentum_scores(self, closes: pd.DataFrame) -> dict[str, float]:
        """
        Compute a Fama-French-style momentum score for each symbol.

        Score = total return over the past 12 months excluding the most
        recent month (avoids short-term reversal noise).

        Parameters
        ----------
        closes : pd.DataFrame
            Wide close-price DataFrame (columns = symbols, index = date).

        Returns
        -------
        dict[str, float]
            symbol → momentum score (higher = stronger positive momentum).
            Symbols with insufficient history receive score 0.0.
        """
        scores: dict[str, float] = {}
        for sym in closes.columns:
            s = closes[sym].dropna()
            if len(s) < 252:
                scores[sym] = 0.0
                continue
            # 12-month return, skip last 21 trading days (1 month)
            # Fama-French: price[t-252] → price[t-21]
            ret = float(s.iloc[-21] / s.iloc[-252]) - 1.0
            scores[sym] = ret
        return scores

    def compute_atr(
        self, ohlcv: pd.DataFrame, symbol: Optional[str] = None
    ) -> pd.Series:
        """
        Compute the Average True Range for a single-symbol OHLCV DataFrame.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            Must contain ``high``, ``low``, ``close`` columns.
        symbol : str | None
            Used only for log messages.

        Returns
        -------
        pd.Series
            ATR series aligned to ``ohlcv.index``.
        """
        try:
            indicator = AverageTrueRange(
                high=ohlcv["high"],
                low=ohlcv["low"],
                close=ohlcv["close"],
                window=self.atr_window,
                fillna=False,
            )
            return indicator.average_true_range()
        except Exception as exc:
            label = symbol or "unknown"
            logger.error("compute_atr failed for %s: %s", label, exc)
            return pd.Series(np.nan, index=ohlcv.index)

    def compute_realised_vol(self, closes: pd.Series) -> pd.Series:
        """
        Compute annualised realised volatility (rolling std of log returns).

        Parameters
        ----------
        closes : pd.Series

        Returns
        -------
        pd.Series
            Annualised vol, same index as ``closes``.
        """
        return realized_vol(closes, self.vol_window)

    def compute_rsi(self, closes: pd.Series) -> pd.Series:
        """
        Compute RSI(``rsi_window``) for a price series.

        Parameters
        ----------
        closes : pd.Series

        Returns
        -------
        pd.Series
            RSI values in [0, 100].
        """
        return RSIIndicator(close=closes, window=self.rsi_window, fillna=False).rsi()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_ohlcv(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Normalise the input DataFrame to a flat OHLCV format.

        Handles:
        1. Already-flat DataFrame with ``close`` (and optionally other columns).
        2. MultiIndex columns ``(symbol, field)`` — fields are averaged across
           symbols to produce a single market-level OHLCV series.

        Parameters
        ----------
        prices : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Flat DataFrame with at least a ``close`` column.

        Raises
        ------
        KeyError
            If a ``close`` column/level cannot be resolved.
        """
        if isinstance(prices.columns, pd.MultiIndex):
            # Flatten by averaging across the symbol axis
            fields = prices.columns.get_level_values(1).unique()
            flat = {field: prices.xs(field, axis=1, level=1).mean(axis=1) for field in fields}
            return pd.DataFrame(flat, index=prices.index)

        # Already flat — verify minimum required column
        if "close" not in prices.columns:
            # Try case-insensitive match
            lower_map = {c.lower(): c for c in prices.columns}
            if "close" not in lower_map:
                raise KeyError(
                    f"'close' column not found in prices DataFrame. "
                    f"Available columns: {list(prices.columns)}"
                )
            prices = prices.rename(columns={v: k for k, v in lower_map.items()})
        return prices

    def _log_returns(self, closes: pd.Series) -> pd.Series:
        """Compute daily log returns from close prices."""
        return log_returns(closes, 1)

    def _vol_of_vol(self, realised_vol_series: pd.Series) -> pd.Series:
        """
        Compute rolling std of realised vol (vol-of-vol).

        Parameters
        ----------
        realised_vol_series : pd.Series

        Returns
        -------
        pd.Series
        """
        return realised_vol_series.rolling(
            self.vol_window, min_periods=self.vol_window // 2
        ).std().rename("vol_of_vol")

    def _cross_asset_correlation(self, closes: pd.DataFrame) -> pd.Series:
        """
        Compute mean pairwise rolling correlation across all symbols.

        High correlation → market moving together (stress / trending).
        Low correlation → dispersion / stock-picking environment.

        Parameters
        ----------
        closes : pd.DataFrame

        Returns
        -------
        pd.Series
            Mean pairwise correlation over ``correlation_window`` bars.
        """
        log_ret = closes.apply(lambda s: log_returns(s, 1))
        rolling_corr = log_ret.rolling(
            self.correlation_window, min_periods=self.correlation_window // 2
        ).corr()

        n = len(closes.columns)
        if n < 2:
            return pd.Series(np.nan, index=closes.index, name="mean_pairwise_corr")

        # rolling_corr is a MultiIndex series; compute mean of off-diagonal elements
        def _mean_offdiag(block: pd.DataFrame) -> float:
            vals = block.values
            mask = ~np.eye(len(vals), dtype=bool)
            off = vals[mask]
            return float(np.nanmean(off)) if len(off) > 0 else np.nan

        result = (
            rolling_corr
            .unstack()
            .apply(lambda row: _mean_offdiag(row.values.reshape(n, n)), axis=1)
        )
        return result.rename("mean_pairwise_corr")
