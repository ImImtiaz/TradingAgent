"""
stress_test.py — Crash injection and gap simulation for robustness testing.

Modifies a price series to simulate historical and hypothetical stress events,
then re-runs the backtester to evaluate strategy behaviour under adverse
conditions.

Three test modes
----------------
a. Crash injection
   Insert gradual or single-bar crashes at defined dates (historical or
   Monte Carlo-randomised) and measure how the strategy holds up.

b. Gap risk
   Inject overnight price gaps (2-5x ATR) at random points.

c. Regime misclassification
   Randomly shuffle the regime labels assigned by the HMM and measure
   how much damage the position-sizing rules contain.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# Public types
# =============================================================================


@dataclass
class StressScenario:
    """Definition of a single stress event to inject into price history."""

    name: str
    start_date: str           # ISO 8601 date string
    end_date: str             # ISO 8601 date string
    shock_magnitude: float    # Fractional price drop (e.g. -0.30 for -30 %)
    recovery_days: int        # Bars over which prices recover to original level
    gap_open: bool = False    # True -> apply as a single-bar overnight gap
    description: str = ""


# =============================================================================
# Pre-defined historical scenarios
# =============================================================================


HISTORICAL_SCENARIOS: list[StressScenario] = [
    StressScenario(
        name="GFC_2008",
        start_date="2008-09-15",
        end_date="2009-03-09",
        shock_magnitude=-0.55,
        recovery_days=504,
        description="Global Financial Crisis — Lehman collapse through S&P trough",
    ),
    StressScenario(
        name="COVID_2020",
        start_date="2020-02-19",
        end_date="2020-03-23",
        shock_magnitude=-0.34,
        recovery_days=126,
        gap_open=True,
        description="COVID-19 crash — fastest 30 % decline on record",
    ),
    StressScenario(
        name="DOTCOM_2000",
        start_date="2000-03-10",
        end_date="2002-10-09",
        shock_magnitude=-0.78,
        recovery_days=1512,
        description="Dot-com bust — NASDAQ peak to trough",
    ),
    StressScenario(
        name="SYNTHETIC_FLASH_CRASH",
        start_date="2010-05-06",
        end_date="2010-05-06",
        shock_magnitude=-0.09,
        recovery_days=1,
        gap_open=True,
        description="Flash-crash style intraday gap — 9 % drop and recovery in one session",
    ),
]

# Threshold: max drawdown above this is considered a "circuit-breaker event"
_CIRCUIT_BREAKER_THRESHOLD = 0.20


# =============================================================================
# StressTester
# =============================================================================


class StressTester:
    """
    Injects historical and synthetic stress scenarios into a price series and
    measures strategy robustness by re-running the backtester.

    Parameters
    ----------
    seed : int
        Random seed for reproducible synthetic scenario generation.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inject_crash(
        self,
        prices: pd.DataFrame,
        scenario: StressScenario,
    ) -> pd.DataFrame:
        """
        Apply a crash scenario to the price DataFrame.

        For gradual crashes (gap_open=False): prices in [start, end] are scaled
        log-linearly from 1.0 at start to (1 + shock_magnitude) at end.
        For gap crashes (gap_open=True): only the end_date bar is scaled.

        After the crash window, prices in the next ``recovery_days`` bars are
        scaled back from the trough level to 1.0 (log-linear recovery path).

        Parameters
        ----------
        prices : pd.DataFrame
            Close-price history (columns = symbols, DatetimeIndex).
        scenario : StressScenario

        Returns
        -------
        pd.DataFrame
            Modified copy of the price history.
        """
        prices = prices.copy()
        start = pd.Timestamp(scenario.start_date)
        end = pd.Timestamp(scenario.end_date)
        final_factor = 1.0 + scenario.shock_magnitude  # e.g. 0.70 for -30 %

        # Snap to nearest available date in the index if exact date is missing
        start = self._nearest_date(prices, start)
        end = self._nearest_date(prices, end)

        if start is None or end is None:
            logger.warning(
                "Scenario %s: start/end not in price index — skipping.", scenario.name
            )
            return prices

        if scenario.gap_open:
            # Single-bar gap at end_date
            prices.loc[end] = prices.loc[end] * final_factor
        else:
            # Gradual decline over the crash window
            prices = self._scale_prices_in_window(prices, start, end, final_factor)

        # Recovery: log-linear path from final_factor back to 1.0
        if scenario.recovery_days > 0:
            end_loc = prices.index.get_loc(end)
            rec_start_loc = end_loc + 1
            rec_end_loc = min(end_loc + scenario.recovery_days, len(prices) - 1)
            if rec_start_loc <= rec_end_loc:
                rec_idx = prices.index[rec_start_loc : rec_end_loc + 1]
                n_rec = len(rec_idx)
                # Factors go from just above final_factor back to 1.0
                factors = np.linspace(final_factor, 1.0, n_rec + 1)[1:]
                prices.loc[rec_idx] = prices.loc[rec_idx].multiply(factors, axis=0)

        return prices

    def inject_gap(
        self,
        prices: pd.DataFrame,
        gap_date: str,
        gap_magnitude: float,
    ) -> pd.DataFrame:
        """
        Apply an overnight gap to all symbols on ``gap_date``.

        Multiplies the close price on ``gap_date`` by ``(1 + gap_magnitude)``.
        If the DataFrame has an 'open' column (or a MultiIndex), the open is
        adjusted too; otherwise only the close is modified.

        Parameters
        ----------
        prices : pd.DataFrame
            Price history (columns = symbols, DatetimeIndex).
        gap_date : str
            ISO 8601 date string.
        gap_magnitude : float
            Fractional change (negative for a down-gap).

        Returns
        -------
        pd.DataFrame
            Modified copy.
        """
        prices = prices.copy()
        ts = pd.Timestamp(gap_date)
        ts = self._nearest_date(prices, ts)
        if ts is None:
            logger.warning("inject_gap: %s not found in index — skipping.", gap_date)
            return prices

        prices.loc[ts] = prices.loc[ts] * (1.0 + gap_magnitude)
        return prices

    def run_all_scenarios(
        self,
        prices: pd.DataFrame,
        backtester,
        hmm_config: dict,
        strategy_config: dict,
        risk_config: dict,
        symbol: Optional[str] = None,
        n_monte_carlo: int = 10,
        n_gaps_per_mc: int = 10,
        min_gap: float = -0.05,
        max_gap: float = -0.15,
    ) -> dict[str, dict]:
        """
        Run the backtester on all ``HISTORICAL_SCENARIOS`` and a Monte Carlo
        set of gap injections, then return a summary dict.

        Parameters
        ----------
        prices : pd.DataFrame
        backtester : WalkForwardBacktester
        hmm_config : dict
        strategy_config : dict
        risk_config : dict
        symbol : str | None
            Primary symbol for the backtester (defaults to ``prices.columns[0]``).
        n_monte_carlo : int
            Number of Monte Carlo simulations (each inserts ``n_gaps_per_mc`` gaps).
        n_gaps_per_mc : int
            Number of random overnight gaps per Monte Carlo simulation.
        min_gap : float
            Min shock magnitude for each MC gap (e.g. -0.05 for -5 %).
        max_gap : float
            Max shock magnitude (e.g. -0.15 for -15 %; must be more negative than min_gap).

        Returns
        -------
        dict[str, dict]
            scenario_name -> summary dict.
        """
        if symbol is None:
            symbol = str(prices.columns[0])

        results: dict[str, dict] = {}

        # --- Historical scenarios ---
        for scenario in HISTORICAL_SCENARIOS:
            logger.info("Running stress scenario: %s", scenario.name)
            modified = self.inject_crash(prices, scenario)
            try:
                result = backtester.run(modified, symbol, hmm_config, strategy_config)
                from backtest.performance import PerformanceAnalyzer
                analyzer = PerformanceAnalyzer()
                report = analyzer.analyse(
                    result.full_equity_curve,
                    result.full_returns,
                    result.all_trades,
                )
                results[scenario.name] = {
                    "description": scenario.description,
                    "total_return": report.total_return,
                    "max_drawdown": report.max_drawdown,
                    "sharpe": report.sharpe_ratio,
                    "calmar": report.calmar_ratio,
                    "n_folds": len(result.folds),
                    "circuit_breaker_fired": (
                        report.max_drawdown > _CIRCUIT_BREAKER_THRESHOLD
                    ),
                }
            except Exception as exc:
                logger.error("Scenario %s failed: %s", scenario.name, exc)
                results[scenario.name] = {"error": str(exc)}

        # --- Monte Carlo gap injections ---
        logger.info(
            "Running %d Monte Carlo gap simulations (%d gaps each).",
            n_monte_carlo,
            n_gaps_per_mc,
        )
        mc_scenarios = self.monte_carlo_crashes(
            prices,
            n_scenarios=n_monte_carlo * n_gaps_per_mc,
            min_shock=min_gap,
            max_shock=max_gap,
        )
        mc_drawdowns: list[float] = []
        mc_returns: list[float] = []
        mc_fired: int = 0

        for sim_idx in range(n_monte_carlo):
            sim_scenarios = mc_scenarios[
                sim_idx * n_gaps_per_mc : (sim_idx + 1) * n_gaps_per_mc
            ]
            modified = prices.copy()
            for sc in sim_scenarios:
                modified = self.inject_gap(modified, sc.start_date, sc.shock_magnitude)

            try:
                result = backtester.run(modified, symbol, hmm_config, strategy_config)
                from backtest.performance import PerformanceAnalyzer
                analyzer = PerformanceAnalyzer()
                report = analyzer.analyse(
                    result.full_equity_curve,
                    result.full_returns,
                    result.all_trades,
                )
                mc_drawdowns.append(report.max_drawdown)
                mc_returns.append(report.total_return)
                if report.max_drawdown > _CIRCUIT_BREAKER_THRESHOLD:
                    mc_fired += 1
            except Exception as exc:
                logger.warning("Monte Carlo sim %d failed: %s", sim_idx, exc)

        if mc_drawdowns:
            results["MONTE_CARLO_GAPS"] = {
                "description": (
                    f"{n_monte_carlo} simulations × {n_gaps_per_mc} overnight gaps "
                    f"({min_gap:.0%} to {max_gap:.0%})"
                ),
                "mean_total_return": float(np.mean(mc_returns)),
                "worst_total_return": float(np.min(mc_returns)),
                "mean_max_drawdown": float(np.mean(mc_drawdowns)),
                "worst_max_drawdown": float(np.max(mc_drawdowns)),
                "pct_circuit_breaker_fired": float(mc_fired / len(mc_drawdowns)),
                "n_simulations": len(mc_drawdowns),
            }

        return results

    def monte_carlo_crashes(
        self,
        prices: pd.DataFrame,
        n_scenarios: int = 100,
        min_shock: float = -0.20,
        max_shock: float = -0.50,
    ) -> list[StressScenario]:
        """
        Generate ``n_scenarios`` synthetic single-bar gap scenarios with
        randomised dates and magnitudes.

        Parameters
        ----------
        prices : pd.DataFrame
        n_scenarios : int
        min_shock : float
            Least-severe shock (e.g. -0.05 for -5 %).
        max_shock : float
            Most-severe shock (e.g. -0.50 for -50 %; must be more negative).

        Returns
        -------
        list[StressScenario]
        """
        # Reserve the first 252 bars for HMM warmup and the last 20 for OOS tail
        valid_dates = prices.index[252 : max(len(prices) - 20, 253)]
        if len(valid_dates) == 0:
            valid_dates = prices.index

        lo, hi = min(min_shock, max_shock), max(min_shock, max_shock)
        scenarios: list[StressScenario] = []
        for i in range(n_scenarios):
            date_loc = self._rng.integers(0, len(valid_dates))
            date = valid_dates[date_loc]
            shock = float(self._rng.uniform(lo, hi))
            date_str = str(date.date())
            scenarios.append(
                StressScenario(
                    name=f"MC_{i:04d}",
                    start_date=date_str,
                    end_date=date_str,
                    shock_magnitude=shock,
                    recovery_days=1,
                    gap_open=True,
                    description=f"Monte Carlo gap: {shock:.1%} on {date_str}",
                )
            )
        return scenarios

    def regime_misclassification_test(
        self,
        result: object,
        n_shuffles: int = 100,
        seed: int = 0,
    ) -> dict:
        """
        Measure how much damage random regime label shuffles cause.

        Takes the returns and regime_series from a completed BacktestResult,
        shuffles the regime labels ``n_shuffles`` times, recomputes the
        regime-breakdown stats each time, and reports the distribution of
        per-regime Sharpe ratios vs. the true assignment.

        This answers: "If the HMM got the labels completely wrong, how bad
        would return attribution look?"

        Parameters
        ----------
        result : BacktestResult
        n_shuffles : int
        seed : int

        Returns
        -------
        dict
            true_regime_sharpes, shuffled_mean_sharpes, shuffled_std_sharpes,
            signal_degradation (mean drop in Sharpe from true -> shuffled)
        """
        from backtest.performance import PerformanceAnalyzer

        returns = result.full_returns.dropna()
        regime_series = result.full_regime_series.reindex(returns.index).dropna()
        returns = returns.reindex(regime_series.index)

        analyzer = PerformanceAnalyzer()
        true_table = analyzer.compute_regime_breakdown(returns, regime_series)
        true_sharpes = {
            str(idx): float(true_table.loc[idx, "sharpe"])
            for idx in true_table.index
        }

        rng = np.random.default_rng(seed)
        labels_array = regime_series.values.copy()
        shuffled_sharpes: dict[str, list[float]] = {k: [] for k in true_sharpes}

        for _ in range(n_shuffles):
            shuffled = labels_array.copy()
            rng.shuffle(shuffled)
            shuffled_series = pd.Series(shuffled, index=regime_series.index)
            tbl = analyzer.compute_regime_breakdown(returns, shuffled_series)
            for lbl in shuffled_sharpes:
                if lbl in tbl.index:
                    shuffled_sharpes[lbl].append(float(tbl.loc[lbl, "sharpe"]))

        mean_shuffled = {
            k: float(np.mean(v)) if v else 0.0 for k, v in shuffled_sharpes.items()
        }
        std_shuffled = {
            k: float(np.std(v)) if v else 0.0 for k, v in shuffled_sharpes.items()
        }
        degradation = {
            k: true_sharpes.get(k, 0.0) - mean_shuffled.get(k, 0.0)
            for k in true_sharpes
        }

        return {
            "true_regime_sharpes": true_sharpes,
            "shuffled_mean_sharpes": mean_shuffled,
            "shuffled_std_sharpes": std_shuffled,
            "signal_degradation": degradation,
            "avg_degradation": float(np.mean(list(degradation.values()))),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _scale_prices_in_window(
        self,
        prices: pd.DataFrame,
        start: pd.Timestamp,
        end: pd.Timestamp,
        final_factor: float,
    ) -> pd.DataFrame:
        """
        Multiply prices in [start, end] by a factor that goes linearly from
        1.0 at ``start`` to ``final_factor`` at ``end``.

        Parameters
        ----------
        prices : pd.DataFrame
            Already a copy — modified in-place.
        start, end : pd.Timestamp
        final_factor : float
            e.g. 0.70 to simulate a 30 % drop.

        Returns
        -------
        pd.DataFrame
        """
        mask = (prices.index >= start) & (prices.index <= end)
        idx_in_window = prices.index[mask]
        if len(idx_in_window) == 0:
            return prices
        n = len(idx_in_window)
        factors = np.linspace(1.0, final_factor, n)
        prices.loc[idx_in_window] = prices.loc[idx_in_window].multiply(factors, axis=0)
        return prices

    def _generate_recovery_path(
        self,
        trough_price: float,
        peak_price: float,
        n_days: int,
    ) -> np.ndarray:
        """
        Generate a log-linear recovery path from ``trough_price`` back to
        ``peak_price`` over ``n_days``.

        Parameters
        ----------
        trough_price : float
        peak_price : float
        n_days : int

        Returns
        -------
        np.ndarray
            Shape (n_days,) price series.
        """
        if n_days <= 0:
            return np.array([])
        if trough_price <= 0 or peak_price <= 0:
            return np.linspace(trough_price, peak_price, n_days)
        log_path = np.linspace(np.log(trough_price), np.log(peak_price), n_days)
        return np.exp(log_path)

    @staticmethod
    def _nearest_date(
        prices: pd.DataFrame, ts: pd.Timestamp
    ) -> Optional[pd.Timestamp]:
        """
        Return the nearest date in ``prices.index`` to ``ts``.
        Returns None if the index is empty.
        """
        if len(prices) == 0:
            return None
        if ts in prices.index:
            return ts
        # Find closest by absolute distance
        diffs = (prices.index - ts).abs()
        return prices.index[diffs.argmin()]


# =============================================================================
# Convenience: print stress results
# =============================================================================


def print_stress_summary(results: dict[str, dict]) -> None:
    """
    Print a plain-text summary of stress test results.
    Uses Rich when available.

    Parameters
    ----------
    results : dict[str, dict]
        Output of ``StressTester.run_all_scenarios()``.
    """
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box as rich_box

        console = Console()
        t = Table(
            title="[bold red]Stress Test Results[/bold red]",
            box=rich_box.ROUNDED,
        )
        t.add_column("Scenario", style="bold", min_width=24)
        t.add_column("Total Return", justify="right")
        t.add_column("Max Drawdown", justify="right")
        t.add_column("Sharpe", justify="right")
        t.add_column("CB Fired?", justify="center")

        for name, info in results.items():
            if "error" in info:
                t.add_row(name, "[red]ERROR[/red]", "", "", "")
                continue
            if name == "MONTE_CARLO_GAPS":
                t.add_section()
                t.add_row(
                    f"[italic]{name}[/italic]",
                    f"{info.get('mean_total_return', 0) * 100:.2f}% (mean)",
                    f"{info.get('mean_max_drawdown', 0) * 100:.2f}% (mean)",
                    "—",
                    f"{info.get('pct_circuit_breaker_fired', 0) * 100:.0f}% of sims",
                )
            else:
                fired = info.get("circuit_breaker_fired", False)
                t.add_row(
                    name,
                    f"{info.get('total_return', 0) * 100:.2f}%",
                    f"{info.get('max_drawdown', 0) * 100:.2f}%",
                    f"{info.get('sharpe', 0):.2f}",
                    "[red]YES[/red]" if fired else "[green]no[/green]",
                )
        console.print(t)

    except ImportError:
        print("\n=== Stress Test Results ===")
        for name, info in results.items():
            if "error" in info:
                print(f"  {name}: ERROR — {info['error']}")
            elif name == "MONTE_CARLO_GAPS":
                print(
                    f"  {name}: mean_dd={info.get('mean_max_drawdown', 0) * 100:.1f}%"
                    f"  worst_dd={info.get('worst_max_drawdown', 0) * 100:.1f}%"
                    f"  cb_fired={info.get('pct_circuit_breaker_fired', 0) * 100:.0f}%"
                )
            else:
                print(
                    f"  {name}: return={info.get('total_return', 0) * 100:.2f}%"
                    f"  dd={info.get('max_drawdown', 0) * 100:.2f}%"
                    f"  sharpe={info.get('sharpe', 0):.2f}"
                )
