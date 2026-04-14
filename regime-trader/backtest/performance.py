"""
performance.py — Backtest performance analytics.

Computes Sharpe ratio, maximum drawdown, regime-breakdown statistics,
and benchmark comparisons from the equity curve produced by the backtester.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box as rich_box

    _RICH = True
except ImportError:
    _RICH = False


# =============================================================================
# PerformanceReport
# =============================================================================


@dataclass
class PerformanceReport:
    """Full performance statistics for a completed backtest."""

    # --- Core return metrics ---
    total_return: float
    cagr: float
    annualised_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # --- Drawdown metrics ---
    max_drawdown: float
    max_drawdown_duration_days: int
    avg_drawdown: float
    recovery_factor: float

    # --- Trade / position statistics ---
    n_trades: int
    win_rate: float          # fraction of return-days that are positive
    avg_win: float           # mean return on positive days (fraction)
    avg_loss: float          # mean return on negative days (fraction, negative)
    profit_factor: float     # sum(positive_returns) / abs(sum(negative_returns))
    avg_holding_days: float  # mean hold_bars across BUY trades

    # --- Worst-case metrics ---
    worst_day: float = 0.0
    worst_week: float = 0.0
    worst_month: float = 0.0
    max_consecutive_losses: int = 0
    longest_underwater_days: int = 0

    # --- Regime breakdown table ---
    # index = regime label
    # columns: n_days, time_pct, return_contribution, avg_trade_pnl, win_rate, sharpe
    regime_table: Optional[pd.DataFrame] = None

    # --- Confidence-bucket breakdown table ---
    # index = bucket label ("< 50%", "50-60%", "60-70%", "70%+")
    # columns: n_days, sharpe, win_rate, avg_daily_return
    confidence_table: Optional[pd.DataFrame] = None

    # --- Benchmark comparisons ---
    benchmark_total_returns: dict[str, float] = field(default_factory=dict)
    benchmark_sharpes: dict[str, float] = field(default_factory=dict)
    information_ratio: Optional[float] = None
    beta: Optional[float] = None
    alpha: Optional[float] = None          # annualised
    correlation: Optional[float] = None

    # --- Legacy fields (kept for backward compat) ---
    regime_returns: dict[str, float] = field(default_factory=dict)
    regime_days: dict[str, int] = field(default_factory=dict)
    benchmark_return: Optional[float] = None


# =============================================================================
# PerformanceAnalyzer
# =============================================================================


class PerformanceAnalyzer:
    """
    Computes comprehensive performance statistics from a backtest equity curve.

    Parameters
    ----------
    risk_free_rate : float
        Annual risk-free rate used for Sharpe / Sortino computation (default 0.045).
    trading_days : int
        Trading days per year for annualisation (default 252).
    """

    def __init__(self, risk_free_rate: float = 0.045, trading_days: int = 252) -> None:
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse(
        self,
        equity_curve: pd.Series,
        returns: pd.Series,
        trades: list,
        regime_series: Optional[pd.Series] = None,
        confidence_series: Optional[pd.Series] = None,
        benchmark: Optional[pd.Series] = None,
        prices: Optional[pd.Series] = None,
    ) -> PerformanceReport:
        """
        Compute the full performance report.

        Parameters
        ----------
        equity_curve : pd.Series
            Portfolio value over time (index = date).
        returns : pd.Series
            Daily return series (index = date).
        trades : list
            Trade log from the backtester (list of Trade dataclasses or dicts).
        regime_series : pd.Series | None
            Regime label per bar for regime-breakdown stats.
        confidence_series : pd.Series | None
            HMM posterior probability per bar for confidence-bucket stats.
        benchmark : pd.Series | None
            Benchmark RETURN series (not price) for comparison metrics.
        prices : pd.Series | None
            Raw close prices used to build buy-and-hold / SMA-trend benchmarks.

        Returns
        -------
        PerformanceReport
        """
        returns = returns.dropna()
        equity_curve = equity_curve.dropna()

        # -- Core metrics --
        total_return = (
            float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
            if len(equity_curve) >= 2
            else 0.0
        )
        cagr = self._cagr(equity_curve)
        ann_vol = float(returns.std() * np.sqrt(self.trading_days)) if len(returns) > 1 else 0.0
        sharpe = self.compute_sharpe(returns)
        sortino = self.compute_sortino(returns)
        max_dd, max_dd_dur = self.compute_max_drawdown(equity_curve)
        calmar = self.compute_calmar(cagr, max_dd)
        avg_dd = self._avg_drawdown(equity_curve)
        rec_factor = self._recovery_factor(total_return, max_dd)

        # -- Trade stats --
        n_trades, win_rate, avg_win, avg_loss, pf, avg_hold = self._trade_stats(
            trades, returns
        )

        # -- Worst case --
        worst_day, worst_week, worst_month, max_consec, longest_uw = (
            self.compute_worst_case(returns, equity_curve)
        )

        # -- Regime breakdown --
        regime_table = None
        regime_returns: dict[str, float] = {}
        regime_days_map: dict[str, int] = {}
        if regime_series is not None and len(regime_series) > 0:
            regime_table = self.compute_regime_breakdown(returns, regime_series, trades)
            for lbl in regime_table.index:
                regime_returns[str(lbl)] = float(
                    regime_table.loc[lbl, "return_contribution"]
                )
                regime_days_map[str(lbl)] = int(regime_table.loc[lbl, "n_days"])

        # -- Confidence breakdown --
        confidence_table = None
        if confidence_series is not None and len(confidence_series) > 0:
            confidence_table = self.compute_confidence_breakdown(returns, confidence_series)

        # -- Benchmark comparisons --
        benchmark_total_returns: dict[str, float] = {}
        benchmark_sharpes: dict[str, float] = {}
        info_ratio = beta = alpha = corr = bm_return = None

        if benchmark is not None:
            bm_aligned = benchmark.reindex(returns.index).dropna()
            r_aligned = returns.reindex(bm_aligned.index).dropna()
            if len(bm_aligned) >= 5:
                beta, alpha, corr, info_ratio = self.compute_benchmark_metrics(
                    r_aligned, bm_aligned
                )
                bm_total = float((1 + bm_aligned).prod() - 1)
                bm_return = bm_total
                benchmark_total_returns["benchmark"] = bm_total
                benchmark_sharpes["benchmark"] = self.compute_sharpe(bm_aligned)

        if prices is not None and len(prices) > 0:
            bh = self.compute_buy_and_hold(prices)
            sma = self.compute_sma_trend(prices)
            for name, r_series in [("buy_and_hold", bh), ("sma_200_trend", sma)]:
                r_aligned = r_series.reindex(returns.index).dropna()
                if len(r_aligned) > 0:
                    benchmark_total_returns[name] = float((1 + r_aligned).prod() - 1)
                    benchmark_sharpes[name] = self.compute_sharpe(r_aligned)
            rand = self.compute_random_entries(prices, returns.index)
            benchmark_total_returns["random_entry_mean"] = rand["mean_return"]
            benchmark_sharpes["random_entry_mean"] = rand["mean_sharpe"]

        return PerformanceReport(
            total_return=total_return,
            cagr=cagr,
            annualised_vol=ann_vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown=max_dd,
            max_drawdown_duration_days=max_dd_dur,
            avg_drawdown=avg_dd,
            recovery_factor=rec_factor,
            n_trades=n_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=pf,
            avg_holding_days=avg_hold,
            worst_day=worst_day,
            worst_week=worst_week,
            worst_month=worst_month,
            max_consecutive_losses=max_consec,
            longest_underwater_days=longest_uw,
            regime_table=regime_table,
            confidence_table=confidence_table,
            benchmark_total_returns=benchmark_total_returns,
            benchmark_sharpes=benchmark_sharpes,
            information_ratio=info_ratio,
            beta=beta,
            alpha=alpha,
            correlation=corr,
            regime_returns=regime_returns,
            regime_days=regime_days_map,
            benchmark_return=bm_return,
        )

    def compute_sharpe(self, returns: pd.Series) -> float:
        """
        Compute annualised Sharpe ratio.

        Parameters
        ----------
        returns : pd.Series
            Daily returns.

        Returns
        -------
        float
        """
        r = returns.dropna()
        if len(r) < 2:
            return 0.0
        daily_rf = self.risk_free_rate / self.trading_days
        excess = r - daily_rf
        denom = float(excess.std())
        if denom == 0.0 or np.isnan(denom):
            return 0.0
        return float(excess.mean() / denom * np.sqrt(self.trading_days))

    def compute_sortino(self, returns: pd.Series) -> float:
        """
        Compute annualised Sortino ratio (uses downside deviation).

        Parameters
        ----------
        returns : pd.Series

        Returns
        -------
        float
        """
        r = returns.dropna()
        if len(r) < 2:
            return 0.0
        daily_rf = self.risk_free_rate / self.trading_days
        excess = r - daily_rf
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf")
        downside_std = float(np.sqrt((downside**2).mean()) * np.sqrt(self.trading_days))
        if downside_std == 0.0:
            return 0.0
        return float(excess.mean() * self.trading_days / downside_std)

    def compute_max_drawdown(self, equity_curve: pd.Series) -> tuple[float, int]:
        """
        Compute maximum drawdown and its duration in trading days.

        Parameters
        ----------
        equity_curve : pd.Series

        Returns
        -------
        tuple[float, int]
            (max_drawdown_fraction, duration_in_bars)
        """
        eq = equity_curve.dropna()
        if len(eq) < 2:
            return 0.0, 0
        running_peak = eq.cummax()
        drawdown = (eq - running_peak) / running_peak
        max_dd = float(drawdown.min())   # most negative value
        trough_loc = int(drawdown.argmin())

        # Duration: from the previous peak before the trough to the trough
        peak_before_trough = int(eq.iloc[: trough_loc + 1].argmax())
        duration = trough_loc - peak_before_trough
        return abs(max_dd), max(duration, 0)

    def compute_calmar(self, cagr: float, max_drawdown: float) -> float:
        """
        Compute the Calmar ratio (CAGR / max drawdown).

        Parameters
        ----------
        cagr : float
        max_drawdown : float
            Positive fraction (e.g. 0.15 for 15 %).

        Returns
        -------
        float
        """
        if max_drawdown == 0.0:
            return 0.0
        return float(cagr / max_drawdown)

    def compute_regime_breakdown(
        self,
        returns: pd.Series,
        regime_series: pd.Series,
        trades: list = None,
    ) -> pd.DataFrame:
        """
        Compute per-regime statistics.

        Returns
        -------
        pd.DataFrame
            index = regime label,
            columns = [n_days, time_pct, return_contribution, avg_trade_pnl, win_rate, sharpe]
        """
        aligned = pd.concat([returns, regime_series.rename("regime")], axis=1, join="inner")
        aligned.columns = ["ret", "regime"]
        total_days = len(aligned)

        # Trade P&L lookup by regime
        regime_pnl: dict[str, list[float]] = {}
        if trades:
            for t in trades:
                reg = getattr(t, "regime", None) or (
                    t.get("regime", "") if isinstance(t, dict) else ""
                )
                eq_before = getattr(t, "equity_before", None) or (
                    t.get("equity_before", 0.0) if isinstance(t, dict) else 0.0
                )
                eq_after = getattr(t, "equity_after", None) or (
                    t.get("equity_after", 0.0) if isinstance(t, dict) else 0.0
                )
                regime_pnl.setdefault(reg, []).append(float(eq_after) - float(eq_before))

        rows = []
        for label, grp in aligned.groupby("regime"):
            r = grp["ret"]
            n = len(r)
            time_pct = 100.0 * n / total_days if total_days > 0 else 0.0
            return_contrib = float(r.sum())
            wr = float((r > 0).mean()) if n > 0 else 0.0
            sh = self.compute_sharpe(r) if n > 2 else 0.0
            pnl_list = regime_pnl.get(str(label), [])
            avg_pnl = float(np.mean(pnl_list)) if pnl_list else 0.0
            rows.append(
                {
                    "regime": label,
                    "n_days": n,
                    "time_pct": time_pct,
                    "return_contribution": return_contrib,
                    "avg_trade_pnl": avg_pnl,
                    "win_rate": wr,
                    "sharpe": sh,
                }
            )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "n_days",
                    "time_pct",
                    "return_contribution",
                    "avg_trade_pnl",
                    "win_rate",
                    "sharpe",
                ]
            )
        return pd.DataFrame(rows).set_index("regime")

    def compute_confidence_breakdown(
        self,
        returns: pd.Series,
        confidence_series: pd.Series,
    ) -> pd.DataFrame:
        """
        Confidence-bucketed stats.

        Buckets: < 50%, 50-60%, 60-70%, 70%+

        Parameters
        ----------
        returns : pd.Series
        confidence_series : pd.Series
            Must be aligned to ``returns`` index.

        Returns
        -------
        pd.DataFrame
            index = bucket label, columns = [n_days, sharpe, win_rate, avg_daily_return]
        """
        aligned = pd.concat(
            [returns, confidence_series.rename("conf")], axis=1, join="inner"
        )
        aligned.columns = ["ret", "conf"]

        buckets = [
            ("< 50%", 0.0, 0.50),
            ("50-60%", 0.50, 0.60),
            ("60-70%", 0.60, 0.70),
            ("70%+", 0.70, 1.01),
        ]
        rows = []
        for label, lo, hi in buckets:
            mask = (aligned["conf"] >= lo) & (aligned["conf"] < hi)
            r = aligned.loc[mask, "ret"]
            n = len(r)
            sh = self.compute_sharpe(r) if n > 2 else 0.0
            wr = float((r > 0).mean()) if n > 0 else 0.0
            avg_r = float(r.mean()) if n > 0 else 0.0
            rows.append(
                {
                    "bucket": label,
                    "n_days": n,
                    "sharpe": sh,
                    "win_rate": wr,
                    "avg_daily_return": avg_r,
                }
            )
        return pd.DataFrame(rows).set_index("bucket")

    def compute_benchmark_metrics(
        self, returns: pd.Series, benchmark: pd.Series
    ) -> tuple[float, float, float, float]:
        """
        Compute beta, alpha (annualised), correlation, and information ratio
        against a benchmark.

        Parameters
        ----------
        returns : pd.Series
        benchmark : pd.Series

        Returns
        -------
        tuple[float, float, float, float]
            (beta, alpha, correlation, information_ratio)
        """
        aligned = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
        if len(aligned) < 5:
            return 0.0, 0.0, 0.0, 0.0
        r = aligned.iloc[:, 0].values
        b = aligned.iloc[:, 1].values
        slope, intercept, corr, _, _ = stats.linregress(b, r)
        beta = float(slope)
        alpha = float(intercept * self.trading_days)
        correlation = float(corr)
        active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
        te = float(active.std() * np.sqrt(self.trading_days))
        info_ratio = float(active.mean() * self.trading_days / te) if te > 0 else 0.0
        return beta, alpha, correlation, info_ratio

    def compute_worst_case(
        self,
        returns: pd.Series,
        equity_curve: pd.Series,
    ) -> tuple[float, float, float, int, int]:
        """
        Compute worst-case metrics.

        Returns
        -------
        tuple[float, float, float, int, int]
            (worst_day, worst_week, worst_month, max_consecutive_losses, longest_underwater_days)
        """
        r = returns.dropna()
        worst_day = float(r.min()) if len(r) > 0 else 0.0

        weekly = (1 + r).rolling(5).apply(np.prod, raw=True) - 1
        worst_week = float(weekly.min()) if len(weekly.dropna()) > 0 else 0.0

        monthly = (1 + r).rolling(21).apply(np.prod, raw=True) - 1
        worst_month = float(monthly.min()) if len(monthly.dropna()) > 0 else 0.0

        # Max consecutive losses
        max_consec = 0
        current = 0
        for v in (r < 0):
            if v:
                current += 1
                max_consec = max(max_consec, current)
            else:
                current = 0

        longest_uw = self._longest_underwater(equity_curve)
        return worst_day, worst_week, worst_month, max_consec, longest_uw

    def compute_buy_and_hold(self, prices: pd.Series) -> pd.Series:
        """Returns daily returns of a fully-invested buy-and-hold strategy."""
        return prices.pct_change().fillna(0.0)

    def compute_sma_trend(self, prices: pd.Series, window: int = 200) -> pd.Series:
        """
        Returns daily returns using a 200-SMA trend filter.
        In-market (long) when price > SMA(200); cash otherwise.
        Signal generated at close, applied the following day.
        """
        sma = prices.rolling(window, min_periods=window).mean()
        signal = (prices > sma).astype(float).shift(1).fillna(0.0)
        return signal * prices.pct_change().fillna(0.0)

    def compute_random_entries(
        self,
        prices: pd.Series,
        date_index: pd.Index,
        n_seeds: int = 100,
    ) -> dict:
        """
        Random-entry baseline: each seed is in-market on a random 50 % of days.

        Returns
        -------
        dict
            mean_return, std_return, mean_sharpe, std_sharpe
        """
        base_returns = prices.pct_change().reindex(date_index).fillna(0.0)
        rng = np.random.default_rng(0)
        total_returns: list[float] = []
        sharpes: list[float] = []
        for _ in range(n_seeds):
            mask = rng.integers(0, 2, size=len(base_returns)).astype(float)
            r = pd.Series(base_returns.values * mask, index=base_returns.index)
            total_returns.append(float((1 + r).prod() - 1))
            sharpes.append(self.compute_sharpe(r))
        return {
            "mean_return": float(np.mean(total_returns)),
            "std_return": float(np.std(total_returns)),
            "mean_sharpe": float(np.mean(sharpes)),
            "std_sharpe": float(np.std(sharpes)),
        }

    def print_summary(self, report: PerformanceReport) -> None:
        """
        Print a formatted performance summary to stdout.
        Uses Rich tables when available; falls back to plain text.

        Parameters
        ----------
        report : PerformanceReport
        """
        if _RICH:
            self._print_rich(report)
        else:
            self._print_plain(report)

    def export_csv(self, result: object, output_dir: str = ".") -> None:
        """
        Export four CSV files from a BacktestResult to ``output_dir``:
        equity_curve.csv, trade_log.csv, regime_history.csv, benchmark_comparison.csv.

        Parameters
        ----------
        result : BacktestResult
        output_dir : str
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # equity_curve.csv
        result.full_equity_curve.rename("equity").to_csv(
            out / "equity_curve.csv", header=True
        )
        logger.info("Saved %s", out / "equity_curve.csv")

        # trade_log.csv
        if result.all_trades:
            def _attr(t, name, default=None):
                v = getattr(t, name, None)
                if v is None and isinstance(t, dict):
                    v = t.get(name, default)
                return v if v is not None else default

            rows = [
                {
                    "date": _attr(t, "date", ""),
                    "symbol": _attr(t, "symbol", ""),
                    "action": _attr(t, "action", ""),
                    "shares_delta": _attr(t, "shares_delta", 0),
                    "fill_price": _attr(t, "fill_price", 0.0),
                    "slippage_cost": _attr(t, "slippage_cost", 0.0),
                    "allocation_before": _attr(t, "allocation_before", 0.0),
                    "allocation_after": _attr(t, "allocation_after", 0.0),
                    "regime": _attr(t, "regime", ""),
                    "confidence": _attr(t, "confidence", 0.0),
                    "strategy": _attr(t, "strategy", ""),
                    "equity_before": _attr(t, "equity_before", 0.0),
                    "equity_after": _attr(t, "equity_after", 0.0),
                    "hold_bars": _attr(t, "hold_bars", 0),
                }
                for t in result.all_trades
            ]
            pd.DataFrame(rows).to_csv(out / "trade_log.csv", index=False)
            logger.info("Saved %s", out / "trade_log.csv")

        # regime_history.csv
        pd.DataFrame(
            {
                "regime": result.full_regime_series,
                "confidence": result.full_confidence_series,
                "strategy": result.full_strategy_series,
            }
        ).to_csv(out / "regime_history.csv")
        logger.info("Saved %s", out / "regime_history.csv")

        # benchmark_comparison.csv
        perf: PerformanceReport | None = getattr(result, "performance", None)
        if perf and perf.benchmark_total_returns:
            rows_b = [
                {
                    "benchmark": "regime_trader",
                    "total_return": perf.total_return,
                    "sharpe": perf.sharpe_ratio,
                }
            ]
            for name, ret in perf.benchmark_total_returns.items():
                rows_b.append(
                    {
                        "benchmark": name,
                        "total_return": ret,
                        "sharpe": perf.benchmark_sharpes.get(name, 0.0),
                    }
                )
            pd.DataFrame(rows_b).to_csv(out / "benchmark_comparison.csv", index=False)
            logger.info("Saved %s", out / "benchmark_comparison.csv")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cagr(self, equity_curve: pd.Series) -> float:
        """Compute compound annual growth rate from an equity curve."""
        eq = equity_curve.dropna()
        if len(eq) < 2 or eq.iloc[0] == 0:
            return 0.0
        n_years = len(eq) / self.trading_days
        if n_years <= 0:
            return 0.0
        total = float(eq.iloc[-1] / eq.iloc[0])
        return float(total ** (1.0 / n_years) - 1.0)

    def _trade_stats(
        self, trades: list, returns: pd.Series
    ) -> tuple[int, float, float, float, float, float]:
        """
        Extract trade-level statistics from the trade log.

        Win/loss stats use the return series (daily basis) rather than
        round-trip matching, which is appropriate for an allocation-based system.

        Returns
        -------
        tuple[int, float, float, float, float, float]
            (n_trades, win_rate, avg_win, avg_loss, profit_factor, avg_holding_days)
        """
        n_trades = len(trades) if trades else 0
        r = returns.dropna()

        if len(r) == 0:
            return n_trades, 0.0, 0.0, 0.0, 0.0, 0.0

        wins = r[r > 0]
        losses = r[r < 0]
        win_rate = float(len(wins) / len(r)) if len(r) > 0 else 0.0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        loss_sum = float(losses.sum())
        pf = float(wins.sum() / abs(loss_sum)) if loss_sum != 0 else float("inf")

        # Avg holding period from BUY trades with hold_bars > 0
        hold_bars: list[float] = []
        for t in (trades or []):
            action = getattr(t, "action", None) or (
                t.get("action", "") if isinstance(t, dict) else ""
            )
            hb = getattr(t, "hold_bars", None)
            if hb is None:
                hb = t.get("hold_bars", 0) if isinstance(t, dict) else 0
            if action == "BUY" and hb and hb > 0:
                hold_bars.append(float(hb))
        avg_hold = float(np.mean(hold_bars)) if hold_bars else 0.0

        return n_trades, win_rate, avg_win, avg_loss, pf, avg_hold

    def _avg_drawdown(self, equity_curve: pd.Series) -> float:
        """Mean of all per-bar drawdown values (absolute)."""
        eq = equity_curve.dropna()
        if len(eq) == 0:
            return 0.0
        running_peak = eq.cummax()
        dd = (eq - running_peak) / running_peak
        neg = dd[dd < 0]
        return float(abs(neg.mean())) if len(neg) > 0 else 0.0

    def _recovery_factor(self, total_return: float, max_drawdown: float) -> float:
        """Total return divided by max drawdown."""
        if max_drawdown == 0.0:
            return 0.0
        return float(total_return / max_drawdown)

    def _longest_underwater(self, equity_curve: pd.Series) -> int:
        """Longest consecutive run of bars below a previous equity peak."""
        eq = equity_curve.dropna()
        if len(eq) == 0:
            return 0
        running_peak = eq.cummax()
        under = eq < running_peak
        max_streak = 0
        current = 0
        for u in under:
            if u:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    # ------------------------------------------------------------------
    # Rich / plain printing
    # ------------------------------------------------------------------

    def _print_rich(self, report: PerformanceReport) -> None:
        """Print Rich-formatted performance tables."""
        console = Console()

        def pct(v: float) -> str:
            return f"{v * 100:.2f}%"

        def f2(v: float) -> str:
            return f"{v:.2f}"

        # 1. Core summary
        t = Table(
            title="[bold cyan]Regime Trader — Performance Summary[/bold cyan]",
            box=rich_box.ROUNDED,
            expand=False,
            show_header=True,
        )
        t.add_column("Metric", style="bold", min_width=28)
        t.add_column("Value", justify="right", min_width=12)
        for label, value in [
            ("Total Return", pct(report.total_return)),
            ("CAGR", pct(report.cagr)),
            ("Annualised Vol", pct(report.annualised_vol)),
            ("Sharpe Ratio", f2(report.sharpe_ratio)),
            ("Sortino Ratio", f2(report.sortino_ratio)),
            ("Calmar Ratio", f2(report.calmar_ratio)),
            ("Max Drawdown", pct(report.max_drawdown)),
            ("Max DD Duration (bars)", str(report.max_drawdown_duration_days)),
            ("Avg Drawdown", pct(report.avg_drawdown)),
            ("Recovery Factor", f2(report.recovery_factor)),
            ("Win Rate (daily)", pct(report.win_rate)),
            ("Avg Win (daily)", pct(report.avg_win)),
            ("Avg Loss (daily)", pct(report.avg_loss)),
            ("Profit Factor", f2(report.profit_factor)),
            ("N Rebalances", str(report.n_trades)),
            ("Avg Hold (bars)", f2(report.avg_holding_days)),
        ]:
            t.add_row(label, value)
        console.print(t)

        # 2. Worst-case
        wc = Table(
            title="[bold red]Worst-Case Metrics[/bold red]",
            box=rich_box.SIMPLE,
            show_header=True,
        )
        wc.add_column("Metric", style="bold", min_width=28)
        wc.add_column("Value", justify="right", min_width=12)
        for label, value in [
            ("Worst Single Day", pct(report.worst_day)),
            ("Worst Week (5-bar)", pct(report.worst_week)),
            ("Worst Month (21-bar)", pct(report.worst_month)),
            ("Max Consecutive Losses", str(report.max_consecutive_losses)),
            ("Longest Underwater (bars)", str(report.longest_underwater_days)),
        ]:
            wc.add_row(label, value)
        console.print(wc)

        # 3. Regime breakdown
        if report.regime_table is not None and len(report.regime_table) > 0:
            rt = Table(
                title="[bold green]Regime Breakdown[/bold green]",
                box=rich_box.ROUNDED,
            )
            for col in ["Regime", "% Time In", "Return Contrib", "Avg Trade P&L", "Win Rate", "Sharpe"]:
                rt.add_column(col, justify="right" if col != "Regime" else "left")
            for idx, row in report.regime_table.iterrows():
                rt.add_row(
                    str(idx),
                    f"{row['time_pct']:.1f}%",
                    f"{row['return_contribution'] * 100:.2f}%",
                    f"${row['avg_trade_pnl']:,.0f}",
                    f"{row['win_rate'] * 100:.1f}%",
                    f"{row['sharpe']:.2f}",
                )
            console.print(rt)

        # 4. Confidence breakdown
        if report.confidence_table is not None and len(report.confidence_table) > 0:
            ct = Table(
                title="[bold yellow]Confidence-Bucketed Stats[/bold yellow]",
                box=rich_box.SIMPLE,
            )
            for col in ["Confidence", "N Days", "Sharpe", "Win Rate", "Avg Daily Return"]:
                ct.add_column(col, justify="right" if col != "Confidence" else "left")
            for idx, row in report.confidence_table.iterrows():
                ct.add_row(
                    str(idx),
                    str(int(row["n_days"])),
                    f"{row['sharpe']:.2f}",
                    f"{row['win_rate'] * 100:.1f}%",
                    f"{row['avg_daily_return'] * 100:.3f}%",
                )
            console.print(ct)

        # 5. Benchmark comparisons
        if report.benchmark_total_returns:
            bmt = Table(
                title="[bold magenta]Benchmark Comparisons[/bold magenta]",
                box=rich_box.SIMPLE,
            )
            bmt.add_column("Strategy / Benchmark", style="bold", min_width=24)
            bmt.add_column("Total Return", justify="right")
            bmt.add_column("Sharpe", justify="right")
            bmt.add_row(
                "[bold]regime_trader[/bold]",
                pct(report.total_return),
                f2(report.sharpe_ratio),
            )
            for name, ret in report.benchmark_total_returns.items():
                sh = report.benchmark_sharpes.get(name, 0.0)
                bmt.add_row(name, pct(ret), f2(sh))
            if report.beta is not None:
                bmt.add_section()
                bmt.add_row("Beta", f2(report.beta), "")
                bmt.add_row("Alpha (ann.)", pct(report.alpha or 0.0), "")
                bmt.add_row("Correlation", f2(report.correlation or 0.0), "")
                bmt.add_row("Information Ratio", f2(report.information_ratio or 0.0), "")
            console.print(bmt)

    def _print_plain(self, report: PerformanceReport) -> None:
        """Fallback plain-text summary (no Rich dependency)."""

        def pct(v: float) -> str:
            return f"{v * 100:.2f}%"

        lines = [
            "",
            "=" * 50,
            "  Regime Trader — Performance Summary",
            "=" * 50,
            f"  Total Return          : {pct(report.total_return)}",
            f"  CAGR                  : {pct(report.cagr)}",
            f"  Annualised Vol        : {pct(report.annualised_vol)}",
            f"  Sharpe Ratio          : {report.sharpe_ratio:.2f}",
            f"  Sortino Ratio         : {report.sortino_ratio:.2f}",
            f"  Calmar Ratio          : {report.calmar_ratio:.2f}",
            f"  Max Drawdown          : {pct(report.max_drawdown)} ({report.max_drawdown_duration_days} bars)",
            f"  Avg Drawdown          : {pct(report.avg_drawdown)}",
            f"  Recovery Factor       : {report.recovery_factor:.2f}",
            f"  Win Rate (daily)      : {pct(report.win_rate)}",
            f"  Avg Win               : {pct(report.avg_win)}",
            f"  Avg Loss              : {pct(report.avg_loss)}",
            f"  Profit Factor         : {report.profit_factor:.2f}",
            f"  N Rebalances          : {report.n_trades}",
            f"  Avg Hold (bars)       : {report.avg_holding_days:.1f}",
            "",
            "  --- Worst Case ---",
            f"  Worst Day             : {pct(report.worst_day)}",
            f"  Worst Week            : {pct(report.worst_week)}",
            f"  Worst Month           : {pct(report.worst_month)}",
            f"  Max Consecutive Loss  : {report.max_consecutive_losses}",
            f"  Longest Underwater    : {report.longest_underwater_days} bars",
        ]

        if report.benchmark_total_returns:
            lines.append("")
            lines.append("  --- Benchmarks ---")
            lines.append(
                f"  {'regime_trader':<24} return={pct(report.total_return)}  sharpe={report.sharpe_ratio:.2f}"
            )
            for name, ret in report.benchmark_total_returns.items():
                sh = report.benchmark_sharpes.get(name, 0.0)
                lines.append(f"  {name:<24} return={pct(ret)}  sharpe={sh:.2f}")

        lines.append("=" * 50)
        print("\n".join(lines))
