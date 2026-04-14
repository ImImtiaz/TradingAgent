"""
dashboard.py -- Rich terminal dashboard for regime-trader.

Renders a live multi-panel display that refreshes every N seconds:

  +-- REGIME -------------------------------------------------------+
  | BULL (72%)  |  Stability: 14 bars  |  Flicker: 1/20  |  PAPER  |
  +-- PORTFOLIO ---------------------------------------------------- +
  | Equity: $105,230  |  Daily: +$340 (+0.32%)  |  Alloc: 95%  1.25x|
  +-- POSITIONS ---------------------------------------------------  +
  | SPY  | LONG | $520.30 | +1.2% | Stop: $508 | 3h                 |
  +-- RECENT SIGNALS -----------------------------------------------+
  | 14:30 | SPY | Rebalance 60%->95% | Low vol                      |
  +-- RISK STATUS -------------------------------------------------  +
  | Daily DD: 0.3%/3%  [======    ]  |  Peak DD: 1.2%/10%  [=      ]|
  +-- SYSTEM ------------------------------------------------------  +
  | Data: OK  |  API: OK 23ms  |  HMM: 2d ago  |  CB: NORMAL       |
  +----------------------------------------------------------------  +

Usage
-----
    from monitoring.dashboard import TradingDashboard, DashboardState

    dash = TradingDashboard(refresh_seconds=5)
    dash.start()

    # Inside your bar loop:
    dash.update(state)         # DashboardState dataclass
    dash.log_signal("SPY BUY 95%")

    # At shutdown:
    dash.stop()
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live   import Live
    from rich.panel  import Panel
    from rich.table  import Table
    from rich.text   import Text
    from rich.progress import BarColumn, Progress, TextColumn
    _RICH = True
except ImportError:
    _RICH = False
    logger.warning("rich not installed -- dashboard will use plain text output")


# =============================================================================
# DashboardState  (data transfer object into the dashboard)
# =============================================================================

@dataclass
class DashboardState:
    """
    Snapshot of all data the dashboard needs to render one frame.

    Pass a fresh instance to ``TradingDashboard.update()`` after each bar.
    All fields have sensible defaults so you can populate only what you have.
    """
    # Regime
    regime_label:       str   = "UNKNOWN"
    regime_probability: float = 0.0
    regime_stability:   int   = 0          # consecutive bars in this regime
    flicker_rate:       float = 0.0        # regime changes / flicker_window
    flicker_window:     int   = 20
    is_confirmed:       bool  = False

    # Portfolio
    equity:             float = 0.0
    peak_equity:        float = 0.0
    daily_pnl:          float = 0.0
    daily_pnl_pct:      float = 0.0
    allocation_pct:     float = 0.0        # gross exposure as % of equity
    leverage:           float = 1.0
    cash:               float = 0.0

    # Positions: list of dicts with keys:
    #   symbol, qty, side, entry_price, current_price, pnl, pnl_pct, weight, stop, hold_hours
    positions:          list  = field(default_factory=list)

    # Risk
    daily_dd_pct:       float = 0.0
    daily_dd_limit_pct: float = 3.0
    peak_dd_pct:        float = 0.0
    peak_dd_limit_pct:  float = 10.0
    circuit_breaker:    str   = "NORMAL"   # NORMAL | REDUCED | HALTED

    # System health
    data_feed_ok:       bool  = True
    api_ok:             bool  = True
    api_latency_ms:     float = 0.0
    hmm_age_days:       float = 0.0
    paper_trading:      bool  = True
    session_bars:       int   = 0
    session_start:      Optional[datetime] = None


# =============================================================================
# TradingDashboard
# =============================================================================

class TradingDashboard:
    """
    Auto-refreshing Rich terminal dashboard.

    Parameters
    ----------
    refresh_seconds : int
        Redraw interval (default 5).
    max_signals     : int
        Lines to keep in the recent-signals scrollback (default 20).
    """

    _REGIME_COLORS = {
        "CRASH":       "bold red",
        "STRONG_BEAR": "red",
        "BEAR":        "red",
        "WEAK_BEAR":   "dark_orange",
        "NEUTRAL":     "yellow",
        "WEAK_BULL":   "green",
        "BULL":        "bold green",
        "STRONG_BULL": "bold green",
        "EUPHORIA":    "bold cyan",
        "UNKNOWN":     "white",
    }

    def __init__(
        self,
        refresh_seconds: int = 5,
        max_signals:     int = 20,
    ) -> None:
        self.refresh_seconds = refresh_seconds
        self.max_signals     = max_signals

        self._state:    DashboardState   = DashboardState()
        self._signals:  deque[str]       = deque(maxlen=max_signals)
        self._lock:     threading.Lock   = threading.Lock()
        self._live:     Optional[object] = None   # rich.live.Live
        self._thread:   Optional[threading.Thread] = None
        self._running:  bool             = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the dashboard in a background daemon thread."""
        if not _RICH:
            logger.info("Dashboard: rich not available -- text mode only")
            return
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target = self._run_live,
            daemon = True,
            name   = "Dashboard",
        )
        self._thread.start()
        logger.info("Dashboard started (refresh=%ds)", self.refresh_seconds)

    def stop(self) -> None:
        """Stop the dashboard and restore the terminal."""
        self._running = False
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
        logger.info("Dashboard stopped.")

    # ------------------------------------------------------------------
    # Update API (called from the main trading loop)
    # ------------------------------------------------------------------

    def update(self, state: DashboardState) -> None:
        """Replace the current state and trigger a redraw."""
        with self._lock:
            self._state = state
        if not _RICH:
            self._plain_print(state)

    def log_signal(self, message: str) -> None:
        """
        Append a timestamped line to the Recent Signals panel.

        Parameters
        ----------
        message : str
            Human-readable signal description (e.g. "SPY BUY 95%").
        """
        ts = datetime.now(timezone.utc).strftime("%H:%M")
        with self._lock:
            self._signals.appendleft(f"{ts}  {message}")

    def log_activity(self, message: str, level: str = "INFO") -> None:
        """Alias for log_signal, compatible with the old skeleton API."""
        prefix = {"WARNING": "[!] ", "ERROR": "[X] ", "CRITICAL": "[!!] "}.get(level, "")
        self.log_signal(f"{prefix}{message}")

    # ------------------------------------------------------------------
    # Rich live thread
    # ------------------------------------------------------------------

    def _run_live(self) -> None:
        """Background thread: owns the Rich Live context and redraws on interval."""
        console = Console()
        with Live(
            self._render(),
            console = console,
            refresh_per_second = max(1, 1 // self.refresh_seconds),
            screen = False,
        ) as live:
            self._live = live
            while self._running:
                time.sleep(self.refresh_seconds)
                try:
                    live.update(self._render())
                except Exception as exc:
                    logger.debug("Dashboard render error: %s", exc)
        self._running = False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> Layout:
        with self._lock:
            state   = self._state
            signals = list(self._signals)

        layout = Layout()
        layout.split_column(
            Layout(self._regime_panel(state),    name="regime",    size=4),
            Layout(self._portfolio_panel(state), name="portfolio", size=4),
            Layout(
                Layout(self._positions_panel(state), name="positions"),
                Layout(self._signals_panel(signals), name="signals"),
                name="mid",
            ),
            Layout(self._risk_panel(state),   name="risk",   size=5),
            Layout(self._system_panel(state), name="system", size=4),
        )
        layout["mid"].split_row(
            Layout(name="positions", ratio=3),
            Layout(name="signals",   ratio=2),
        )
        return layout

    # ------------------------------------------------------------------
    # Individual panels
    # ------------------------------------------------------------------

    def _regime_panel(self, s: DashboardState) -> Panel:
        color    = self._REGIME_COLORS.get(s.regime_label, "white")
        conf_bar = _bar(s.regime_probability, 1.0, width=10)
        confirmed_str = "[green]CONFIRMED[/green]" if s.is_confirmed else "[yellow]PENDING[/yellow]"
        flicker_str   = (
            f"[red]{int(s.flicker_rate)}/{s.flicker_window}[/red]"
            if s.flicker_rate > 3
            else f"{int(s.flicker_rate)}/{s.flicker_window}"
        )
        mode_str = "[yellow]PAPER[/yellow]" if s.paper_trading else "[bold red]LIVE[/bold red]"

        text = Text()
        text.append(f" {s.regime_label}", style=f"bold {color}")
        text.append(f" ({s.regime_probability*100:.0f}%)  ")
        text.append(conf_bar + "  ")
        text.append(f"Stability: {s.regime_stability} bars  ")
        text.append("Flicker: ")
        text.append_text(Text.from_markup(flicker_str))
        text.append("  ")
        text.append_text(Text.from_markup(confirmed_str))
        text.append("  ")
        text.append_text(Text.from_markup(mode_str))

        return Panel(text, title="[bold] REGIME [/bold]", border_style=color)

    def _portfolio_panel(self, s: DashboardState) -> Panel:
        dd   = s.peak_equity - s.equity
        dd_p = (dd / s.peak_equity * 100) if s.peak_equity else 0.0
        pnl_color = "green" if s.daily_pnl >= 0 else "red"
        pnl_sign  = "+" if s.daily_pnl >= 0 else ""
        alloc_bar = _bar(s.allocation_pct / 100, 1.0, width=8)

        text = Text()
        text.append(f" Equity: ${s.equity:,.2f}")
        text.append("  |  Daily P&L: ")
        text.append(
            f"{pnl_sign}${s.daily_pnl:,.2f} ({pnl_sign}{s.daily_pnl_pct:.2f}%)",
            style=f"bold {pnl_color}",
        )
        text.append(f"  |  Drawdown: {dd_p:.2f}%")
        text.append(f"\n Allocation: ")
        text.append(f"{s.allocation_pct:.0f}% ", style="cyan")
        text.append(alloc_bar)
        text.append(f"  Leverage: {s.leverage:.2f}x")
        text.append(f"  Cash: ${s.cash:,.2f}")

        return Panel(text, title="[bold] PORTFOLIO [/bold]", border_style="cyan")

    def _positions_panel(self, s: DashboardState) -> Panel:
        tbl = Table(
            show_header=True, header_style="bold cyan",
            show_lines=False, padding=(0, 1),
            expand=True,
        )
        for col, just in [
            ("Symbol", "left"), ("Side", "left"), ("Qty", "right"),
            ("Entry", "right"), ("Price", "right"),
            ("PnL%", "right"), ("Weight%", "right"),
            ("Stop", "right"), ("Age", "right"),
        ]:
            tbl.add_column(col, justify=just)

        for p in s.positions:
            pnl_pct    = p.get("pnl_pct", 0.0)
            pnl_color  = "green" if pnl_pct >= 0 else "red"
            pnl_str    = f"[{pnl_color}]{pnl_pct:+.2f}%[/{pnl_color}]"
            hold_h     = p.get("hold_hours", 0)
            age_str    = f"{hold_h:.0f}h" if hold_h < 72 else f"{hold_h/24:.0f}d"
            stop       = p.get("stop")
            stop_str   = f"${stop:.2f}" if stop else "--"
            tbl.add_row(
                str(p.get("symbol", "")),
                str(p.get("side", "LONG")),
                str(int(p.get("qty", 0))),
                f"${p.get('entry_price', 0):.2f}",
                f"${p.get('current_price', 0):.2f}",
                pnl_str,
                f"{p.get('weight', 0)*100:.1f}",
                stop_str,
                age_str,
            )

        if not s.positions:
            return Panel("[dim]No open positions[/dim]", title="[bold] POSITIONS [/bold]")
        return Panel(tbl, title=f"[bold] POSITIONS ({len(s.positions)}) [/bold]")

    def _signals_panel(self, signals: list[str]) -> Panel:
        if not signals:
            body = Text("[dim]No signals yet[/dim]")
        else:
            body = Text("\n".join(signals[:self.max_signals]))
        return Panel(body, title="[bold] RECENT SIGNALS [/bold]")

    def _risk_panel(self, s: DashboardState) -> Panel:
        daily_bar  = _risk_bar(s.daily_dd_pct, s.daily_dd_limit_pct)
        peak_bar   = _risk_bar(s.peak_dd_pct,  s.peak_dd_limit_pct)
        cb_color   = {"NORMAL": "green", "REDUCED": "yellow", "HALTED": "bold red"}.get(
            s.circuit_breaker, "white"
        )
        cb_str = f"[{cb_color}]{s.circuit_breaker}[/{cb_color}]"

        text = Text()
        text.append(f" Daily DD:  {s.daily_dd_pct:.2f}% / {s.daily_dd_limit_pct:.1f}%  ")
        text.append_text(Text.from_markup(daily_bar))
        text.append("\n")
        text.append(f" Peak DD:   {s.peak_dd_pct:.2f}% / {s.peak_dd_limit_pct:.1f}%   ")
        text.append_text(Text.from_markup(peak_bar))
        text.append("\n Circuit Breaker: ")
        text.append_text(Text.from_markup(cb_str))

        return Panel(text, title="[bold] RISK STATUS [/bold]", border_style=cb_color)

    def _system_panel(self, s: DashboardState) -> Panel:
        data_str  = "[green]OK[/green]"  if s.data_feed_ok else "[red]DOWN[/red]"
        api_str   = (
            f"[green]OK[/green] {s.api_latency_ms:.0f}ms"
            if s.api_ok else "[red]LOST[/red]"
        )
        hmm_str   = (
            f"[green]{s.hmm_age_days:.1f}d ago[/green]"
            if s.hmm_age_days < 7
            else f"[red]{s.hmm_age_days:.1f}d ago (STALE)[/red]"
        )
        elapsed   = ""
        if s.session_start:
            secs = int((datetime.now(timezone.utc) - s.session_start).total_seconds())
            h, m = divmod(secs // 60, 60)
            elapsed = f"  |  Session: {h}h{m:02d}m"

        text = Text()
        text.append(f" Data: ")
        text.append_text(Text.from_markup(data_str))
        text.append(f"  |  API: ")
        text.append_text(Text.from_markup(api_str))
        text.append(f"  |  HMM: ")
        text.append_text(Text.from_markup(hmm_str))
        text.append(f"  |  Bars: {s.session_bars}{elapsed}")

        return Panel(text, title="[bold] SYSTEM [/bold]", border_style="dim")

    # ------------------------------------------------------------------
    # Plain-text fallback
    # ------------------------------------------------------------------

    def _plain_print(self, s: DashboardState) -> None:
        now = datetime.now(timezone.utc).strftime("%H:%M:%S")
        dd  = (s.peak_equity - s.equity) / s.peak_equity * 100 if s.peak_equity else 0
        print(
            f"\n[{now}] {s.regime_label} ({s.regime_probability*100:.0f}%)"
            f"  equity=${s.equity:,.0f}  daily_pnl={s.daily_pnl:+,.0f}"
            f"  dd={dd:.2f}%  CB={s.circuit_breaker}"
        )
        for p in s.positions:
            print(f"  {p.get('symbol'):6s}  qty={p.get('qty',0)}"
                  f"  pnl={p.get('pnl_pct',0):+.2f}%"
                  f"  stop={p.get('stop','--')}")


# =============================================================================
# Helpers
# =============================================================================

def _bar(value: float, maximum: float, width: int = 10) -> str:
    """Render a plain Unicode progress bar string."""
    frac   = max(0.0, min(1.0, value / maximum if maximum else 0))
    filled = int(round(frac * width))
    return "[" + "=" * filled + " " * (width - filled) + "]"


def _risk_bar(value: float, limit: float, width: int = 12) -> str:
    """
    Render a colour-coded risk bar.
    Green < 50% limit | Yellow 50-80% | Red > 80%.
    Returns a Rich markup string.
    """
    frac = max(0.0, min(1.0, value / limit if limit else 0))
    filled = int(round(frac * width))
    bar = "=" * filled + " " * (width - filled)

    if frac < 0.50:
        color = "green"
    elif frac < 0.80:
        color = "yellow"
    else:
        color = "red"

    return f"[{color}][{bar}][/{color}]"
