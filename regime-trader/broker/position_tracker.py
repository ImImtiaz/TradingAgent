"""
position_tracker.py -- Real-time position tracking and portfolio state.

Responsibilities
----------------
* Maintain a local mirror of all open positions, kept in sync with the
  Alpaca broker via both REST (sync()) and WebSocket (TradingStream fills).
* Compute PortfolioState for the RiskManager after every fill or price tick.
* Update the CircuitBreaker on equity changes so it can fire independently
  of the HMM.
* Track per-position metadata not available from the broker: entry time,
  regime at entry, stop level, holding period.

WebSocket fill architecture
-----------------------------
start_fill_stream() spawns a daemon thread running TradingStream.run().
That thread receives TradeUpdate events asynchronously and calls
_on_trade_update(), which updates internal state and notifies the
CircuitBreaker.  No asyncio is exposed to callers -- the interface is
fully synchronous.

Reconciliation at startup
---------------------------
sync() fetches the current broker positions and reconciles them against
the local registry.  Positions that exist at the broker but not locally
are imported with estimated entry metadata.  Positions that exist locally
but not at the broker are purged.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd

from broker.alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional SDK streaming import (daemon thread only)
# ---------------------------------------------------------------------------

try:
    from alpaca.trading.stream import TradingStream
    _STREAM_AVAILABLE = True
except ImportError:
    _STREAM_AVAILABLE = False
    logger.warning("alpaca.trading.stream not available -- fill stream disabled")

try:
    from core.risk_manager import CircuitBreaker, PortfolioState, Position as RMPosition
    _RM_AVAILABLE = True
except ImportError:
    _RM_AVAILABLE = False


# =============================================================================
# Data types
# =============================================================================


@dataclass
class PositionDetail:
    """
    Extended snapshot of a single open position.

    Includes broker-reported fields plus local metadata (entry time,
    stop level, regime at entry, holding period).
    """
    symbol:            str
    qty:               float            # shares (positive = long)
    avg_entry_price:   float
    current_price:     float
    market_value:      float            # qty * current_price
    cost_basis:        float            # qty * avg_entry_price
    unrealized_pnl:    float            # market_value - cost_basis
    unrealized_pnl_pct: float          # unrealized_pnl / cost_basis * 100
    weight:            float            # market_value / total_equity
    side:              str              # "long" | "short"

    # Local metadata
    entry_time:        Optional[datetime] = None
    stop_level:        Optional[float]    = None    # current stop-loss price
    regime_at_entry:   str               = "UNKNOWN"
    regime_current:    str               = "UNKNOWN"

    @property
    def holding_bars(self) -> int:
        """Approximate holding period in calendar days since entry."""
        if self.entry_time is None:
            return 0
        return (datetime.now(timezone.utc) - self.entry_time).days


# Alias for backward compat with callers that used the old name
PositionSnapshot = PositionDetail


@dataclass
class PortfolioSnapshot:
    """Aggregate portfolio view at a point in time."""
    timestamp:      datetime
    equity:         float
    cash:           float
    gross_exposure: float               # sum |market_value|
    net_exposure:   float               # sum signed market_value
    leverage:       float               # gross_exposure / equity
    positions:      list[PositionDetail] = field(default_factory=list)
    daily_pnl:      float               = 0.0
    total_pnl:      float               = 0.0


# =============================================================================
# PositionTracker
# =============================================================================


class PositionTracker:
    """
    Real-time position tracking with WebSocket fill notifications.

    Parameters
    ----------
    client : AlpacaClient
        Authenticated Alpaca REST client.
    circuit_breaker : CircuitBreaker | None
        If provided, equity is pushed to the circuit breaker on every fill.
    on_fill : callable | None
        Optional callback ``(symbol, qty, price, side) -> None`` invoked
        after each confirmed fill.
    """

    def __init__(
        self,
        client:          AlpacaClient,
        circuit_breaker: object = None,      # CircuitBreaker | None
        on_fill:         Optional[Callable]  = None,
    ) -> None:
        self.client          = client
        self.circuit_breaker = circuit_breaker
        self._on_fill_cb     = on_fill

        self._positions: dict[str, PositionDetail] = {}
        self._snapshot:  Optional[PortfolioSnapshot] = None
        self._daily_start_equity: float = 0.0
        self._lock = threading.Lock()

        # Stream state
        self._stream:        Optional[object]            = None
        self._stream_thread: Optional[threading.Thread]  = None
        self._stream_active: bool                        = False

    # ------------------------------------------------------------------
    # Public API -- synchronous
    # ------------------------------------------------------------------

    def sync(self, prices: Optional[dict[str, float]] = None) -> PortfolioSnapshot:
        """
        Fetch latest positions and account state from the broker and
        rebuild internal state.  Call at startup and periodically to
        reconcile against the authoritative broker view.

        Parameters
        ----------
        prices : dict[str, float] | None
            Price overrides (symbol -> price).  If None, uses
            broker-reported current_price.

        Returns
        -------
        PortfolioSnapshot
        """
        try:
            account    = self.client.get_account()
            equity     = float(account.equity)
            cash       = float(account.cash)
            bp_raw     = self.client.get_all_positions()
        except Exception as exc:
            logger.error("PositionTracker.sync failed: %s", exc)
            if self._snapshot:
                return self._snapshot
            raise

        broker_symbols = set()
        with self._lock:
            for pos in bp_raw:
                sym          = str(pos.symbol)
                broker_symbols.add(sym)
                override     = (prices or {}).get(sym)
                current_price = float(override or pos.current_price or pos.avg_entry_price)
                avg_entry    = float(pos.avg_entry_price)
                qty          = float(pos.qty)

                # Preserve local metadata if position already tracked
                existing = self._positions.get(sym)
                entry_time       = existing.entry_time       if existing else datetime.now(timezone.utc)
                stop_level       = existing.stop_level       if existing else None
                regime_at_entry  = existing.regime_at_entry  if existing else "UNKNOWN"
                regime_current   = existing.regime_current   if existing else "UNKNOWN"

                self._positions[sym] = _build_detail(
                    symbol        = sym,
                    qty           = qty,
                    avg_entry     = avg_entry,
                    current_price = current_price,
                    equity        = equity,
                    entry_time    = entry_time,
                    stop_level    = stop_level,
                    regime_at_entry = regime_at_entry,
                    regime_current  = regime_current,
                )

            # Remove stale positions (closed at broker but still local)
            stale = set(self._positions) - broker_symbols
            for sym in stale:
                logger.info("PositionTracker: purging closed position %s", sym)
                del self._positions[sym]

            snapshot = _build_portfolio_snapshot(
                equity    = equity,
                cash      = cash,
                positions = list(self._positions.values()),
                daily_pnl = equity - self._daily_start_equity if self._daily_start_equity else 0.0,
            )
            self._snapshot = snapshot

        if self._daily_start_equity == 0.0:
            self._daily_start_equity = equity

        logger.debug(
            "PositionTracker.sync: equity=$%.2f  positions=%d",
            equity, len(self._positions),
        )
        return snapshot

    def reset_daily(self) -> None:
        """Reset the daily P&L baseline.  Call at market open."""
        try:
            self._daily_start_equity = self.client.get_equity()
        except Exception:
            self._daily_start_equity = self._snapshot.equity if self._snapshot else 0.0

    def update_position_meta(
        self,
        symbol:          str,
        stop_level:      Optional[float] = None,
        regime_current:  str             = "",
    ) -> None:
        """
        Update mutable per-position metadata (stop level, current regime).

        Parameters
        ----------
        symbol         : Symbol to update.
        stop_level     : New stop-loss price (only accepted if provided).
        regime_current : Latest HMM regime label.
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos is None:
                return
            if stop_level is not None:
                pos.stop_level = stop_level
            if regime_current:
                pos.regime_current = regime_current

    def record_entry(
        self,
        symbol:         str,
        entry_price:    float,
        stop_level:     float,
        regime:         str,
        entry_time:     Optional[datetime] = None,
    ) -> None:
        """
        Record entry metadata for a newly opened position.
        Call immediately after a fill is confirmed.
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos is None:
                return
            pos.avg_entry_price  = entry_price
            pos.stop_level       = stop_level
            pos.regime_at_entry  = regime
            pos.regime_current   = regime
            pos.entry_time       = entry_time or datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    def get_current_weights(self) -> dict[str, float]:
        """Return symbol -> weight fraction of equity."""
        with self._lock:
            return {sym: pos.weight for sym, pos in self._positions.items()}

    def get_open_positions(self) -> dict[str, float]:
        """Return symbol -> notional market value (USD)."""
        with self._lock:
            return {sym: pos.market_value for sym, pos in self._positions.items()}

    def get_position(self, symbol: str) -> Optional[PositionDetail]:
        """Return PositionDetail for ``symbol``, or None if flat."""
        with self._lock:
            return self._positions.get(symbol)

    def is_flat(self, symbol: str) -> bool:
        """Return True if no position is held for ``symbol``."""
        with self._lock:
            return symbol not in self._positions

    def get_equity(self) -> float:
        """Return portfolio equity from the last sync."""
        with self._lock:
            return self._snapshot.equity if self._snapshot else 0.0

    def get_pnl_summary(self) -> dict[str, float]:
        """
        Return a dict with unrealized_pnl, daily_pnl, total_pnl,
        gross_exposure, net_exposure, leverage.
        """
        with self._lock:
            if self._snapshot is None:
                return {k: 0.0 for k in [
                    "unrealized_pnl", "daily_pnl", "total_pnl",
                    "gross_exposure", "net_exposure", "leverage",
                ]}
            s = self._snapshot
            upnl = sum(p.unrealized_pnl for p in s.positions)
            return {
                "unrealized_pnl": upnl,
                "daily_pnl":      s.daily_pnl,
                "total_pnl":      s.total_pnl,
                "gross_exposure": s.gross_exposure,
                "net_exposure":   s.net_exposure,
                "leverage":       s.leverage,
            }

    def as_dataframe(self) -> pd.DataFrame:
        """Return current positions as a tidy DataFrame."""
        with self._lock:
            rows = [
                {
                    "symbol":             p.symbol,
                    "qty":                p.qty,
                    "avg_entry_price":    p.avg_entry_price,
                    "current_price":      p.current_price,
                    "market_value":       p.market_value,
                    "unrealized_pnl":     p.unrealized_pnl,
                    "unrealized_pnl_pct": p.unrealized_pnl_pct,
                    "weight":             p.weight,
                    "stop_level":         p.stop_level,
                    "regime_at_entry":    p.regime_at_entry,
                    "regime_current":     p.regime_current,
                    "holding_bars":       p.holding_bars,
                }
                for p in self._positions.values()
            ]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("symbol")

    def get_portfolio_state(self) -> object:
        """
        Build a PortfolioState (for RiskManager.validate_signal) from the
        current tracker snapshot.

        Returns None if risk_manager types are unavailable.
        """
        if not _RM_AVAILABLE:
            return None

        with self._lock:
            snap = self._snapshot
            if snap is None:
                return None

            # Convert PositionDetail -> RMPosition
            rm_positions: dict[str, RMPosition] = {}
            for sym, p in self._positions.items():
                rm_positions[sym] = RMPosition(
                    symbol       = sym,
                    shares       = int(p.qty),
                    avg_cost     = p.avg_entry_price,
                    market_price = p.current_price,
                    market_value = p.market_value,
                    stop_loss    = p.stop_level or 0.0,
                )

            cb_status = "NORMAL"
            if self.circuit_breaker is not None:
                cb_status = self.circuit_breaker.check().value

        return PortfolioState(
            equity                 = snap.equity,
            cash                   = snap.cash,
            buying_power           = snap.equity,   # simplified; use client.get_buying_power() for live
            positions              = rm_positions,
            daily_pnl              = snap.daily_pnl,
            weekly_pnl             = 0.0,           # maintained externally
            peak_equity            = snap.equity,   # maintained externally
            drawdown               = 0.0,           # maintained by CircuitBreaker
            circuit_breaker_status = cb_status,
            flicker_rate           = 0.0,           # provided by HMMEngine externally
        )

    # ------------------------------------------------------------------
    # WebSocket fill stream
    # ------------------------------------------------------------------

    def start_fill_stream(self) -> None:
        """
        Open a TradingStream WebSocket and subscribe to trade updates.
        Runs in a daemon thread so the main thread is never blocked.
        """
        if not _STREAM_AVAILABLE:
            logger.warning("start_fill_stream: TradingStream not available")
            return
        if self._stream_active:
            logger.warning("start_fill_stream: stream already running")
            return

        api_key    = self.client._api_key
        secret_key = self.client._secret_key
        paper      = self.client._paper

        stream = TradingStream(
            api_key    = api_key,
            secret_key = secret_key,
            paper      = paper,
        )

        async def _handler(update):
            await self._on_trade_update(update)

        stream.subscribe_trade_updates(_handler)
        self._stream = stream

        def _run():
            logger.info("Fill stream: starting TradingStream thread")
            try:
                stream.run()
            except Exception as exc:
                logger.error("Fill stream error: %s", exc)
            finally:
                self._stream_active = False
                logger.info("Fill stream: thread exited")

        self._stream_thread = threading.Thread(target=_run, daemon=True, name="FillStream")
        self._stream_active = True
        self._stream_thread.start()
        logger.info("Fill stream: daemon thread started")

    def stop_fill_stream(self) -> None:
        """Gracefully shut down the fill WebSocket stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                logger.info("Fill stream: stop signal sent")
            except Exception as exc:
                logger.warning("Fill stream stop error: %s", exc)
        self._stream_active = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _on_trade_update(self, update) -> None:
        """
        Handle incoming TradeUpdate from TradingStream.

        Recognised events: "fill", "partial_fill", "canceled", "replaced".
        """
        event  = str(getattr(update, "event", "")).lower()
        order  = getattr(update, "order", None)
        if order is None:
            return

        symbol = str(getattr(order, "symbol", "?"))

        if event in ("fill", "partial_fill"):
            fill_price = float(getattr(update, "price", 0) or 0)
            fill_qty   = float(getattr(update, "qty",   0) or 0)
            side       = str(getattr(order, "side", "")).lower()

            logger.info(
                "FILL [%s]: %s x%.0f @ $%.2f", event, symbol, fill_qty, fill_price
            )

            # Re-sync positions from broker to get authoritative state
            try:
                self.sync()
            except Exception as exc:
                logger.warning("sync after fill failed: %s", exc)

            # Notify circuit breaker of new equity
            if self.circuit_breaker is not None:
                equity = self.get_equity()
                if equity > 0:
                    try:
                        self.circuit_breaker.update(
                            equity         = equity,
                            regime         = "UNKNOWN",
                            positions_open = list(self._positions.keys()),
                        )
                    except Exception as exc:
                        logger.warning("circuit_breaker.update failed: %s", exc)

            # Call user callback
            if self._on_fill_cb:
                try:
                    self._on_fill_cb(symbol, fill_qty, fill_price, side)
                except Exception as exc:
                    logger.warning("on_fill callback error: %s", exc)

        elif event in ("canceled", "cancelled", "expired"):
            logger.info("Order %s for %s: %s", getattr(order, "id", "?"), symbol, event)


# =============================================================================
# Module-level helpers
# =============================================================================


def _build_detail(
    symbol:          str,
    qty:             float,
    avg_entry:       float,
    current_price:   float,
    equity:          float,
    entry_time:      Optional[datetime] = None,
    stop_level:      Optional[float]    = None,
    regime_at_entry: str                = "UNKNOWN",
    regime_current:  str                = "UNKNOWN",
) -> PositionDetail:
    """Construct a PositionDetail from raw values."""
    market_value    = qty * current_price
    cost_basis      = qty * avg_entry
    upnl            = market_value - cost_basis
    upnl_pct        = (upnl / cost_basis * 100.0) if cost_basis != 0 else 0.0
    weight          = market_value / equity if equity > 0 else 0.0
    side            = "long" if qty >= 0 else "short"

    return PositionDetail(
        symbol            = symbol,
        qty               = qty,
        avg_entry_price   = avg_entry,
        current_price     = current_price,
        market_value      = market_value,
        cost_basis        = cost_basis,
        unrealized_pnl    = upnl,
        unrealized_pnl_pct = upnl_pct,
        weight            = weight,
        side              = side,
        entry_time        = entry_time,
        stop_level        = stop_level,
        regime_at_entry   = regime_at_entry,
        regime_current    = regime_current,
    )


def _build_portfolio_snapshot(
    equity:    float,
    cash:      float,
    positions: list[PositionDetail],
    daily_pnl: float = 0.0,
) -> PortfolioSnapshot:
    """Aggregate position details into a PortfolioSnapshot."""
    gross = sum(abs(p.market_value) for p in positions)
    net   = sum(p.market_value      for p in positions)
    lev   = gross / equity if equity > 0 else 0.0
    total = sum(p.unrealized_pnl    for p in positions)
    return PortfolioSnapshot(
        timestamp      = datetime.now(timezone.utc),
        equity         = equity,
        cash           = cash,
        gross_exposure = gross,
        net_exposure   = net,
        leverage       = lev,
        positions      = positions,
        daily_pnl      = daily_pnl,
        total_pnl      = total,
    )
