"""
order_executor.py -- Order placement, modification, and cancellation.

Translates Signal objects from the strategy layer into Alpaca bracket or
limit orders, handles fill-or-cancel logic, and records every execution
attempt with a unique trade_id that links:

    Signal -> RiskDecision -> submitted Order -> confirmed Fill

Execution flow for submit_order()
-----------------------------------
1. Compute share quantity from signal.position_size_pct + equity.
2. Submit a LIMIT order at entry_price +/- 0.1% (buy above, sell below).
3. Schedule a 30-second cancel timer via threading.Timer.
4. If still unfilled after 30s AND retry_at_market=True, resubmit as market.
5. Record fill with RiskManager.record_fill(symbol).

Priority ordering (execute() method)
--------------------------------------
CLOSE > SELL > REBALANCE > BUY
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SDK imports
# ---------------------------------------------------------------------------

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.models import Order

from broker.alpaca_client import AlpacaClient
from core.risk_manager import RiskManager

# ---------------------------------------------------------------------------
# Signal types -- use the implemented Signal from regime_strategies as primary.
# Keep a minimal TradeSignal compat type for callers using the old interface.
# ---------------------------------------------------------------------------

try:
    from core.regime_strategies import Direction, Signal
except ImportError:
    Signal = None       # type: ignore[assignment,misc]
    Direction = None    # type: ignore[assignment,misc]


class SignalAction(Enum):
    """Execution intent for a single symbol (old-style interface)."""
    BUY       = auto()
    SELL      = auto()
    HOLD      = auto()
    CLOSE     = auto()
    REBALANCE = auto()


@dataclass
class TradeSignal:
    """
    Minimal trade signal for legacy / signal_generator callers.
    New code should pass Signal objects from core.regime_strategies directly.
    """
    symbol:        str
    action:        SignalAction
    target_weight: float
    confidence:    float
    rationale:     str
    stop_price:    Optional[float] = None
    limit_price:   Optional[float] = None
    regime:        object          = None   # lazy reference


# ---------------------------------------------------------------------------
# ExecutionResult
# ---------------------------------------------------------------------------


class ExecutionStatus(Enum):
    SUBMITTED = auto()
    FILLED    = auto()
    REJECTED  = auto()
    CANCELLED = auto()
    ERROR     = auto()


@dataclass
class ExecutionResult:
    """Record of one order submission attempt."""
    trade_id:         str              # UUID4 generated at call time
    symbol:           str
    status:           ExecutionStatus
    order:            Optional[Order]  # None if rejected before submit
    filled_qty:       float = 0.0
    filled_avg_price: float = 0.0
    error_message:    str   = ""

    # Back-links for auditability
    signal:           object = None    # original Signal or TradeSignal
    risk_decision:    object = None    # RiskDecision from risk_manager


# =============================================================================
# OrderExecutor
# =============================================================================

_LIMIT_SLIP_FRAC  = 0.001   # 0.1 % added to buy / subtracted from sell
_CANCEL_DELAY_S   = 30.0    # seconds before auto-cancelling unfilled limit
_PRIORITY: dict[SignalAction, int] = {
    SignalAction.CLOSE:     0,
    SignalAction.SELL:      1,
    SignalAction.REBALANCE: 2,
    SignalAction.BUY:       3,
    SignalAction.HOLD:      99,
}


class OrderExecutor:
    """
    Converts Signal / TradeSignal objects into Alpaca orders.

    Parameters
    ----------
    client : AlpacaClient
        Authenticated Alpaca wrapper.
    risk_manager : RiskManager
        Used to record fills and enforce live risk state.
    use_limit_orders : bool
        True (default) -> submit limit orders at price +/- 0.1%.
        False -> submit market orders.
    retry_at_market : bool
        If True, resubmit as market after cancel_delay_s elapses.
    cancel_delay_s : float
        Seconds before auto-cancelling an unfilled limit (default 30).
    max_retries : int
        Retry budget on transient API errors (default 3).
    """

    def __init__(
        self,
        client:           AlpacaClient,
        risk_manager:     Optional[RiskManager] = None,
        use_limit_orders: bool                  = True,
        retry_at_market:  bool                  = False,
        cancel_delay_s:   float                 = _CANCEL_DELAY_S,
        max_retries:      int                   = 3,
    ) -> None:
        self.client           = client
        self.risk_manager     = risk_manager
        self.use_limit_orders = use_limit_orders
        self.retry_at_market  = retry_at_market
        self.cancel_delay_s   = cancel_delay_s
        self.max_retries      = max_retries

        # order_id -> Order (pending, not yet confirmed filled)
        self._pending: dict[str, Order] = {}
        # order_id -> threading.Timer (auto-cancel timers)
        self._timers:  dict[str, threading.Timer] = {}
        # symbol -> stop order_id (for modify_stop)
        self._stop_orders: dict[str, str] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Primary API (Signal-based)
    # ------------------------------------------------------------------

    def submit_order(
        self,
        signal,                          # Signal from regime_strategies
        equity:          float,
        price:           Optional[float] = None,
        risk_decision:   object          = None,
    ) -> ExecutionResult:
        """
        Submit a limit or market order for one Signal.

        Parameters
        ----------
        signal      : Signal from StrategyOrchestrator.
        equity      : Current portfolio equity (USD) for quantity computation.
        price       : Current market price; defaults to signal.entry_price.
        risk_decision : Optional RiskDecision for audit linkage.

        Returns
        -------
        ExecutionResult
        """
        trade_id = _new_trade_id()
        price    = price or float(getattr(signal, "entry_price", 0) or 0)

        if price <= 0:
            return ExecutionResult(
                trade_id      = trade_id,
                symbol        = signal.symbol,
                status        = ExecutionStatus.REJECTED,
                order         = None,
                error_message = "price <= 0",
                signal        = signal,
                risk_decision = risk_decision,
            )

        qty  = self._weight_to_qty(signal.symbol, signal.position_size_pct, equity, price)
        if qty <= 0:
            return ExecutionResult(
                trade_id      = trade_id,
                symbol        = signal.symbol,
                status        = ExecutionStatus.REJECTED,
                order         = None,
                error_message = f"computed qty={qty} -- too small",
                signal        = signal,
                risk_decision = risk_decision,
            )

        side        = OrderSide.BUY    # system is always-long
        limit_price = price * (1.0 + _LIMIT_SLIP_FRAC) if self.use_limit_orders else None

        result = self._submit_with_retry(
            trade_id    = trade_id,
            symbol      = signal.symbol,
            qty         = qty,
            side        = side,
            limit_price = limit_price,
        )
        result.signal        = signal
        result.risk_decision = risk_decision

        if result.status in (ExecutionStatus.SUBMITTED, ExecutionStatus.FILLED):
            if result.order and self.use_limit_orders:
                self._schedule_cancel(str(result.order.id), signal.symbol, price)
            if self.risk_manager:
                self.risk_manager.record_fill(signal.symbol)

        return result

    def submit_bracket_order(
        self,
        signal,                           # Signal from regime_strategies
        equity:          float,
        price:           Optional[float] = None,
        risk_decision:   object          = None,
    ) -> ExecutionResult:
        """
        Submit a bracket (entry + stop-loss + optional take-profit) order.

        Uses signal.stop_loss for the stop leg and signal.take_profit
        (if set) for the profit target.  The entry is a limit order at
        price +/- 0.1%.

        Returns
        -------
        ExecutionResult
        """
        trade_id = _new_trade_id()
        price    = price or float(getattr(signal, "entry_price", 0) or 0)
        stop     = float(getattr(signal, "stop_loss", 0) or 0)
        tp       = getattr(signal, "take_profit", None)
        if tp:
            tp = float(tp)

        if price <= 0 or stop <= 0:
            return ExecutionResult(
                trade_id      = trade_id,
                symbol        = signal.symbol,
                status        = ExecutionStatus.REJECTED,
                order         = None,
                error_message = f"invalid price={price} or stop={stop}",
                signal        = signal,
                risk_decision = risk_decision,
            )

        qty         = self._weight_to_qty(signal.symbol, signal.position_size_pct, equity, price)
        if qty <= 0:
            return ExecutionResult(
                trade_id      = trade_id,
                symbol        = signal.symbol,
                status        = ExecutionStatus.REJECTED,
                order         = None,
                error_message = f"computed qty={qty}",
                signal        = signal,
                risk_decision = risk_decision,
            )

        limit_price = price * (1.0 + _LIMIT_SLIP_FRAC)

        try:
            order = self.client.submit_bracket_order(
                symbol            = signal.symbol,
                qty               = qty,
                side              = OrderSide.BUY,
                limit_price       = limit_price,
                stop_price        = stop,
                take_profit_price = tp,
                time_in_force     = TimeInForce.DAY,
                client_order_id   = trade_id,
            )
            logger.info(
                "BRACKET order %s: %s x%d @ limit=%.2f stop=%.2f tp=%s",
                trade_id, signal.symbol, qty, limit_price, stop,
                f"{tp:.2f}" if tp else "none",
            )
            with self._lock:
                self._pending[str(order.id)] = order
            if self.risk_manager:
                self.risk_manager.record_fill(signal.symbol)
            result = ExecutionResult(
                trade_id = trade_id, symbol = signal.symbol,
                status   = ExecutionStatus.SUBMITTED, order = order,
                signal   = signal, risk_decision = risk_decision,
            )
        except Exception as exc:
            logger.error("BRACKET order failed [%s]: %s", signal.symbol, exc)
            result = ExecutionResult(
                trade_id      = trade_id, symbol = signal.symbol,
                status        = ExecutionStatus.ERROR, order = None,
                error_message = str(exc), signal = signal,
                risk_decision = risk_decision,
            )

        return result

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """
        Tighten the stop-loss on an open position.

        Rules:
        - Only TIGHTEN (move stop UP for long positions).
        - Widens are silently ignored and return False.
        - Searches open orders for a stop or stop-limit order on ``symbol``.

        Parameters
        ----------
        symbol   : Symbol to modify.
        new_stop : New stop price (must be > current stop for long positions).

        Returns
        -------
        bool
            True if stop was successfully modified.
        """
        try:
            open_orders = self.client.get_open_orders()
        except Exception as exc:
            logger.error("modify_stop: failed to fetch orders: %s", exc)
            return False

        stop_orders = [
            o for o in open_orders
            if o.symbol == symbol
            and str(getattr(o, "type", "")).lower() in ("stop", "stop_limit")
        ]

        if not stop_orders:
            logger.debug("modify_stop: no stop orders found for %s", symbol)
            return False

        modified = False
        for order in stop_orders:
            current = float(order.stop_price or 0)
            if current <= 0 or new_stop <= current:
                logger.debug(
                    "modify_stop: %s new_stop=%.2f <= current=%.2f -- skipping",
                    symbol, new_stop, current,
                )
                continue
            try:
                self.client.replace_order_stop(str(order.id), new_stop)
                logger.info(
                    "Stop tightened: %s %.2f -> %.2f", symbol, current, new_stop
                )
                with self._lock:
                    self._stop_orders[symbol] = str(order.id)
                modified = True
            except Exception as exc:
                logger.warning("modify_stop failed for %s: %s", symbol, exc)

        return modified

    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel a specific order and remove its cancel timer.

        Returns True if cancel was submitted successfully.
        """
        with self._lock:
            timer = self._timers.pop(order_id, None)
        if timer:
            timer.cancel()

        try:
            self.client.cancel_order(order_id)
            with self._lock:
                self._pending.pop(order_id, None)
            return True
        except Exception as exc:
            logger.warning("cancel_order %s failed: %s", order_id, exc)
            return False

    def cancel_all_open_orders(self) -> int:
        """Cancel all tracked pending orders. Returns count cancelled."""
        with self._lock:
            ids = list(self._pending.keys())
        count = 0
        for oid in ids:
            if self.cancel_order(oid):
                count += 1
        return count

    def close_position(self, symbol: str) -> ExecutionResult:
        """Submit a market order to fully close the position for ``symbol``."""
        trade_id = _new_trade_id()
        try:
            order = self.client.close_position(symbol)
            logger.info("CLOSE position %s (trade_id=%s)", symbol, trade_id)
            if self.risk_manager:
                self.risk_manager.record_fill(symbol)
            return ExecutionResult(
                trade_id = trade_id, symbol = symbol,
                status   = ExecutionStatus.SUBMITTED, order = order,
            )
        except Exception as exc:
            logger.error("close_position %s failed: %s", symbol, exc)
            return ExecutionResult(
                trade_id      = trade_id, symbol = symbol,
                status        = ExecutionStatus.ERROR, order = None,
                error_message = str(exc),
            )

    def close_all_positions(self) -> list[ExecutionResult]:
        """
        Close every open position via Alpaca's atomic close-all endpoint.
        Also cancels all pending orders before closing.
        """
        self.cancel_all_open_orders()
        results: list[ExecutionResult] = []
        try:
            responses = self.client.close_all_positions(cancel_orders=True)
            logger.warning("close_all_positions: closed %d positions", len(responses))
            for resp in responses:
                sym = getattr(resp, "symbol", "?")
                results.append(ExecutionResult(
                    trade_id = _new_trade_id(), symbol = sym,
                    status   = ExecutionStatus.SUBMITTED, order = None,
                ))
        except Exception as exc:
            logger.error("close_all_positions failed: %s", exc)
            results.append(ExecutionResult(
                trade_id      = _new_trade_id(), symbol = "ALL",
                status        = ExecutionStatus.ERROR, order = None,
                error_message = str(exc),
            ))
        return results

    def sync_pending_orders(self) -> None:
        """
        Poll Alpaca for the current status of all tracked pending orders.
        Removes filled/cancelled orders from the local registry.
        Call periodically (e.g., every 60 s) during live trading.
        """
        with self._lock:
            ids = list(self._pending.keys())

        for oid in ids:
            try:
                order = self.client.get_order_by_id(oid)
                status = str(getattr(order, "status", "")).lower()
                if status in ("filled", "canceled", "expired", "done_for_day"):
                    with self._lock:
                        self._pending.pop(oid, None)
                    logger.debug("Pending order %s resolved: %s", oid, status)
            except Exception as exc:
                logger.warning("sync_pending_orders: %s -> %s", oid, exc)

    # ------------------------------------------------------------------
    # Old execute() interface (TradeSignal-based)
    # ------------------------------------------------------------------

    def execute(
        self,
        signals: list[TradeSignal],
        equity:  float,
        prices:  dict[str, float],
    ) -> list[ExecutionResult]:
        """
        Execute a list of TradeSignal objects in priority order.

        CLOSE > SELL > REBALANCE > BUY.  HOLD signals are ignored.
        """
        ordered = self._sort_signals([s for s in signals if s.action != SignalAction.HOLD])
        results: list[ExecutionResult] = []

        for ts in ordered:
            price = prices.get(ts.symbol, 0.0)
            if price <= 0:
                results.append(ExecutionResult(
                    trade_id      = _new_trade_id(),
                    symbol        = ts.symbol,
                    status        = ExecutionStatus.REJECTED,
                    order         = None,
                    error_message = f"no price for {ts.symbol}",
                    signal        = ts,
                ))
                continue

            if ts.action == SignalAction.CLOSE:
                results.append(self.close_position(ts.symbol))
                continue

            qty = self._weight_to_qty(ts.symbol, ts.target_weight, equity, price)
            if qty <= 0:
                continue

            side = OrderSide.BUY if ts.action in (SignalAction.BUY, SignalAction.REBALANCE) else OrderSide.SELL
            limit = (ts.limit_price or price * (1.001 if side == OrderSide.BUY else 0.999))

            result = self._submit_with_retry(
                trade_id    = _new_trade_id(),
                symbol      = ts.symbol,
                qty         = qty,
                side        = side,
                limit_price = limit if self.use_limit_orders else None,
            )
            result.signal = ts
            if result.status in (ExecutionStatus.SUBMITTED, ExecutionStatus.FILLED):
                if result.order and self.use_limit_orders:
                    self._schedule_cancel(str(result.order.id), ts.symbol, price)
                if self.risk_manager:
                    self.risk_manager.record_fill(ts.symbol)
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _weight_to_qty(
        self, symbol: str, weight: float, equity: float, price: float
    ) -> int:
        """Convert a portfolio weight fraction to an integer share count."""
        if price <= 0 or equity <= 0:
            return 0
        return max(0, int(equity * weight / price))

    def _submit_with_retry(
        self,
        trade_id:    str,
        symbol:      str,
        qty:         int,
        side:        OrderSide,
        limit_price: Optional[float] = None,
    ) -> ExecutionResult:
        """
        Submit an order (limit or market) up to max_retries times on
        transient errors.  Returns ExecutionResult.
        """
        last_exc: Exception = RuntimeError("unreachable")
        for attempt in range(self.max_retries + 1):
            try:
                if limit_price and self.use_limit_orders:
                    order = self.client.submit_limit_order(
                        symbol          = symbol,
                        qty             = qty,
                        side            = side,
                        limit_price     = limit_price,
                        time_in_force   = TimeInForce.DAY,
                        client_order_id = trade_id,
                    )
                else:
                    order = self.client.submit_market_order(
                        symbol          = symbol,
                        qty             = qty,
                        side            = side,
                        time_in_force   = TimeInForce.DAY,
                        client_order_id = trade_id,
                    )
                logger.info(
                    "Order submitted: %s %s x%d @ %s (trade_id=%s)",
                    side.value, symbol, qty,
                    f"limit={limit_price:.2f}" if limit_price else "market",
                    trade_id,
                )
                with self._lock:
                    self._pending[str(order.id)] = order
                return ExecutionResult(
                    trade_id = trade_id, symbol = symbol,
                    status   = ExecutionStatus.SUBMITTED, order = order,
                )
            except Exception as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    break
                delay = 1.0 * (2 ** attempt)
                logger.warning(
                    "Order error (attempt %d/%d): %s -- retry in %.1fs",
                    attempt + 1, self.max_retries, exc, delay,
                )
                time.sleep(delay)

        logger.error("Order FAILED after %d attempts: %s", self.max_retries + 1, last_exc)
        return ExecutionResult(
            trade_id      = trade_id, symbol = symbol,
            status        = ExecutionStatus.ERROR, order = None,
            error_message = str(last_exc),
        )

    def _schedule_cancel(
        self,
        order_id: str,
        symbol:   str,
        price:    float,
    ) -> None:
        """
        Schedule an auto-cancel after cancel_delay_s seconds.
        If retry_at_market is True, resubmit as a market order on cancel.
        """
        def _cancel_cb():
            try:
                order = self.client.get_order_by_id(order_id)
                status = str(getattr(order, "status", "")).lower()
                if status in ("new", "partially_filled", "pending_new", "accepted"):
                    self.client.cancel_order(order_id)
                    logger.info(
                        "Auto-cancelled unfilled limit %s (%s) after %.0fs",
                        order_id, symbol, self.cancel_delay_s,
                    )
                    if self.retry_at_market:
                        qty = int(getattr(order, "qty", 0) or 0)
                        if qty > 0:
                            self._submit_with_retry(
                                trade_id    = _new_trade_id(),
                                symbol      = symbol,
                                qty         = qty,
                                side        = OrderSide(order.side),
                                limit_price = None,  # market
                            )
            except Exception as exc:
                logger.warning("Auto-cancel %s failed: %s", order_id, exc)
            finally:
                with self._lock:
                    self._timers.pop(order_id, None)
                    self._pending.pop(order_id, None)

        timer = threading.Timer(self.cancel_delay_s, _cancel_cb)
        timer.daemon = True
        timer.start()
        with self._lock:
            self._timers[order_id] = timer

    def _sort_signals(self, signals: list[TradeSignal]) -> list[TradeSignal]:
        """Sort by execution priority: CLOSE > SELL > REBALANCE > BUY."""
        return sorted(signals, key=lambda s: _PRIORITY.get(s.action, 99))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _new_trade_id() -> str:
    """Generate a compact UUID4 trade identifier."""
    return str(uuid.uuid4())
