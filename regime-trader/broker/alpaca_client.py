"""
alpaca_client.py -- Thin, typed wrapper around the Alpaca REST API (alpaca-py SDK).

Design constraints
------------------
* Credentials come from environment variables only -- never hardcoded.
* Paper trading is the DEFAULT; switching to live requires explicit operator
  confirmation via a typed phrase at startup.
* Every network call goes through _retry_call() which applies exponential
  backoff on transient errors (connection reset, rate-limit 429, server 5xx).
* A health check runs in __init__ to surface bad credentials early.

Environment variables
---------------------
ALPACA_API_KEY    -- Alpaca API key ID
ALPACA_SECRET_KEY -- Alpaca secret key
ALPACA_PAPER      -- "true" (default) or "false"
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SDK imports -- hard dependency
# ---------------------------------------------------------------------------

from alpaca.data import StockHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus, OrderClass
from alpaca.trading.models import TradeAccount as Account, Clock, Order, Position
from alpaca.trading.requests import (
    ClosePositionRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LIVE_CONFIRMATION_PHRASE = "YES I UNDERSTAND THE RISKS"

_TIMEFRAME_MAP: dict[str, TimeFrame] = {
    "1Min":   TimeFrame.Minute,
    "5Min":   TimeFrame(5, TimeFrameUnit.Minute),
    "15Min":  TimeFrame(15, TimeFrameUnit.Minute),
    "30Min":  TimeFrame(30, TimeFrameUnit.Minute),
    "1Hour":  TimeFrame.Hour,
    "4Hour":  TimeFrame(4, TimeFrameUnit.Hour),
    "1Day":   TimeFrame.Day,
    "1Week":  TimeFrame.Week,
    "1Month": TimeFrame.Month,
}

# HTTP status codes treated as transient (worth retrying)
_TRANSIENT_CODES = {429, 500, 502, 503, 504}


# =============================================================================
# AlpacaClient
# =============================================================================


class AlpacaClient:
    """
    Authenticated wrapper around the Alpaca trading and market-data REST APIs.

    Parameters
    ----------
    api_key : str | None
        Falls back to ``ALPACA_API_KEY`` env var.
    secret_key : str | None
        Falls back to ``ALPACA_SECRET_KEY`` env var.
    paper : bool | None
        True -> paper endpoint (default).  None -> read ``ALPACA_PAPER`` env var.
    check_connectivity : bool
        If True (default), run a health check in __init__ and raise on failure.
    max_retries : int
        Retry budget for each API call (default 3).
    base_delay : float
        Base backoff delay in seconds; doubles each retry (default 1.0).
    """

    def __init__(
        self,
        api_key:             Optional[str]  = None,
        secret_key:          Optional[str]  = None,
        paper:               Optional[bool] = None,
        check_connectivity:  bool           = True,
        max_retries:         int            = 3,
        base_delay:          float          = 1.0,
    ) -> None:
        self._api_key    = api_key    or os.getenv("ALPACA_API_KEY",    "")
        self._secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY", "")
        self._max_retries = max_retries
        self._base_delay  = base_delay

        if paper is None:
            env_val = os.getenv("ALPACA_PAPER", "true").lower()
            paper = env_val not in ("false", "0", "no")
        self._paper = paper

        # Live-trading confirmation gate
        if not self._paper:
            self._confirm_live_trading()

        # Build SDK clients
        self._trading = TradingClient(
            api_key    = self._api_key,
            secret_key = self._secret_key,
            paper      = self._paper,
        )
        self._data = StockHistoricalDataClient(
            api_key    = self._api_key,
            secret_key = self._secret_key,
        )

        mode = "PAPER" if self._paper else "LIVE"
        logger.info("AlpacaClient initialised (%s mode)", mode)

        if check_connectivity:
            self._health_check()

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account(self) -> Account:
        """Return current account details (equity, buying power, status)."""
        return self._retry(self._trading.get_account)

    def get_equity(self) -> float:
        """Return current portfolio equity in USD."""
        return float(self.get_account().equity)

    def get_buying_power(self) -> float:
        """Return available buying power in USD."""
        return float(self.get_account().buying_power)

    def get_available_margin(self) -> float:
        """
        Return usable margin in USD.

        For pattern-day-trader accounts: daytrading_buying_power / 4.
        For Reg-T accounts: buying_power / 2.
        Falls back to buying_power if the specific field is unavailable.
        """
        acc = self.get_account()
        try:
            dtbp = float(acc.daytrading_buying_power)
            if dtbp > 0:
                return dtbp / 4.0
        except (AttributeError, TypeError, ValueError):
            pass
        return float(acc.buying_power) / 2.0

    def is_market_open(self) -> bool:
        """Return True if the US equity market is currently open."""
        return bool(self.get_clock().is_open)

    def get_clock(self) -> Clock:
        """Return the Alpaca market clock (is_open, next_open, next_close)."""
        return self._retry(self._trading.get_clock)

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_all_positions(self) -> list[Position]:
        """Fetch all open positions."""
        return self._retry(self._trading.get_all_positions)

    # Alias used by existing callers
    get_positions = get_all_positions

    def get_position(self, symbol: str) -> Optional[Position]:
        """
        Return the open position for ``symbol``, or None if flat.
        """
        try:
            return self._retry(self._trading.get_open_position, symbol)
        except Exception as exc:
            msg = str(exc).lower()
            if "position does not exist" in msg or "404" in msg:
                return None
            raise

    def close_position(self, symbol: str) -> Order:
        """Submit a market order to close the entire position for ``symbol``."""
        req = ClosePositionRequest(percentage="1")
        return self._retry(self._trading.close_position, symbol, req)

    def close_all_positions(self, cancel_orders: bool = True) -> list:
        """Close all open positions.  Returns list of ClosePositionResponse objects."""
        return self._retry(self._trading.close_all_positions, cancel_orders=cancel_orders)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def submit_market_order(
        self,
        symbol:        str,
        qty:           float,
        side:          OrderSide,
        time_in_force: TimeInForce = TimeInForce.DAY,
        client_order_id: Optional[str] = None,
    ) -> Order:
        """Submit a market order."""
        kwargs: dict = dict(
            symbol        = symbol,
            qty           = qty,
            side          = side,
            time_in_force = time_in_force,
        )
        if client_order_id:
            kwargs["client_order_id"] = client_order_id
        req = MarketOrderRequest(**kwargs)
        return self._retry(self._trading.submit_order, req)

    def submit_limit_order(
        self,
        symbol:          str,
        qty:             float,
        side:            OrderSide,
        limit_price:     float,
        time_in_force:   TimeInForce     = TimeInForce.DAY,
        client_order_id: Optional[str]   = None,
    ) -> Order:
        """Submit a limit order."""
        kwargs: dict = dict(
            symbol        = symbol,
            qty           = qty,
            side          = side,
            limit_price   = round(limit_price, 2),
            time_in_force = time_in_force,
        )
        if client_order_id:
            kwargs["client_order_id"] = client_order_id
        req = LimitOrderRequest(**kwargs)
        return self._retry(self._trading.submit_order, req)

    def submit_bracket_order(
        self,
        symbol:          str,
        qty:             float,
        side:            OrderSide,
        limit_price:     float,
        stop_price:      float,
        take_profit_price: Optional[float]  = None,
        time_in_force:   TimeInForce        = TimeInForce.DAY,
        client_order_id: Optional[str]      = None,
    ) -> Order:
        """
        Submit a bracket (OCO) order: entry limit + stop-loss + optional take-profit.

        If ``take_profit_price`` is None the order becomes an OTO (one-triggers-other)
        entry + stop, which Alpaca treats as ``order_class="oto"``.
        """
        tp   = TakeProfitRequest(limit_price=round(take_profit_price, 2)) if take_profit_price else None
        sl   = StopLossRequest(stop_price=round(stop_price, 2))
        oclass = OrderClass.BRACKET if tp else OrderClass.OTO

        kwargs: dict = dict(
            symbol        = symbol,
            qty           = qty,
            side          = side,
            limit_price   = round(limit_price, 2),
            time_in_force = time_in_force,
            order_class   = oclass,
            stop_loss     = sl,
        )
        if tp:
            kwargs["take_profit"] = tp
        if client_order_id:
            kwargs["client_order_id"] = client_order_id

        req = LimitOrderRequest(**kwargs)
        return self._retry(self._trading.submit_order, req)

    def cancel_order(self, order_id: str) -> None:
        """Cancel an open order by its UUID string."""
        try:
            self._retry(self._trading.cancel_order_by_id, order_id)
            logger.info("Order %s cancelled.", order_id)
        except Exception as exc:
            logger.warning("Cancel order %s failed: %s", order_id, exc)

    def replace_order_stop(self, order_id: str, new_stop_price: float) -> Order:
        """
        Replace the stop price of an existing stop/stop-limit order.
        Used by modify_stop() in OrderExecutor.
        """
        req = ReplaceOrderRequest(stop_price=round(new_stop_price, 2))
        return self._retry(self._trading.replace_order_by_id, order_id, req)

    def get_open_orders(self) -> list[Order]:
        """Return all open (pending) orders."""
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        return self._retry(self._trading.get_orders, req)

    def get_order_history(
        self,
        status: str = "all",
        limit:  int = 100,
    ) -> list[Order]:
        """
        Return historical orders.

        Parameters
        ----------
        status : str
            "open", "closed", or "all" (default).
        limit : int
            Maximum number of orders to return.
        """
        status_map = {
            "open":   QueryOrderStatus.OPEN,
            "closed": QueryOrderStatus.CLOSED,
            "all":    QueryOrderStatus.ALL,
        }
        req = GetOrdersRequest(
            status = status_map.get(status, QueryOrderStatus.ALL),
            limit  = limit,
        )
        return self._retry(self._trading.get_orders, req)

    def get_order_by_id(self, order_id: str) -> Order:
        """Fetch a single order by its UUID."""
        return self._retry(self._trading.get_order_by_id, order_id)

    # ------------------------------------------------------------------
    # Market data (REST)
    # ------------------------------------------------------------------

    def get_bars(
        self,
        symbols:   list[str],
        timeframe: str             = "1Day",
        start:     Optional[str]   = None,
        end:       Optional[str]   = None,
        limit:     Optional[int]   = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV bars for one or more symbols.

        Returns
        -------
        pd.DataFrame
            MultiIndex (symbol, timestamp) with columns
            [open, high, low, close, volume].
        """
        tf = _TIMEFRAME_MAP.get(timeframe, TimeFrame.Day)
        kwargs: dict = dict(symbol_or_symbols=symbols, timeframe=tf)
        if start:
            kwargs["start"] = start
        if end:
            kwargs["end"] = end
        if limit:
            kwargs["limit"] = limit

        req = StockBarsRequest(**kwargs)
        bar_set = self._retry(self._data.get_stock_bars, req)
        df = bar_set.df

        # Normalise column names to lowercase
        df.columns = [c.lower() for c in df.columns]
        keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        return df[keep]

    def get_latest_quote(self, symbol: str) -> dict:
        """
        Return the latest NBBO quote for ``symbol``.

        Returns
        -------
        dict
            Keys: bid, ask, bid_size, ask_size.
        """
        req   = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        quotes = self._retry(self._data.get_stock_latest_quote, req)
        q     = quotes[symbol]
        return {
            "bid":      float(q.bid_price),
            "ask":      float(q.ask_price),
            "bid_size": float(q.bid_size),
            "ask_size": float(q.ask_size),
        }

    def get_snapshot(self, symbols: list[str]) -> dict:
        """
        Return a snapshot (latest trade, quote, minute bar, daily bar) per symbol.

        Returns
        -------
        dict[str, alpaca.data.models.Snapshot]
        """
        req = StockSnapshotRequest(symbol_or_symbols=symbols)
        return self._retry(self._data.get_stock_snapshot, req)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retry(self, func, *args, **kwargs):
        """
        Call ``func(*args, **kwargs)`` with exponential backoff on failure.
        Raises on the last attempt.
        """
        last_exc: Exception = RuntimeError("unreachable")
        for attempt in range(self._max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt == self._max_retries:
                    raise
                delay = self._base_delay * (2 ** attempt)
                logger.warning(
                    "Alpaca API error (attempt %d/%d): %s -- retry in %.1fs",
                    attempt + 1, self._max_retries, exc, delay,
                )
                time.sleep(delay)
        raise last_exc  # unreachable but satisfies type checker

    def _health_check(self) -> None:
        """
        Verify connectivity by calling get_account().
        Raises ConnectionError on failure.
        """
        try:
            acc = self.get_account()
            logger.info(
                "Alpaca health check OK: equity=$%.2f, status=%s",
                float(acc.equity), acc.status,
            )
        except Exception as exc:
            raise ConnectionError(
                f"Alpaca connection failed -- check API credentials. Detail: {exc}"
            ) from exc

    @staticmethod
    def _confirm_live_trading() -> None:
        """
        Block until the operator types the required confirmation phrase.
        Exits the process on any other input.
        """
        border = "=" * 62
        print(f"\n{border}")
        print("  *** LIVE TRADING MODE ***")
        print("  This session will submit REAL orders with REAL money.")
        print("  Paper trading is OFF.  There is no undo.")
        print(border)
        try:
            answer = input(
                f"  Type '{_LIVE_CONFIRMATION_PHRASE}' to continue: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""

        if answer != _LIVE_CONFIRMATION_PHRASE:
            print("  Confirmation not received. Aborting.")
            sys.exit(1)

        logger.warning(
            "LIVE TRADING CONFIRMED by operator. Real orders will be sent."
        )
