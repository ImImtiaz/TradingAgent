"""
market_data.py -- Historical and real-time market data.

Provides a unified interface for:
  * Historical OHLCV bars with incremental caching (only fetch new bars).
  * Aligned close-price matrices for HMM feature engineering.
  * Live streaming bars and quotes via WebSocket (StockDataStream).
  * Gap handling -- weekends, holidays, and trading halts are forward-filled
    so callers always receive a contiguous business-day series.

Caching strategy
----------------
Each symbol's bars are stored in self._cache[symbol] as a DataFrame indexed
by timestamp.  On subsequent fetch_history() calls, only bars newer than the
cached watermark are requested, keeping API usage low.

Streaming architecture
-----------------------
start_stream() launches a StockDataStream in a daemon thread.  Incoming bars
update self._cache and invoke the user-supplied on_price callback.
stop_stream() sends a graceful shutdown signal to the thread.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd

from broker.alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)

# Type alias
PriceCallback = Callable[[str, float, datetime], None]

# ---------------------------------------------------------------------------
# Optional streaming import
# ---------------------------------------------------------------------------

try:
    from alpaca.data.live import StockDataStream
    _STREAM_AVAILABLE = True
except ImportError:
    _STREAM_AVAILABLE = False
    logger.warning("alpaca.data.live not available -- streaming disabled")


# =============================================================================
# MarketDataFetcher
# =============================================================================


class MarketDataFetcher:
    """
    Fetches, caches, and streams OHLCV data for a fixed symbol universe.

    Parameters
    ----------
    client : AlpacaClient
        Authenticated Alpaca wrapper.
    symbols : list[str]
        Universe of symbols to track.
    timeframe : str
        Bar timeframe string (``"1Day"``, ``"1Hour"``, etc.).
    cache_size : int
        Maximum bars kept per symbol in the in-memory cache (default 1 000).
    """

    def __init__(
        self,
        client:     AlpacaClient,
        symbols:    list[str],
        timeframe:  str = "1Day",
        cache_size: int = 1_000,
    ) -> None:
        self.client     = client
        self.symbols    = list(symbols)
        self.timeframe  = timeframe
        self.cache_size = cache_size

        self._cache: dict[str, pd.DataFrame] = {}   # symbol -> OHLCV DataFrame
        self._last_prices: dict[str, float]  = {}
        self._stream_active: bool            = False
        self._stream:        Optional[object] = None
        self._stream_thread: Optional[threading.Thread] = None
        self._user_price_cb: Optional[PriceCallback]   = None
        self._user_bar_cb:   Optional[Callable]         = None
        self._user_quote_cb: Optional[Callable]         = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    def fetch_history(
        self,
        symbols:      Optional[list[str]] = None,
        lookback_days: int                = 400,
        end:           Optional[datetime] = None,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch historical OHLCV bars for the given symbols.

        On the first call, requests ``lookback_days`` of history.
        On subsequent calls, only bars newer than the cached watermark
        are requested to minimise API usage.

        Parameters
        ----------
        symbols       : Subset of symbols (defaults to self.symbols).
        lookback_days : Calendar days of history on first call.
        end           : End date (defaults to today UTC).

        Returns
        -------
        dict[str, pd.DataFrame]
            symbol -> OHLCV DataFrame (columns: open high low close volume).
        """
        syms = symbols or self.symbols
        end  = end or datetime.now(timezone.utc)
        result: dict[str, pd.DataFrame] = {}

        for sym in syms:
            with self._lock:
                cached = self._cache.get(sym)

            if cached is not None and not cached.empty:
                # Incremental: only fetch bars after the last cached timestamp
                watermark = cached.index[-1]
                start_dt  = watermark + timedelta(days=1)
            else:
                start_dt = end - timedelta(days=lookback_days)

            start_str = start_dt.strftime("%Y-%m-%d")
            end_str   = end.strftime("%Y-%m-%d")

            if start_dt.date() >= end.date():
                result[sym] = self._cache.get(sym, pd.DataFrame())
                continue

            try:
                raw = self.client.get_bars(
                    symbols   = [sym],
                    timeframe = self.timeframe,
                    start     = start_str,
                    end       = end_str,
                )
            except Exception as exc:
                logger.warning("fetch_history: %s -> %s", sym, exc)
                result[sym] = self._cache.get(sym, pd.DataFrame())
                continue

            # Unpack MultiIndex (symbol, timestamp) -> single symbol
            new_bars = _extract_symbol(raw, sym)
            if new_bars.empty:
                result[sym] = self._cache.get(sym, pd.DataFrame())
                continue

            self._update_cache(sym, new_bars)
            result[sym] = self._cache[sym].copy()

        return result

    def get_historical_bars(
        self,
        symbol:    str,
        timeframe: Optional[str] = None,
        start:     Optional[str] = None,
        end:       Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Direct OHLCV fetch for a single symbol (spec method name).

        Parameters
        ----------
        symbol    : Ticker.
        timeframe : Override timeframe (defaults to self.timeframe).
        start     : ISO 8601 start date string.
        end       : ISO 8601 end date string.

        Returns
        -------
        pd.DataFrame
            Indexed by timestamp, columns: open high low close volume.
        """
        tf = timeframe or self.timeframe
        try:
            raw = self.client.get_bars(
                symbols   = [symbol],
                timeframe = tf,
                start     = start,
                end       = end,
            )
        except Exception as exc:
            logger.error("get_historical_bars: %s -> %s", symbol, exc)
            return pd.DataFrame()

        df = _extract_symbol(raw, symbol)
        df = _fill_gaps(df)
        return df

    def get_latest_bars(
        self,
        symbols: Optional[list[str]] = None,
        n:       int                 = 1,
    ) -> dict[str, pd.DataFrame]:
        """
        Return the ``n`` most recent cached bars per symbol.

        Parameters
        ----------
        symbols : Defaults to self.symbols.
        n       : Number of trailing bars.

        Returns
        -------
        dict[str, pd.DataFrame]
        """
        syms = symbols or self.symbols
        with self._lock:
            return {
                sym: self._cache[sym].iloc[-n:].copy()
                for sym in syms
                if sym in self._cache and not self._cache[sym].empty
            }

    def get_latest_bar(self, symbol: str) -> pd.Series:
        """
        Return the most recent cached bar for ``symbol`` as a Series.
        Returns an empty Series if no cache entry exists.
        """
        with self._lock:
            df = self._cache.get(symbol)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        return df.iloc[-1].copy()

    def get_aligned_closes(
        self,
        symbols:  Optional[list[str]] = None,
        min_bars: int                 = 252,
    ) -> pd.DataFrame:
        """
        Build a wide DataFrame of aligned close prices for HMM training.

        Forward-fills any missing business-day dates (holidays, halts).
        Drops symbols with fewer than ``min_bars`` rows after alignment.

        Parameters
        ----------
        symbols  : Defaults to self.symbols.
        min_bars : Symbols with fewer bars are excluded.

        Returns
        -------
        pd.DataFrame
            Columns = symbols, index = business-day dates.
        """
        syms = symbols or self.symbols
        closes: dict[str, pd.Series] = {}

        with self._lock:
            for sym in syms:
                df = self._cache.get(sym)
                if df is not None and not df.empty and "close" in df.columns:
                    closes[sym] = df["close"].copy()

        if not closes:
            return pd.DataFrame()

        wide = pd.DataFrame(closes)
        if wide.empty:
            return wide

        # Re-index to business-day calendar, forward-fill gaps
        bdays = pd.bdate_range(wide.index.min(), wide.index.max())
        wide  = wide.reindex(bdays).ffill()

        # Drop symbols with insufficient history
        wide = wide.dropna(axis=1, thresh=min_bars)
        wide = wide.dropna()
        return wide

    # ------------------------------------------------------------------
    # Live quotes (REST, not streamed)
    # ------------------------------------------------------------------

    def get_latest_quote(self, symbol: str) -> dict:
        """
        Fetch the latest NBBO quote for ``symbol`` via REST.

        Returns
        -------
        dict
            Keys: bid, ask, bid_size, ask_size.
        """
        try:
            return self.client.get_latest_quote(symbol)
        except Exception as exc:
            logger.warning("get_latest_quote: %s -> %s", symbol, exc)
            return {"bid": 0.0, "ask": 0.0, "bid_size": 0, "ask_size": 0}

    def get_snapshot(self, symbols: Optional[list[str]] = None) -> dict:
        """
        Return Alpaca snapshots (latest trade, quote, daily bar) per symbol.

        Returns
        -------
        dict[str, Snapshot]
        """
        syms = symbols or self.symbols
        try:
            return self.client.get_snapshot(syms)
        except Exception as exc:
            logger.warning("get_snapshot: %s", exc)
            return {}

    def get_last_price(self, symbol: str) -> Optional[float]:
        """
        Return the latest known price for ``symbol``.

        Prefers the streaming cache (_last_prices) then falls back to the
        last close in the bar cache.
        """
        with self._lock:
            p = self._last_prices.get(symbol)
            if p:
                return p
            df = self._cache.get(symbol)
        if df is not None and not df.empty and "close" in df.columns:
            return float(df["close"].iloc[-1])
        return None

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def start_stream(self, on_price: Optional[PriceCallback] = None) -> None:
        """
        Open a StockDataStream WebSocket and subscribe to real-time bars
        for all tracked symbols.

        Parameters
        ----------
        on_price : callable | None
            Callback ``(symbol, price, timestamp) -> None`` fired on each bar.
        """
        if not _STREAM_AVAILABLE:
            logger.warning("start_stream: StockDataStream not available")
            return
        if self._stream_active:
            logger.warning("start_stream: stream already running")
            return

        self._user_price_cb = on_price

        stream = StockDataStream(
            api_key    = self.client._api_key,
            secret_key = self.client._secret_key,
        )

        async def _bar_handler(bar):
            sym   = str(bar.symbol)
            price = float(bar.close)
            ts    = bar.timestamp

            # Build a one-row DataFrame from the bar
            row = pd.DataFrame([{
                "open":   float(bar.open),
                "high":   float(bar.high),
                "low":    float(bar.low),
                "close":  price,
                "volume": float(bar.volume),
            }], index=[pd.Timestamp(ts)])

            self._update_cache(sym, row)
            with self._lock:
                self._last_prices[sym] = price

            self._on_bar(sym, price, ts)

        stream.subscribe_bars(_bar_handler, *self.symbols)
        self._stream = stream

        def _run():
            logger.info("Data stream: starting StockDataStream thread")
            try:
                stream.run()
            except Exception as exc:
                logger.error("Data stream error: %s", exc)
            finally:
                self._stream_active = False
                logger.info("Data stream: thread exited")

        self._stream_thread = threading.Thread(
            target=_run, daemon=True, name="DataStream"
        )
        self._stream_active = True
        self._stream_thread.start()
        logger.info("Data stream: daemon thread started for %d symbols", len(self.symbols))

    def subscribe_bars(
        self,
        symbols:   list[str],
        timeframe: Optional[str]  = None,
        callback:  Optional[Callable] = None,
    ) -> None:
        """
        Subscribe to real-time bar updates for ``symbols``.

        If the stream is already running, subscribes additional symbols.
        If not yet running, starts the stream.

        Parameters
        ----------
        symbols   : Symbols to subscribe.
        timeframe : Ignored for live streams (Alpaca always sends 1-min bars
                    in the WebSocket; daily bars arrive via REST).
        callback  : ``(symbol, bar) -> None`` called on each new bar.
        """
        self._user_bar_cb = callback
        extra = [s for s in symbols if s not in self.symbols]
        if extra:
            self.symbols.extend(extra)
        if not self._stream_active:
            self.start_stream()

    def subscribe_quotes(
        self,
        symbols:  list[str],
        callback: Optional[Callable] = None,
    ) -> None:
        """
        Subscribe to real-time NBBO quote updates for ``symbols``.

        Parameters
        ----------
        symbols  : Symbols to subscribe.
        callback : ``(symbol, quote) -> None`` called on each new quote.
        """
        if not _STREAM_AVAILABLE:
            logger.warning("subscribe_quotes: streaming not available")
            return

        self._user_quote_cb = callback

        if self._stream is None:
            logger.warning("subscribe_quotes: call start_stream() first")
            return

        async def _quote_handler(quote):
            sym = str(quote.symbol)
            if self._user_quote_cb:
                try:
                    self._user_quote_cb(sym, quote)
                except Exception as exc:
                    logger.warning("quote callback error: %s", exc)

        try:
            self._stream.subscribe_quotes(_quote_handler, *symbols)
        except Exception as exc:
            logger.warning("subscribe_quotes failed: %s", exc)

    def stop_stream(self) -> None:
        """Close the WebSocket connection gracefully."""
        if self._stream is not None:
            try:
                self._stream.stop()
                logger.info("Data stream: stop signal sent")
            except Exception as exc:
                logger.warning("Data stream stop error: %s", exc)
        self._stream_active = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _update_cache(self, symbol: str, new_bars: pd.DataFrame) -> None:
        """
        Append ``new_bars`` to the symbol cache, keeping at most
        ``cache_size`` rows.
        """
        if new_bars is None or new_bars.empty:
            return

        with self._lock:
            existing = self._cache.get(symbol)
            if existing is None or existing.empty:
                combined = new_bars
            else:
                combined = pd.concat([existing, new_bars])
                combined = combined[~combined.index.duplicated(keep="last")]
                combined = combined.sort_index()

            if len(combined) > self.cache_size:
                combined = combined.iloc[-self.cache_size:]

            self._cache[symbol] = combined

    def _on_bar(self, symbol: str, price: float, timestamp) -> None:
        """
        Internal handler for incoming bar ticks.
        Fires the user price callback if set.
        """
        if self._user_price_cb:
            try:
                ts = pd.Timestamp(timestamp)
                self._user_price_cb(symbol, price, ts)
            except Exception as exc:
                logger.warning("price callback error (%s): %s", symbol, exc)

        if self._user_bar_cb:
            try:
                with self._lock:
                    bar = self._cache.get(symbol, pd.DataFrame())
                    row = bar.iloc[-1] if not bar.empty else pd.Series(dtype=float)
                self._user_bar_cb(symbol, row)
            except Exception as exc:
                logger.warning("bar callback error (%s): %s", symbol, exc)

    def _on_trade_tick(self, symbol: str, price: float, timestamp: datetime) -> None:
        """
        Legacy internal trade-tick handler.
        Updates the last-price cache and fires the price callback.
        """
        with self._lock:
            self._last_prices[symbol] = price
        self._on_bar(symbol, price, timestamp)


# =============================================================================
# Module-level helpers
# =============================================================================


def _extract_symbol(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Extract a single-symbol slice from a MultiIndex (symbol, timestamp)
    DataFrame returned by client.get_bars().

    Returns a DataFrame indexed by timestamp with OHLCV columns.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    # If already single-level index, return as-is
    if not isinstance(df.index, pd.MultiIndex):
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    # MultiIndex: (symbol, timestamp)
    try:
        sym_df = df.xs(symbol, level=0)
    except KeyError:
        return pd.DataFrame()

    sym_df.index = pd.to_datetime(sym_df.index, utc=True)
    return sym_df.sort_index()


def _fill_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forward-fill any missing business-day dates in ``df``.

    Handles weekends, public holidays, and trading halts gracefully so
    callers always receive a contiguous series.
    """
    if df is None or df.empty:
        return df

    # Ensure DatetimeIndex
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()

    bdays = pd.bdate_range(df.index[0], df.index[-1], tz="UTC")
    df    = df.reindex(bdays).ffill().dropna(how="all")
    return df
