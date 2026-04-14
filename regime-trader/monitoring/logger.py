"""
logger.py -- Structured JSON logging for regime-trader.

Four rotating log files, each a newline-delimited JSON stream:
  logs/main.log    -- all events at INFO+
  logs/trades.log  -- trade fills, rejections, order events
  logs/alerts.log  -- alert dispatches and circuit-breaker events
  logs/regime.log  -- regime change events

Every record carries a common context payload:
  timestamp, level, logger, message,
  regime, regime_probability, equity, daily_pnl, n_positions

Usage
-----
    from monitoring.logger import setup, get_trade_logger, get_regime_logger, get_alert_logger

    # Once at startup (in main.py):
    setup(level="INFO", log_dir=Path("logs"))

    # In individual modules:
    import logging
    logger = logging.getLogger(__name__)
    logger.info("msg", extra={"regime": "BULL", "equity": 105_000})

    # Specialised loggers:
    trade_logger  = get_trade_logger()
    regime_logger = get_regime_logger()
    alert_logger  = get_alert_logger()
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# =============================================================================
# JSON formatter
# =============================================================================

class JsonFormatter(logging.Formatter):
    """
    Emit each LogRecord as a single-line JSON object.

    Standard fields
    ---------------
    timestamp   : ISO 8601 UTC string
    level       : DEBUG | INFO | WARNING | ERROR | CRITICAL
    logger      : Logger name (module path)
    message     : Formatted log message

    Context fields (injected via extra={...} on each log call)
    ----------------------------------------------------------
    regime              : str   -- current regime label
    regime_probability  : float -- HMM posterior P
    equity              : float -- portfolio equity USD
    daily_pnl           : float -- today's P&L USD
    n_positions         : int   -- open positions count

    Exception information is serialised under the ``exception`` key.
    """

    # Default context values used when a record lacks extra fields
    _DEFAULTS: dict[str, Any] = {
        "regime":             "UNKNOWN",
        "regime_probability": 0.0,
        "equity":             0.0,
        "daily_pnl":          0.0,
        "n_positions":        0,
    }

    def format(self, record: logging.LogRecord) -> str:
        doc: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level":     record.levelname,
            "logger":    record.name,
            "message":   record.getMessage(),
        }

        # Inject context fields (from extra={} or defaults)
        for key, default in self._DEFAULTS.items():
            doc[key] = getattr(record, key, default)

        # Passthrough any additional extra keys the caller supplied
        _standard = {
            "name", "msg", "args", "created", "filename", "funcName",
            "levelname", "levelno", "lineno", "module", "msecs", "pathname",
            "process", "processName", "relativeCreated", "stack_info",
            "taskName", "thread", "threadName", "exc_info", "exc_text",
        }
        for key, val in record.__dict__.items():
            if key not in _standard and key not in doc and not key.startswith("_"):
                try:
                    json.dumps(val)   # only include JSON-serialisable values
                    doc[key] = val
                except (TypeError, ValueError):
                    doc[key] = str(val)

        # Exception traceback
        if record.exc_info:
            doc["exception"] = self.formatException(record.exc_info)

        return json.dumps(doc, ensure_ascii=False)


# =============================================================================
# Plain-text console formatter
# =============================================================================

_CONSOLE_FMT  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
_CONSOLE_DATE = "%Y-%m-%d %H:%M:%S"


# =============================================================================
# Logger registry (module-level singletons)
# =============================================================================

_trade_logger:  Optional[logging.Logger] = None
_regime_logger: Optional[logging.Logger] = None
_alert_logger:  Optional[logging.Logger] = None
_log_dir:       Optional[Path]           = None


# =============================================================================
# Setup
# =============================================================================

def setup(
    level:        str            = "INFO",
    log_dir:      Optional[Path] = None,
    max_bytes:    int            = 10 * 1024 * 1024,   # 10 MB per file
    backup_count: int            = 30,                  # ~30 days of rotations
) -> None:
    """
    Configure the root logger and create the four specialised log files.

    Call once at application startup (in main.py) before any other module
    uses logging.  Subsequent calls are idempotent -- the same handlers
    are not added twice.

    Parameters
    ----------
    level        : Root log level string (INFO, DEBUG, WARNING, ...).
    log_dir      : Directory for rotating JSON log files.  Created if absent.
                   Pass None to disable file logging (console only).
    max_bytes    : Maximum file size before rotation (default 10 MB).
    backup_count : Number of rotated copies to retain (default 30).
    """
    global _log_dir
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # --- Console handler (plain text, always enabled) ---
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stdout
               for h in root.handlers):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(numeric_level)
        ch.setFormatter(logging.Formatter(_CONSOLE_FMT, datefmt=_CONSOLE_DATE))
        root.addHandler(ch)

    if log_dir is None:
        return

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    _log_dir = log_dir

    json_fmt = JsonFormatter()

    # --- main.log: everything at INFO+ ---
    _add_rotating_handler(
        root, log_dir / "main.log", json_fmt,
        numeric_level, max_bytes, backup_count,
    )

    # --- Specialised child loggers ---
    _init_child_logger(
        "trades", log_dir / "trades.log", json_fmt, max_bytes, backup_count
    )
    _init_child_logger(
        "alerts", log_dir / "alerts.log", json_fmt, max_bytes, backup_count
    )
    _init_child_logger(
        "regime", log_dir / "regime.log", json_fmt, max_bytes, backup_count
    )

    # Suppress noisy third-party loggers
    for noisy in ("urllib3", "requests", "alpaca", "websocket", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger("main").info(
        "Logging initialised: level=%s  dir=%s", level, log_dir
    )


# =============================================================================
# Specialised logger accessors
# =============================================================================

def get_trade_logger() -> logging.Logger:
    """
    Return the dedicated trade-event logger.

    Trade events (fills, rejections, order submissions, risk halts) should
    be emitted through this logger so they land in ``logs/trades.log``.
    """
    return logging.getLogger("trades")


def get_regime_logger() -> logging.Logger:
    """
    Return the dedicated regime-change logger.

    Emit one record per regime transition.  Records land in ``logs/regime.log``.
    """
    return logging.getLogger("regime")


def get_alert_logger() -> logging.Logger:
    """
    Return the dedicated alert logger.

    Emit one record per dispatched alert.  Records land in ``logs/alerts.log``.
    """
    return logging.getLogger("alerts")


# =============================================================================
# Convenience log helpers
# =============================================================================

def log_bar(
    bar_number:   int,
    regime:       str,
    probability:  float,
    equity:       float,
    daily_pnl:    float,
    n_positions:  int,
    signal_count: int,
) -> None:
    """
    Emit a structured INFO record for each bar close.

    Parameters
    ----------
    bar_number   : Sequential bar index since session start.
    regime       : Current regime label (e.g. "BULL").
    probability  : HMM filtered posterior for the current regime.
    equity       : Portfolio equity in USD.
    daily_pnl    : Today's realised + unrealised P&L.
    n_positions  : Number of open positions.
    signal_count : Signals generated this bar.
    """
    logging.getLogger("main").info(
        "Bar %d | regime=%s P=%.1f%% equity=$%.2f daily_pnl=$%.2f "
        "positions=%d signals=%d",
        bar_number, regime, probability * 100, equity, daily_pnl,
        n_positions, signal_count,
        extra={
            "regime":             regime,
            "regime_probability": probability,
            "equity":             equity,
            "daily_pnl":          daily_pnl,
            "n_positions":        n_positions,
            "bar_number":         bar_number,
            "signal_count":       signal_count,
        },
    )


def log_trade(
    event:    str,
    symbol:   str,
    qty:      float,
    price:    float,
    side:     str,
    order_id: str        = "",
    reason:   str        = "",
    regime:   str        = "UNKNOWN",
    equity:   float      = 0.0,
    daily_pnl: float     = 0.0,
) -> None:
    """
    Emit a structured INFO record for a trade event.

    Parameters
    ----------
    event    : "SUBMITTED" | "FILLED" | "REJECTED" | "CANCELLED" | "CLOSED"
    symbol   : Ticker.
    qty      : Order quantity (shares).
    price    : Execution price or limit price.
    side     : "BUY" | "SELL".
    order_id : Broker order UUID.
    reason   : Rejection / cancellation reason (if applicable).
    regime   : Active regime label.
    equity   : Portfolio equity at time of event.
    daily_pnl: Session P&L at time of event.
    """
    get_trade_logger().info(
        "%s %s %s qty=%.2f px=$%.2f %s",
        event, side, symbol, qty, price,
        f"reason={reason}" if reason else f"id={order_id}",
        extra={
            "event":    event,
            "symbol":   symbol,
            "qty":      qty,
            "price":    price,
            "side":     side,
            "order_id": order_id,
            "reason":   reason,
            "regime":             regime,
            "regime_probability": 0.0,
            "equity":             equity,
            "daily_pnl":          daily_pnl,
            "n_positions":        0,
        },
    )


def log_regime_change(
    old_regime:  str,
    new_regime:  str,
    probability: float,
    confirmed:   bool,
    equity:      float,
    daily_pnl:   float,
    n_positions: int,
) -> None:
    """
    Emit a WARNING record (and write to regime.log) on every regime transition.
    """
    get_regime_logger().warning(
        "REGIME CHANGE: %s -> %s  P=%.1f%%  confirmed=%s",
        old_regime, new_regime, probability * 100, confirmed,
        extra={
            "event":              "REGIME_CHANGE",
            "old_regime":         old_regime,
            "new_regime":         new_regime,
            "regime":             new_regime,
            "regime_probability": probability,
            "confirmed":          confirmed,
            "equity":             equity,
            "daily_pnl":          daily_pnl,
            "n_positions":        n_positions,
        },
    )


def log_alert(
    alert_type: str,
    message:    str,
    severity:   str,
    dispatched: bool,
    equity:     float = 0.0,
    regime:     str   = "UNKNOWN",
) -> None:
    """
    Emit a structured record to alerts.log when an alert fires.
    """
    level = logging.WARNING if severity == "WARNING" else (
        logging.CRITICAL if severity == "CRITICAL" else logging.INFO
    )
    get_alert_logger().log(
        level, "%s: %s (dispatched=%s)", alert_type, message, dispatched,
        extra={
            "event":              "ALERT",
            "alert_type":         alert_type,
            "severity":           severity,
            "dispatched":         dispatched,
            "regime":             regime,
            "regime_probability": 0.0,
            "equity":             equity,
            "daily_pnl":          0.0,
            "n_positions":        0,
        },
    )


# =============================================================================
# Internal helpers
# =============================================================================

def _add_rotating_handler(
    logger_obj:   logging.Logger,
    path:         Path,
    formatter:    logging.Formatter,
    level:        int,
    max_bytes:    int,
    backup_count: int,
) -> None:
    """Add a RotatingFileHandler to ``logger_obj`` if not already present."""
    path_str = str(path)
    if any(
        isinstance(h, logging.handlers.RotatingFileHandler)
        and getattr(h, "baseFilename", None) == path_str
        for h in logger_obj.handlers
    ):
        return
    fh = logging.handlers.RotatingFileHandler(
        path_str, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger_obj.addHandler(fh)


def _init_child_logger(
    name:         str,
    path:         Path,
    formatter:    logging.Formatter,
    max_bytes:    int,
    backup_count: int,
) -> logging.Logger:
    """
    Create (or retrieve) a child logger with its own rotating file handler.
    The child does NOT propagate to the root so its records stay in its own file.
    """
    child = logging.getLogger(name)
    child.propagate = False   # do not also write to main.log
    child.setLevel(logging.DEBUG)
    _add_rotating_handler(child, path, formatter, logging.DEBUG, max_bytes, backup_count)

    # Also write to console at WARNING+ so critical events are always visible
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stdout
               for h in child.handlers):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.WARNING)
        ch.setFormatter(logging.Formatter(_CONSOLE_FMT, datefmt=_CONSOLE_DATE))
        child.addHandler(ch)

    return child
