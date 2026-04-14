"""
alerts.py -- Alert system for regime-trader.

Triggers
--------
REGIME_CHANGE       -- HMM detects a new confirmed regime
CIRCUIT_BREAKER     -- CB transitions to REDUCED or HALTED
LARGE_PNL           -- daily P&L exceeds +/-2% (configurable)
DATA_FEED_DOWN      -- WebSocket stream drops for > N seconds
API_LOST            -- Alpaca REST call fails after all retries
HMM_RETRAINED       -- HMM model retrained (weekly or on demand)
FLICKER_EXCEEDED    -- Flicker rate goes above flicker_threshold
PEAK_DRAWDOWN       -- Drawdown from equity peak exceeds warning level

Delivery channels
-----------------
* Console       -- always; colour-coded by severity
* Log file      -- always; via monitoring.logger.get_alert_logger()
* Email (SMTP)  -- optional; requires smtp_* config
* Webhook       -- optional; Slack / Discord / custom HTTP POST

Rate limiting
-------------
Each alert type has a per-key rate limit (default 15 minutes).
Within the window, duplicate alerts are silently dropped.
"""

from __future__ import annotations

import json
import logging
import os
import smtplib
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Public types
# =============================================================================

class AlertType(Enum):
    REGIME_CHANGE    = "REGIME_CHANGE"
    CIRCUIT_BREAKER  = "CIRCUIT_BREAKER"
    LARGE_PNL        = "LARGE_PNL"
    DATA_FEED_DOWN   = "DATA_FEED_DOWN"
    API_LOST         = "API_LOST"
    HMM_RETRAINED    = "HMM_RETRAINED"
    FLICKER_EXCEEDED = "FLICKER_EXCEEDED"
    PEAK_DRAWDOWN    = "PEAK_DRAWDOWN"
    ORDER_ERROR      = "ORDER_ERROR"
    CUSTOM           = "CUSTOM"


class AlertSeverity(Enum):
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Alert:
    """A single alert event."""
    alert_type:   AlertType
    severity:     AlertSeverity
    subject:      str
    body:         str
    timestamp:    datetime            = field(default_factory=lambda: datetime.now(timezone.utc))
    dedupe_key:   str                 = ""          # rate-limit key; defaults to alert_type.value
    metadata:     dict                = field(default_factory=dict)

    def __post_init__(self):
        if not self.dedupe_key:
            self.dedupe_key = self.alert_type.value


# =============================================================================
# AlertManager
# =============================================================================

class AlertManager:
    """
    Dispatches alerts to console, log file, email, and/or webhook.
    Applies per-key rate limiting to prevent notification storms.

    Parameters
    ----------
    smtp_host           : SMTP server hostname (empty = email disabled).
    smtp_port           : SMTP port (587 for STARTTLS).
    smtp_user           : SMTP auth username.
    smtp_password       : SMTP auth password.
    recipients          : Email addresses to receive alerts.
    webhook_url         : Slack/Discord/custom POST endpoint; None = disabled.
    rate_limit_minutes  : Minimum minutes between alerts with the same dedupe_key.
    large_pnl_threshold : Daily P&L fraction that triggers LARGE_PNL alert (default 0.02 = 2%).
    peak_dd_warning_pct : Peak drawdown % that triggers PEAK_DRAWDOWN alert (default 5.0).
    """

    # Severity -> console colour escape
    _COLORS = {
        AlertSeverity.INFO:     "\033[36m",   # cyan
        AlertSeverity.WARNING:  "\033[33m",   # yellow
        AlertSeverity.CRITICAL: "\033[31m",   # red
    }
    _RESET = "\033[0m"

    def __init__(
        self,
        smtp_host:            str             = "",
        smtp_port:            int             = 587,
        smtp_user:            str             = "",
        smtp_password:        str             = "",
        recipients:           Optional[list[str]] = None,
        webhook_url:          Optional[str]   = None,
        rate_limit_minutes:   int             = 15,
        large_pnl_threshold:  float           = 0.02,
        peak_dd_warning_pct:  float           = 5.0,
    ) -> None:
        # Fallback to environment variables if not supplied
        self.smtp_host    = smtp_host    or os.getenv("ALERT_SMTP_HOST",    "")
        self.smtp_port    = smtp_port
        self.smtp_user    = smtp_user    or os.getenv("ALERT_SMTP_USER",    "")
        self.smtp_password= smtp_password or os.getenv("ALERT_SMTP_PASS",  "")
        self.recipients   = recipients or [r for r in
                            os.getenv("ALERT_RECIPIENTS", "").split(",") if r]
        self.webhook_url  = webhook_url  or os.getenv("ALERT_WEBHOOK_URL", "")  or None
        self.rate_limit_minutes  = rate_limit_minutes
        self.large_pnl_threshold = large_pnl_threshold
        self.peak_dd_warning_pct = peak_dd_warning_pct

        self._last_sent: dict[str, float] = {}   # dedupe_key -> epoch seconds
        self._lock = threading.Lock()

        _email_ok  = bool(self.smtp_host and self.smtp_user and self.recipients)
        _hook_ok   = bool(self.webhook_url)
        logger.info(
            "AlertManager: email=%s  webhook=%s  rate_limit=%dm",
            _email_ok, _hook_ok, rate_limit_minutes,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send(self, alert: Alert) -> bool:
        """
        Dispatch an alert via all enabled channels, subject to rate limiting.

        Returns True if the alert was dispatched, False if rate-limited.
        """
        with self._lock:
            if self._is_rate_limited(alert.dedupe_key):
                logger.debug("Alert rate-limited: %s", alert.dedupe_key)
                return False
            self._last_sent[alert.dedupe_key] = time.monotonic()

        self._console_print(alert)
        self._log_alert(alert)

        if self.smtp_host and self.smtp_user and self.recipients:
            self._send_email_async(alert)

        if self.webhook_url:
            self._send_webhook_async(alert)

        return True

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    def regime_change(
        self,
        old_regime:  str,
        new_regime:  str,
        probability: float,
        equity:      float = 0.0,
    ) -> bool:
        """Fire a WARNING when the market regime changes."""
        return self.send(Alert(
            alert_type = AlertType.REGIME_CHANGE,
            severity   = AlertSeverity.WARNING,
            subject    = f"Regime Change: {old_regime} -> {new_regime}",
            body       = (
                f"Market regime has changed from {old_regime} to {new_regime}.\n"
                f"Confidence: {probability*100:.1f}%\n"
                f"Portfolio equity: ${equity:,.2f}"
            ),
            metadata   = {
                "old_regime": old_regime,
                "new_regime": new_regime,
                "probability": probability,
                "equity": equity,
            },
        ))

    def circuit_breaker(
        self,
        status:   str,
        reason:   str,
        drawdown: float,
        equity:   float = 0.0,
    ) -> bool:
        """Fire a CRITICAL when the circuit breaker activates."""
        return self.send(Alert(
            alert_type = AlertType.CIRCUIT_BREAKER,
            severity   = AlertSeverity.CRITICAL,
            subject    = f"Circuit Breaker: {status}",
            body       = (
                f"Circuit breaker transitioned to {status}.\n"
                f"Reason: {reason}\n"
                f"Drawdown: {drawdown:.2f}%\n"
                f"Equity: ${equity:,.2f}"
            ),
            dedupe_key = f"CB_{status}",
            metadata   = {
                "status": status, "reason": reason,
                "drawdown": drawdown, "equity": equity,
            },
        ))

    def large_pnl(
        self,
        daily_pnl:    float,
        daily_pnl_pct: float,
        equity:       float,
    ) -> bool:
        """Fire an INFO/WARNING for unusually large daily P&L (+ or -)."""
        direction = "gain" if daily_pnl >= 0 else "loss"
        severity  = AlertSeverity.INFO if daily_pnl >= 0 else AlertSeverity.WARNING
        return self.send(Alert(
            alert_type = AlertType.LARGE_PNL,
            severity   = severity,
            subject    = f"Large P&L {direction}: {daily_pnl_pct:+.2f}%",
            body       = (
                f"Daily P&L has exceeded the {self.large_pnl_threshold*100:.0f}% threshold.\n"
                f"P&L: ${daily_pnl:+,.2f} ({daily_pnl_pct:+.2f}%)\n"
                f"Equity: ${equity:,.2f}"
            ),
            metadata   = {
                "daily_pnl": daily_pnl,
                "daily_pnl_pct": daily_pnl_pct,
                "equity": equity,
            },
        ))

    def data_feed_down(self, duration_seconds: float) -> bool:
        """Fire a CRITICAL when the WebSocket stream has been silent too long."""
        return self.send(Alert(
            alert_type = AlertType.DATA_FEED_DOWN,
            severity   = AlertSeverity.CRITICAL,
            subject    = "Data Feed Down",
            body       = (
                f"Market data WebSocket has not received a bar for "
                f"{duration_seconds:.0f} seconds.\n"
                "New signals are paused.  Active stops remain in place."
            ),
            metadata   = {"duration_seconds": duration_seconds},
        ))

    def api_lost(self, error: str, retries: int = 3) -> bool:
        """Fire a CRITICAL when the Alpaca REST API fails after all retries."""
        return self.send(Alert(
            alert_type = AlertType.API_LOST,
            severity   = AlertSeverity.CRITICAL,
            subject    = "Alpaca API Unreachable",
            body       = (
                f"All {retries} retry attempts to the Alpaca API failed.\n"
                f"Error: {error}"
            ),
            metadata   = {"error": error, "retries": retries},
        ))

    def hmm_retrained(self, n_states: int, n_bars: int, model_path: str) -> bool:
        """Fire an INFO when the HMM is retrained."""
        return self.send(Alert(
            alert_type = AlertType.HMM_RETRAINED,
            severity   = AlertSeverity.INFO,
            subject    = f"HMM Retrained ({n_states} states)",
            body       = (
                f"Hidden Markov Model retrained on {n_bars} bars.\n"
                f"States: {n_states}\n"
                f"Saved to: {model_path}"
            ),
            metadata   = {"n_states": n_states, "n_bars": n_bars},
        ))

    def flicker_exceeded(self, flicker_rate: float, threshold: int) -> bool:
        """Fire a WARNING when regime flicker rate exceeds the threshold."""
        return self.send(Alert(
            alert_type = AlertType.FLICKER_EXCEEDED,
            severity   = AlertSeverity.WARNING,
            subject    = f"High Regime Flicker: {flicker_rate:.0f} changes",
            body       = (
                f"Regime flicker rate ({flicker_rate:.0f} changes) exceeds "
                f"threshold ({threshold}).\n"
                "Uncertainty mode is active: position sizes are halved."
            ),
            metadata   = {"flicker_rate": flicker_rate, "threshold": threshold},
        ))

    def peak_drawdown(self, drawdown_pct: float, equity: float) -> bool:
        """Fire a WARNING when portfolio drawdown from peak crosses the warning level."""
        return self.send(Alert(
            alert_type = AlertType.PEAK_DRAWDOWN,
            severity   = AlertSeverity.WARNING,
            subject    = f"Drawdown Warning: {drawdown_pct:.1f}%",
            body       = (
                f"Portfolio has drawn down {drawdown_pct:.2f}% from its peak.\n"
                f"Warning threshold: {self.peak_dd_warning_pct:.1f}%\n"
                f"Current equity: ${equity:,.2f}"
            ),
            metadata   = {"drawdown_pct": drawdown_pct, "equity": equity},
        ))

    def order_error(self, symbol: str, error: str, action: str = "") -> bool:
        """Fire a WARNING when an order submission or fill fails."""
        return self.send(Alert(
            alert_type = AlertType.ORDER_ERROR,
            severity   = AlertSeverity.WARNING,
            subject    = f"Order Error: {symbol}",
            body       = f"Order failure for {symbol} ({action}).\nError: {error}",
            dedupe_key = f"ORDER_ERR_{symbol}",
            metadata   = {"symbol": symbol, "error": error, "action": action},
        ))

    def custom(
        self,
        subject:    str,
        body:       str,
        severity:   AlertSeverity = AlertSeverity.INFO,
        dedupe_key: str           = "CUSTOM",
    ) -> bool:
        """Send a freeform alert."""
        return self.send(Alert(
            alert_type = AlertType.CUSTOM,
            severity   = severity,
            subject    = subject,
            body       = body,
            dedupe_key = dedupe_key,
        ))

    # Backward-compat aliases matching the old skeleton
    def send_regime_change(self, old_regime: str, new_regime: str, confidence: float) -> None:
        self.regime_change(old_regime, new_regime, confidence)

    def send_risk_halt(self, reason: str, drawdown: float) -> None:
        self.circuit_breaker("HALTED", reason, drawdown)

    def send_order_error(self, symbol: str, error: str) -> None:
        self.order_error(symbol, error)

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------

    def _is_rate_limited(self, dedupe_key: str) -> bool:
        """True if this key was sent within rate_limit_minutes (caller holds lock)."""
        last = self._last_sent.get(dedupe_key)
        if last is None:
            return False
        elapsed_min = (time.monotonic() - last) / 60.0
        return elapsed_min < self.rate_limit_minutes

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    def _console_print(self, alert: Alert) -> None:
        color = self._COLORS.get(alert.severity, "")
        ts    = alert.timestamp.strftime("%H:%M:%S")
        try:
            print(
                f"{color}[ALERT {ts}] [{alert.severity.value}] {alert.subject}{self._RESET}"
            )
        except UnicodeEncodeError:
            print(f"[ALERT {ts}] [{alert.severity.value}] {alert.subject}")

    # ------------------------------------------------------------------
    # Structured log
    # ------------------------------------------------------------------

    def _log_alert(self, alert: Alert) -> None:
        from monitoring.logger import log_alert as _log
        _log(
            alert_type = alert.alert_type.value,
            message    = alert.subject,
            severity   = alert.severity.value,
            dispatched = True,
        )

    # ------------------------------------------------------------------
    # Email (async, fire-and-forget)
    # ------------------------------------------------------------------

    def _send_email_async(self, alert: Alert) -> None:
        t = threading.Thread(
            target = self._send_email,
            args   = (alert,),
            daemon = True,
            name   = "AlertEmail",
        )
        t.start()

    def _send_email(self, alert: Alert) -> bool:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"[regime-trader] {alert.subject}"
            msg["From"]    = self.smtp_user
            msg["To"]      = ", ".join(self.recipients)

            plain = MIMEText(self._build_email_body(alert), "plain")
            msg.attach(plain)

            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.login(self.smtp_user, self.smtp_password)
                smtp.sendmail(self.smtp_user, self.recipients, msg.as_string())

            logger.info("Alert email sent: %s", alert.subject)
            return True
        except Exception as exc:
            logger.warning("Alert email failed: %s", exc)
            return False

    def _build_email_body(self, alert: Alert) -> str:
        ts = alert.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
        return (
            f"REGIME-TRADER ALERT\n"
            f"{'=' * 40}\n"
            f"Type     : {alert.alert_type.value}\n"
            f"Severity : {alert.severity.value}\n"
            f"Time     : {ts}\n"
            f"{'=' * 40}\n\n"
            f"{alert.body}\n\n"
            f"{'=' * 40}\n"
            f"Metadata : {json.dumps(alert.metadata, indent=2)}\n"
        )

    # ------------------------------------------------------------------
    # Webhook (async, fire-and-forget)
    # ------------------------------------------------------------------

    def _send_webhook_async(self, alert: Alert) -> None:
        t = threading.Thread(
            target = self._send_webhook,
            args   = (alert,),
            daemon = True,
            name   = "AlertWebhook",
        )
        t.start()

    def _send_webhook(self, alert: Alert) -> bool:
        if not self.webhook_url:
            return False
        payload = self._build_webhook_payload(alert)
        try:
            data = json.dumps(payload).encode("utf-8")
            req  = urllib.request.Request(
                self.webhook_url,
                data    = data,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=10):
                pass
            logger.info("Alert webhook sent: %s", alert.subject)
            return True
        except Exception as exc:
            logger.warning("Alert webhook failed: %s", exc)
            return False

    def _build_webhook_payload(self, alert: Alert) -> dict:
        """
        Build a Slack-compatible payload.
        Also works as a generic JSON body for Discord and custom endpoints.
        """
        color_map = {
            AlertSeverity.INFO:     "#36a64f",  # green
            AlertSeverity.WARNING:  "#ff9900",  # orange
            AlertSeverity.CRITICAL: "#cc0000",  # red
        }
        return {
            "text": f"*[{alert.severity.value}]* {alert.subject}",
            "attachments": [{
                "color":  color_map.get(alert.severity, "#cccccc"),
                "fields": [
                    {"title": "Type",    "value": alert.alert_type.value, "short": True},
                    {"title": "Time",    "value": alert.timestamp.strftime("%H:%M:%S UTC"), "short": True},
                    {"title": "Details", "value": alert.body, "short": False},
                ],
                "footer": "regime-trader",
                "ts":     int(alert.timestamp.timestamp()),
            }],
        }


# =============================================================================
# Module-level singleton factory
# =============================================================================

_manager: Optional[AlertManager] = None


def get_alert_manager() -> AlertManager:
    """
    Return the process-wide AlertManager singleton.

    Call ``configure()`` once at startup to set credentials.
    Subsequent calls to ``get_alert_manager()`` return the same instance.
    """
    global _manager
    if _manager is None:
        _manager = AlertManager()
    return _manager


def configure(
    smtp_host:          str            = "",
    smtp_port:          int            = 587,
    smtp_user:          str            = "",
    smtp_password:      str            = "",
    recipients:         Optional[list[str]] = None,
    webhook_url:        Optional[str]  = None,
    rate_limit_minutes: int            = 15,
) -> AlertManager:
    """
    Configure and return the process-wide AlertManager.
    Call once at startup (in main.py) with credentials from settings.yaml.
    """
    global _manager
    _manager = AlertManager(
        smtp_host           = smtp_host,
        smtp_port           = smtp_port,
        smtp_user           = smtp_user,
        smtp_password       = smtp_password,
        recipients          = recipients,
        webhook_url         = webhook_url,
        rate_limit_minutes  = rate_limit_minutes,
    )
    return _manager
