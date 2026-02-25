"""
Structured logging module for Top-Down Pullback & Retest EA.
Logs trade entries, rejections, state transitions, and system events
in both human-readable and JSON format.
"""

import json
import logging
import os
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from typing import Any, Dict, Optional


# ─── Log Directory ───────────────────────────────────────────────────────────

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)


# ─── Custom JSON Formatter ──────────────────────────────────────────────────

class StructuredFormatter(logging.Formatter):
    """Formats log records as structured JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage(),
        }
        # Merge extra structured data if present
        if hasattr(record, "structured_data"):
            log_entry.update(record.structured_data)
        return json.dumps(log_entry, default=str)


class ReadableFormatter(logging.Formatter):
    """Human-readable console formatter."""

    FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
    DATE_FMT = "%Y-%m-%d %H:%M:%S"

    def __init__(self):
        super().__init__(fmt=self.FORMAT, datefmt=self.DATE_FMT)


# ─── Logger Setup ────────────────────────────────────────────────────────────

def setup_logger(name: str = "EA", level: int = logging.DEBUG) -> logging.Logger:
    """
    Create and configure the EA logger with:
    - Console handler (human-readable)
    - File handler (JSON structured, daily rotation, 30-day retention)
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)

    # ── Console Handler ──
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ReadableFormatter())
    logger.addHandler(console_handler)

    # ── File Handler (JSON, daily rotation) ──
    log_file = os.path.join(LOG_DIR, "ea_trading.log")
    file_handler = TimedRotatingFileHandler(
        filename=log_file,
        when="midnight",
        interval=1,
        backupCount=30,       # keep 30 days
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(StructuredFormatter())
    logger.addHandler(file_handler)

    return logger


# ─── Convenience Logging Functions ───────────────────────────────────────────

_logger = setup_logger()


def _log_structured(
    level: int,
    message: str,
    category: str,
    symbol: Optional[str] = None,
    state: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
):
    """Internal helper to emit structured log entries."""
    extra_data: Dict[str, Any] = {"category": category}
    if symbol:
        extra_data["symbol"] = symbol
    if state:
        extra_data["state"] = state
    if details:
        extra_data["details"] = details

    record = _logger.makeRecord(
        name=_logger.name,
        level=level,
        fn="",
        lno=0,
        msg=message,
        args=(),
        exc_info=None,
    )
    record.structured_data = extra_data  # type: ignore[attr-defined]
    _logger.handle(record)


def log_trade_entry(
    symbol: str,
    direction: str,
    entry_price: float,
    sl: float,
    tp: float,
    lot: float,
    reason: str,
    details: Optional[Dict[str, Any]] = None,
):
    """Log why a trade was entered."""
    msg = (
        f"TRADE ENTRY | {symbol} {direction} @ {entry_price} | "
        f"SL={sl} TP={tp} Lot={lot} | {reason}"
    )
    _log_structured(
        level=logging.INFO,
        message=msg,
        category="TRADE_ENTRY",
        symbol=symbol,
        details={
            "direction": direction,
            "entry_price": entry_price,
            "sl": sl,
            "tp": tp,
            "lot": lot,
            "reason": reason,
            **(details or {}),
        },
    )


def log_trade_rejected(
    symbol: str,
    reason: str,
    state: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
):
    """Log why a potential trade was rejected."""
    msg = f"TRADE REJECTED | {symbol} | {reason}"
    _log_structured(
        level=logging.WARNING,
        message=msg,
        category="TRADE_REJECTED",
        symbol=symbol,
        state=state,
        details={"reason": reason, **(details or {})},
    )


def log_state_change(
    symbol: str,
    old_state: str,
    new_state: str,
    reason: str = "",
):
    """Log state machine transitions."""
    msg = f"STATE | {symbol} | {old_state} → {new_state}"
    if reason:
        msg += f" | {reason}"
    _log_structured(
        level=logging.INFO,
        message=msg,
        category="STATE_CHANGE",
        symbol=symbol,
        state=new_state,
        details={"old_state": old_state, "new_state": new_state, "reason": reason},
    )


def log_system(message: str, level: int = logging.INFO):
    """Log general system events (startup, shutdown, errors)."""
    _log_structured(level=level, message=message, category="SYSTEM")


def log_news_event(
    symbol: str,
    event_title: str,
    event_time: str,
    action: str,
):
    """Log news-related actions."""
    msg = f"NEWS | {symbol} | {event_title} @ {event_time} | {action}"
    _log_structured(
        level=logging.WARNING,
        message=msg,
        category="NEWS_FILTER",
        symbol=symbol,
        details={"event": event_title, "time": event_time, "action": action},
    )


def log_account_health(
    equity: float,
    margin_level: float,
    daily_pnl_pct: float,
    daily_pnl_usd: float = 0.0,
    balance: float = 0.0,
    unrealized_pnl: float = 0.0,
):
    """Log portfolio-level account health summary."""
    margin_str = f"{margin_level:.0f}%" if margin_level > 0 else "∞ (no positions)"
    pnl_sign = "+" if daily_pnl_pct >= 0 else ""
    msg = (
        f"[Account Health] Equity: ${equity:,.2f} | "
        f"Margin: {margin_str} | "
        f"Today's PnL: {pnl_sign}{daily_pnl_pct:.2f}%"
    )
    _log_structured(
        level=logging.INFO,
        message=msg,
        category="ACCOUNT_HEALTH",
        details={
            "equity": equity,
            "balance": balance,
            "margin_level": margin_level,
            "daily_pnl_pct": daily_pnl_pct,
            "daily_pnl_usd": daily_pnl_usd,
            "unrealized_pnl": unrealized_pnl,
        },
    )


def log_portfolio_status(
    active_trades: int,
    max_trades: int,
    symbols_scanning: int,
    daily_target_hit: bool = False,
    emergency_halted: bool = False,
):
    """Log portfolio-level signal/trade summary."""
    status_flags = []
    if daily_target_hit:
        status_flags.append("🎯 TARGET_HIT")
    if emergency_halted:
        status_flags.append("🚨 EMERGENCY")
    flags_str = f" | {' '.join(status_flags)}" if status_flags else ""
    msg = (
        f"[Signals] Active Trades: {active_trades}/{max_trades} | "
        f"Symbols Scanning: {symbols_scanning}{flags_str}"
    )
    _log_structured(
        level=logging.INFO,
        message=msg,
        category="PORTFOLIO_STATUS",
        details={
            "active_trades": active_trades,
            "max_trades": max_trades,
            "symbols_scanning": symbols_scanning,
            "daily_target_hit": daily_target_hit,
            "emergency_halted": emergency_halted,
        },
    )
