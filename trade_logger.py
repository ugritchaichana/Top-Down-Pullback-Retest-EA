"""
Trade Logger — Sends EA trade data and events to the Dashboard API.
This module is imported by state_machine.py to log every action with rule context.

Usage:
    from trade_logger import TradeLogger
    logger = TradeLogger()
    logger.log_trade_opened(ticket, symbol, ...)
    logger.log_trade_closed(ticket, ...)
    logger.log_event("STATE_CHANGE", symbol, ...)
"""

import requests
import json
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field


API_BASE = "http://localhost:8000/api"


@dataclass
class RuleResult:
    """Result of a single rule check."""
    rule_id: str
    rule_name: str
    matched: bool = True
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "matched": self.matched,
            "details": self.details,
        }


class TradeLogger:
    """
    Logs trades and events to the Dashboard API.
    Fails silently — EA should never crash because of logging.
    """

    def __init__(self, api_base: str = API_BASE):
        self.api_base = api_base
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def _post(self, endpoint: str, data: dict) -> Optional[dict]:
        """POST to API, fail silently on error."""
        try:
            resp = self._session.post(
                f"{self.api_base}{endpoint}",
                json=data,
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            # Never crash the EA because of dashboard logging
            print(f"[TradeLogger] Warning: API call failed: {e}")
            return None

    def log_trade_opened(
        self,
        ticket: int,
        symbol: str,
        direction: str,
        entry_price: float,
        sl: float,
        tp: float,
        lot: float,
        open_time: str,
        d1_trend: Optional[str] = None,
        h4_zone_type: Optional[str] = None,
        h4_zone_upper: Optional[float] = None,
        h4_zone_lower: Optional[float] = None,
        h1_pattern: Optional[str] = None,
        fib_level: Optional[float] = None,
        rules: Optional[List[RuleResult]] = None,
    ) -> Optional[dict]:
        """Log a new trade with full rule context."""
        data = {
            "ticket": ticket,
            "symbol": symbol,
            "direction": direction,
            "entry_price": entry_price,
            "sl": sl,
            "tp": tp,
            "lot": lot,
            "open_time": open_time,
            "status": "OPEN",
            "d1_trend": d1_trend,
            "h4_zone_type": h4_zone_type,
            "h4_zone_upper": h4_zone_upper,
            "h4_zone_lower": h4_zone_lower,
            "h1_pattern": h1_pattern,
            "fib_level": fib_level,
            "rules": [r.to_dict() for r in (rules or [])],
        }
        return self._post("/trades", data)

    def log_trade_closed(
        self,
        ticket: int,
        close_price: float,
        close_time: str,
        pnl: float,
        pnl_pips: float = 0.0,
        rr_actual: float = 0.0,
        break_even_applied: bool = False,
    ) -> Optional[dict]:
        """Log trade closure with PnL."""
        data = {
            "ticket": ticket,
            "close_price": close_price,
            "close_time": close_time,
            "pnl": pnl,
            "pnl_pips": pnl_pips,
            "rr_actual": rr_actual,
            "break_even_applied": break_even_applied,
        }
        return self._post("/trades/close", data)

    def log_event(
        self,
        category: str,
        message: str,
        symbol: Optional[str] = None,
        state: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> Optional[dict]:
        """Log an EA event (state change, rejection, news block, etc.)."""
        event = {
            "category": category,
            "symbol": symbol,
            "state": state,
            "message": message,
            "data": data or {},
        }
        return self._post("/events", event)

    def update_kpis(self, equity: float, balance: float) -> Optional[dict]:
        """Push current equity/balance to dashboard for KPI snapshot."""
        return self._post("/kpis/update", {"equity": equity, "balance": balance})

    # ── Convenience methods for common rule checks ──

    @staticmethod
    def build_rules(
        d1_trend_ok: bool = False,
        h4_zone_found: bool = False,
        h1_pattern_confirmed: bool = False,
        fib_calculated: bool = False,
        sl_valid: bool = False,
        rr_valid: bool = False,
        lot_calculated: bool = False,
        spread_ok: bool = False,
        trading_hours_ok: bool = False,
        daily_loss_ok: bool = False,
        news_ok: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> List[RuleResult]:
        """Build a list of RuleResult from boolean flags."""
        d = details or {}
        return [
            RuleResult("R1", "D1 Trend Filter", d1_trend_ok, d.get("R1", {})),
            RuleResult("R2", "H4 Zone Identification", h4_zone_found, d.get("R2", {})),
            RuleResult("R3", "H1 Confirmation", h1_pattern_confirmed, d.get("R3", {})),
            RuleResult("R4", "Fibonacci Entry", fib_calculated, d.get("R4", {})),
            RuleResult("R5", "Stop Loss Placement", sl_valid, d.get("R5", {})),
            RuleResult("R6", "Take Profit & RR", rr_valid, d.get("R6", {})),
            RuleResult("R7", "Position Sizing", lot_calculated, d.get("R7", {})),
            RuleResult("R8", "Break Even", False, d.get("R8", {})),  # Applied later
            RuleResult("R9", "Trading Hours", trading_hours_ok, d.get("R9", {})),
            RuleResult("R10", "Daily Loss Limit", daily_loss_ok, d.get("R10", {})),
            RuleResult("R11", "Spread Filter", spread_ok, d.get("R11", {})),
            RuleResult("R12", "News Filter", news_ok, d.get("R12", {})),
            RuleResult("R13", "Order Placement", True, d.get("R13", {})),
            RuleResult("R14", "Exp Backoff Retry", True, d.get("R14", {})),
            RuleResult("R15", "Position Monitoring", True, d.get("R15", {})),
            RuleResult("R16", "New Bar Detection", True, d.get("R16", {})),
        ]
