"""
State Machine module — Per-Symbol Trading State Management.
Manages transitions: STANDBY → ZONE_ALERT → CONFIRMATION → PENDING_ORDER → IN_TRADE
Each symbol runs its own independent state machine.

Optimizations:
- D1/H4 analysis only triggers on New Bar events (not every tick)
- Tick-by-tick scanning only activates in ZONE_ALERT state for H1 confirmation
- Break Even management for IN_TRADE positions
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import Direction, EAState, TradingConfig
from logger import log_state_change, log_trade_rejected, log_system, log_account_health, log_portfolio_status
from market_structure import analyze_d1_trend, SwingPoint
from zone_identifier import (
    Zone, ZoneType, identify_zones, is_price_in_zone, filter_zones_by_trend,
)
from signal_generator import (
    FibLevels, ReversalSignal, calculate_fibonacci,
    detect_reversal_signals, extract_fib_swings,
)
from risk_manager import (
    SymbolInfo, OrderParams, calculate_lot_size, calculate_sl,
    calculate_tp, validate_rr, check_spread, check_daily_loss,
    is_trading_hours, price_to_pips,
    should_apply_break_even, get_break_even_sl,
    is_daily_target_reached, check_margin_level, check_max_open_trades,
)
from config import BreakEvenConfig
from news_filter import is_news_blackout
from execution_engine import (
    get_rates, get_current_price, get_symbol_info, get_account_equity,
    get_account_info, close_all_positions, get_margin_level,
    place_limit_order, cancel_pending_orders, get_pending_orders,
    get_open_positions, get_daily_pnl, modify_position_sl,
    OrderResult, OrderStatus, AccountHealth,
)

try:
    import MetaTrader5 as mt5
    TF_D1 = mt5.TIMEFRAME_D1
    TF_H4 = mt5.TIMEFRAME_H4
    TF_H1 = mt5.TIMEFRAME_H1
except (ImportError, AttributeError):
    # Fallback constants for testing without MT5
    TF_D1 = 16408
    TF_H4 = 16388
    TF_H1 = 16385


# ─── New Bar Detection ───────────────────────────────────────────────────────

class NewBarDetector:
    """
    Tracks the last known bar timestamp per symbol/timeframe combo.
    Returns True only when a new bar has opened, preventing redundant
    recalculation of D1 trend and H4 zones on every tick.
    """

    def __init__(self):
        self._last_bar_times: Dict[str, int] = {}

    def is_new_bar(self, symbol: str, timeframe: int, rates) -> bool:
        """
        Check if the latest bar is new compared to the last check.

        Args:
            symbol: Trading symbol.
            timeframe: MT5 timeframe constant.
            rates: Numpy structured array from MT5 (must have 'time' field).

        Returns:
            True if a new bar has opened since last check.
        """
        if rates is None or len(rates) == 0:
            return False

        key = f"{symbol}_{timeframe}"
        current_bar_time = int(rates["time"][-1])

        if key not in self._last_bar_times:
            # First run — treat as new bar
            self._last_bar_times[key] = current_bar_time
            return True

        if current_bar_time != self._last_bar_times[key]:
            self._last_bar_times[key] = current_bar_time
            return True

        return False

    def reset(self, symbol: Optional[str] = None):
        """Reset tracked bar times (e.g., on state reset)."""
        if symbol:
            keys_to_remove = [k for k in self._last_bar_times if k.startswith(symbol)]
            for k in keys_to_remove:
                del self._last_bar_times[k]
        else:
            self._last_bar_times.clear()


# ─── Per-Symbol State ────────────────────────────────────────────────────────

@dataclass
class SymbolState:
    """Tracks the current state and context for a single symbol."""
    symbol: str
    state: EAState = EAState.STANDBY
    trend: Direction = Direction.RANGING
    active_zone: Optional[Zone] = None
    detected_signals: List[ReversalSignal] = field(default_factory=list)
    fib_levels: Optional[FibLevels] = None
    pending_ticket: int = 0
    last_state_change: Optional[datetime] = None
    swing_points_d1: List[SwingPoint] = field(default_factory=list)
    all_zones_h4: List[Zone] = field(default_factory=list)
    aligned_zones_h4: List[Zone] = field(default_factory=list)
    # Break Even tracking
    break_even_applied: bool = False
    entry_price_for_be: float = 0.0

    def transition(self, new_state: EAState, reason: str = ""):
        """Transition to a new state with logging."""
        old = self.state.value
        self.state = new_state
        self.last_state_change = datetime.now(timezone.utc)
        log_state_change(self.symbol, old, new_state.value, reason)

        # Reset break-even flag when leaving IN_TRADE
        if old == EAState.IN_TRADE.value and new_state != EAState.IN_TRADE:
            self.break_even_applied = False
            self.entry_price_for_be = 0.0


# ─── State Manager ───────────────────────────────────────────────────────────

class StateManager:
    """
    Manages state machines for all trading symbols.

    Optimizations:
    - D1 trend analysis: only on D1 New Bar
    - H4 zone identification: only on H4 New Bar
    - H1 tick scanning: only in ZONE_ALERT/CONFIRMATION states
    - Break Even: actively monitored in IN_TRADE state
    """

    def __init__(self, config: TradingConfig):
        self.config = config
        self.states: Dict[str, SymbolState] = {
            symbol: SymbolState(symbol=symbol)
            for symbol in config.symbols
        }
        self.starting_equity: float = 0.0
        self.bar_detector = NewBarDetector()
        self.be_config = config.break_even
        self.daily_target_hit: bool = False       # stops new trades for the day
        self.emergency_triggered: bool = False    # emergency close triggered

    def initialize(self):
        """Initialize starting equity for daily loss tracking."""
        self.starting_equity = get_account_equity()
        self.daily_target_hit = False
        self.emergency_triggered = False
        if self.starting_equity > 0:
            log_system(f"Starting equity: ${self.starting_equity:.2f}")

    def evaluate_all(self) -> Dict[str, str]:
        """
        Evaluate all symbols with portfolio-level guards.
        Returns dict of symbol → action taken.
        """
        results: Dict[str, str] = {}

        # ══════════════════════════════════════════════════════════
        # PORTFOLIO-LEVEL PRE-FLIGHT CHECKS (once per tick)
        # ══════════════════════════════════════════════════════════

        health = get_account_info()
        magic = self.config.execution.magic_number
        block_new_trades = False

        # 1. Emergency Drawdown Check
        if not self.emergency_triggered and self.starting_equity > 0:
            dd_pct = ((self.starting_equity - health.equity) / self.starting_equity) * 100.0
            if dd_pct >= self.config.risk.max_equity_drawdown_pct:
                self.emergency_triggered = True
                closed = close_all_positions(magic)
                cancelled = cancel_pending_orders(magic=magic)
                log_system(
                    f"🚨 EMERGENCY CLOSE: Drawdown {dd_pct:.2f}% >= "
                    f"{self.config.risk.max_equity_drawdown_pct}% threshold. "
                    f"Closed {closed} positions, cancelled {cancelled} orders.",
                    level=50,
                )
                for sym_state in self.states.values():
                    sym_state.transition(EAState.STANDBY, "Emergency drawdown close")
                    results[sym_state.symbol] = "EMERGENCY_CLOSE"
                return results

        if self.emergency_triggered:
            for sym_state in self.states.values():
                results[sym_state.symbol] = "EMERGENCY_HALTED"
            return results

        # 2. Daily Profit Target Check
        if not self.daily_target_hit and self.starting_equity > 0:
            daily_pnl = get_daily_pnl(magic)
            target_hit, profit_pct = is_daily_target_reached(
                daily_pnl, self.starting_equity,
                self.config.risk.daily_profit_target_pct,
            )
            if target_hit:
                self.daily_target_hit = True
                cancelled = cancel_pending_orders(magic=magic)
                log_system(
                    f"🎯 Daily target reached! +{profit_pct:.2f}% "
                    f"(target: +{self.config.risk.daily_profit_target_pct}%). "
                    f"Cancelled {cancelled} pending orders. New trades disabled.",
                )

        if self.daily_target_hit:
            block_new_trades = True

        # 3. Margin Level Check
        margin_ok, margin_lvl = check_margin_level(
            health.margin_level,
            self.config.account_safety.min_margin_level_pct,
        )
        if not margin_ok:
            block_new_trades = True
            log_trade_rejected(
                "PORTFOLIO",
                f"Margin level too low: {margin_lvl:.0f}% < "
                f"{self.config.account_safety.min_margin_level_pct:.0f}%",
            )

        # 4. Max Open Trades Check
        all_positions = get_open_positions(magic=magic)
        open_count = len(all_positions) if all_positions else 0
        can_open_more = check_max_open_trades(
            open_count,
            self.config.account_safety.max_open_trades_total,
        )
        if not can_open_more:
            block_new_trades = True

        # Store health for logging
        self._last_health = health
        self._open_count = open_count

        # ── Account Health Dashboard (every tick) ──
        daily_pnl_usd = get_daily_pnl(magic)
        daily_pnl_pct = 0.0
        if self.starting_equity > 0:
            daily_pnl_pct = (daily_pnl_usd / self.starting_equity) * 100.0

        log_account_health(
            equity=health.equity,
            margin_level=health.margin_level,
            daily_pnl_pct=daily_pnl_pct,
            daily_pnl_usd=daily_pnl_usd,
            balance=health.balance,
            unrealized_pnl=health.profit,
        )
        log_portfolio_status(
            active_trades=open_count,
            max_trades=self.config.account_safety.max_open_trades_total,
            symbols_scanning=len(self.config.symbols),
            daily_target_hit=self.daily_target_hit,
            emergency_halted=self.emergency_triggered,
        )

        # ══════════════════════════════════════════════════════════
        # PER-SYMBOL EVALUATION
        # ══════════════════════════════════════════════════════════

        for symbol, sym_state in self.states.items():
            # If new trades blocked, only monitor existing positions
            if block_new_trades and sym_state.state not in (
                EAState.IN_TRADE, EAState.PENDING_ORDER,
            ):
                if self.daily_target_hit:
                    results[symbol] = "DAILY_TARGET_REACHED"
                elif not can_open_more:
                    results[symbol] = f"MAX_TRADES_REACHED ({open_count}/{self.config.account_safety.max_open_trades_total})"
                else:
                    results[symbol] = "NEW_TRADES_BLOCKED"
                continue

            action = self.evaluate(sym_state)
            results[symbol] = action

        return results

    def evaluate(self, sym_state: SymbolState) -> str:
        """
        Main evaluation function for a single symbol.
        Runs through all checks and state transitions.

        Returns:
            String describing the action taken.
        """
        symbol = sym_state.symbol
        now_utc = datetime.now(timezone.utc)

        # ══════════════════════════════════════════════════════════════
        # GLOBAL FILTERS (apply in all states)
        # ══════════════════════════════════════════════════════════════

        # 1. Trading hours check
        if not is_trading_hours(now_utc, self.config.time_filter):
            if sym_state.state == EAState.PENDING_ORDER:
                return "OUTSIDE_HOURS_PENDING_HELD"
            if sym_state.state == EAState.IN_TRADE:
                # Still monitor break-even outside hours
                return self._handle_in_trade(sym_state)
            if sym_state.state not in (EAState.STANDBY,):
                sym_state.transition(EAState.STANDBY, "Outside trading hours")
            return "OUTSIDE_TRADING_HOURS"

        # 2. Daily loss check
        current_equity = get_account_equity()
        if self.starting_equity > 0:
            can_trade, loss_pct = check_daily_loss(
                current_equity, self.starting_equity,
                self.config.risk.max_daily_loss_percent,
            )
            if not can_trade:
                if sym_state.state == EAState.PENDING_ORDER:
                    cancel_pending_orders(symbol, self.config.execution.magic_number)
                if sym_state.state != EAState.IN_TRADE:
                    sym_state.transition(EAState.STANDBY, f"Daily loss limit hit: {loss_pct:.2f}%")
                log_trade_rejected(symbol, f"Daily loss limit reached: {loss_pct:.2f}%")
                return "DAILY_LOSS_LIMIT"

        # 3. News blackout check
        is_blackout, news_event = is_news_blackout(symbol, now_utc, self.config.news)
        if is_blackout:
            if sym_state.state == EAState.PENDING_ORDER:
                cancelled = cancel_pending_orders(symbol, self.config.execution.magic_number)
                sym_state.transition(
                    EAState.STANDBY,
                    f"News blackout: {news_event.title if news_event else 'Unknown'}, "
                    f"cancelled {cancelled} orders",
                )
            elif sym_state.state not in (EAState.STANDBY, EAState.IN_TRADE):
                sym_state.transition(EAState.STANDBY, "News blackout active")
            log_trade_rejected(
                symbol, f"News blackout: {news_event.title if news_event else 'event'}",
                state=sym_state.state.value,
            )
            return "NEWS_BLACKOUT"

        # 4. Spread check
        price_data = get_current_price(symbol)
        if price_data is None:
            return "NO_PRICE_DATA"

        sym_info = get_symbol_info(symbol)
        if sym_info is None:
            return "NO_SYMBOL_INFO"

        spread_ok, spread_pips = check_spread(
            int(price_data["spread"] / sym_info.point),
            symbol,
            sym_info.point,
            self.config.risk.max_spread_pips,
        )
        if not spread_ok and sym_state.state not in (EAState.IN_TRADE, EAState.PENDING_ORDER):
            log_trade_rejected(
                symbol, f"Spread too wide: {spread_pips:.1f} pips",
                state=sym_state.state.value,
            )
            return "SPREAD_TOO_WIDE"

        # ══════════════════════════════════════════════════════════════
        # STATE-SPECIFIC LOGIC
        # ══════════════════════════════════════════════════════════════

        if sym_state.state == EAState.IN_TRADE:
            return self._handle_in_trade(sym_state)

        if sym_state.state == EAState.PENDING_ORDER:
            return self._handle_pending_order(sym_state)

        # For STANDBY, ZONE_ALERT, CONFIRMATION: run top-down analysis
        return self._run_top_down_analysis(sym_state, price_data, sym_info)

    # ─── Top-Down Analysis Pipeline (with New Bar optimization) ──────

    def _run_top_down_analysis(
        self,
        sym_state: SymbolState,
        price_data: dict,
        sym_info,
    ) -> str:
        """
        Execute D1→H4→H1 analysis pipeline with resource optimization.

        - D1 trend: recalculates ONLY on D1 new bar
        - H4 zones: recalculates ONLY on H4 new bar
        - H1 confirmation: runs on every tick ONLY when in ZONE_ALERT+
        """
        symbol = sym_state.symbol
        current_price = price_data["bid"]

        # ── Step 1: D1 Trend (only on new D1 bar) ──
        d1_rates = get_rates(symbol, TF_D1, self.config.market_structure.d1_bars_to_fetch)
        if d1_rates is None or len(d1_rates) < 20:
            log_trade_rejected(symbol, "Insufficient D1 data")
            return "INSUFFICIENT_D1_DATA"

        d1_new_bar = self.bar_detector.is_new_bar(symbol, TF_D1, d1_rates)

        if d1_new_bar or sym_state.trend == Direction.RANGING:
            # Recalculate D1 trend
            trend, swing_points = analyze_d1_trend(d1_rates, self.config.market_structure)
            sym_state.trend = trend
            sym_state.swing_points_d1 = swing_points
            if d1_new_bar:
                log_system(f"{symbol}: D1 new bar → trend recalculated: {trend.value}")
        else:
            trend = sym_state.trend

        if trend == Direction.RANGING:
            if sym_state.state != EAState.STANDBY:
                sym_state.transition(EAState.STANDBY, "D1 trend is RANGING — no trade")
            log_trade_rejected(symbol, "D1 trend is RANGING", state="STANDBY")
            return "TREND_RANGING"

        # ── Step 2: H4 Zone Check (only on new H4 bar) ──
        h4_rates = get_rates(symbol, TF_H4, self.config.zones.lookback_bars)
        if h4_rates is None or len(h4_rates) < 20:
            log_trade_rejected(symbol, "Insufficient H4 data")
            return "INSUFFICIENT_H4_DATA"

        h4_new_bar = self.bar_detector.is_new_bar(symbol, TF_H4, h4_rates)

        if h4_new_bar or not sym_state.all_zones_h4:
            # Recalculate H4 zones
            h4_highs = h4_rates["high"]
            h4_lows = h4_rates["low"]
            h4_closes = h4_rates["close"]

            all_zones = identify_zones(h4_highs, h4_lows, h4_closes, config=self.config.zones)
            aligned_zones = filter_zones_by_trend(all_zones, trend)
            sym_state.all_zones_h4 = all_zones
            sym_state.aligned_zones_h4 = aligned_zones
            if h4_new_bar:
                log_system(
                    f"{symbol}: H4 new bar → {len(all_zones)} zones found, "
                    f"{len(aligned_zones)} aligned with {trend.value}"
                )
        else:
            all_zones = sym_state.all_zones_h4
            aligned_zones = sym_state.aligned_zones_h4

        # Zone proximity check (runs every tick — lightweight)
        active_zone = is_price_in_zone(
            current_price, aligned_zones,
            self.config.zones.proximity_pips,
            sym_info.point * 10,
        )

        if active_zone is None:
            if sym_state.state != EAState.STANDBY:
                sym_state.transition(EAState.STANDBY, "Price not near any H4 zone")
            return "STANDBY_NO_ZONE"

        # Price is near a zone!
        sym_state.active_zone = active_zone
        if sym_state.state == EAState.STANDBY:
            sym_state.transition(
                EAState.ZONE_ALERT,
                f"Price near {active_zone.type.value} zone "
                f"[{active_zone.lower:.5f} - {active_zone.upper:.5f}]",
            )

        # ── Step 3: H1 Confirmation (tick-by-tick ONLY in ZONE_ALERT+) ──
        # This is the only step that runs on every tick, and only when
        # we're already in a zone alert state
        h1_rates = get_rates(symbol, TF_H1, self.config.signal.h1_bars_to_fetch)
        if h1_rates is None or len(h1_rates) < 10:
            log_trade_rejected(symbol, "Insufficient H1 data")
            return "INSUFFICIENT_H1_DATA"

        h1_opens = h1_rates["open"]
        h1_highs = h1_rates["high"]
        h1_lows = h1_rates["low"]
        h1_closes = h1_rates["close"]

        signals = detect_reversal_signals(
            h1_opens, h1_highs, h1_lows, h1_closes,
            trend, self.config.signal,
        )

        if not signals:
            return "ZONE_ALERT_NO_SIGNAL"

        sym_state.detected_signals = signals
        best_signal = signals[0]

        if sym_state.state == EAState.ZONE_ALERT:
            sym_state.transition(
                EAState.CONFIRMATION,
                f"H1 {best_signal.pattern} detected (strength={best_signal.strength:.2f})",
            )

        # ── Step 4: Fibonacci + Entry Calculation ──
        fib_swings = extract_fib_swings(h1_highs, h1_lows, trend)
        if fib_swings is None:
            log_trade_rejected(symbol, "Could not extract Fibo swing points")
            sym_state.transition(EAState.STANDBY, "Fibo extraction failed")
            return "FIBO_EXTRACTION_FAILED"

        swing_low, swing_high = fib_swings
        fib_levels = calculate_fibonacci(swing_low, swing_high, trend)
        sym_state.fib_levels = fib_levels

        entry_price = fib_levels.get_entry_price()

        # ── Step 5: SL/TP/RR Validation ──
        point_value = sym_info.point * 10

        if trend == Direction.UPTREND:
            sl_price = calculate_sl(swing_low, trend, self.config.risk.sl_buffer_pips, point_value)
        else:
            sl_price = calculate_sl(swing_high, trend, self.config.risk.sl_buffer_pips, point_value)

        sl_pips = price_to_pips(abs(entry_price - sl_price), point_value)

        tp_price = calculate_tp(entry_price, sl_price, trend, self.config.risk.min_rr_ratio)

        opposing_zone_price = self._find_opposing_zone(all_zones, trend, entry_price)

        rr_valid, actual_rr, rr_reason = validate_rr(
            entry_price, sl_price, tp_price, opposing_zone_price,
            trend, self.config.risk.min_rr_ratio,
        )

        if not rr_valid:
            log_trade_rejected(
                symbol, f"RR validation failed: {rr_reason}",
                state=sym_state.state.value,
                details={
                    "entry": entry_price, "sl": sl_price, "tp": tp_price,
                    "actual_rr": actual_rr,
                },
            )
            sym_state.transition(EAState.STANDBY, f"RR rejected: {rr_reason}")
            return "RR_REJECTED"

        # ── Step 6: Calculate Lot & Place Order ──
        equity = get_account_equity()
        from risk_manager import SymbolInfo as RMSymbolInfo
        rm_symbol_info = RMSymbolInfo(
            name=sym_info.name,
            point=sym_info.point,
            digits=sym_info.digits,
            trade_tick_value=sym_info.trade_tick_value,
            trade_tick_size=sym_info.trade_tick_size,
            volume_min=sym_info.volume_min,
            volume_max=sym_info.volume_max,
            volume_step=sym_info.volume_step,
        )

        lot_size = calculate_lot_size(equity, sl_pips, rm_symbol_info, self.config.risk)

        # ── Step 7: Place Limit Order ──
        result: OrderResult = place_limit_order(
            symbol=symbol,
            direction=trend,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            lot_size=lot_size,
            config=self.config.execution,
        )

        if result.status == OrderStatus.SUCCESS:
            sym_state.pending_ticket = result.ticket
            sym_state.entry_price_for_be = entry_price  # store for break-even
            sym_state.transition(
                EAState.PENDING_ORDER,
                f"Limit order #{result.ticket} placed @ {entry_price:.5f}, "
                f"SL={sl_price:.5f}, TP={tp_price:.5f}, Lot={lot_size}, RR=1:{actual_rr:.1f}",
            )
            return "ORDER_PLACED"
        else:
            sym_state.transition(EAState.STANDBY, f"Order failed: {result.message}")
            return "ORDER_FAILED"

    # ─── State Handlers ─────────────────────────────────────────────────

    def _handle_pending_order(self, sym_state: SymbolState) -> str:
        """Check if pending order was filled or expired."""
        orders = get_pending_orders(
            sym_state.symbol, self.config.execution.magic_number,
        )

        our_tickets = [o for o in orders if o.ticket == sym_state.pending_ticket]

        if not our_tickets:
            positions = get_open_positions(
                sym_state.symbol, self.config.execution.magic_number,
            )
            if positions:
                sym_state.break_even_applied = False
                sym_state.transition(
                    EAState.IN_TRADE,
                    f"Pending order #{sym_state.pending_ticket} filled",
                )
                return "ORDER_FILLED"
            else:
                sym_state.transition(
                    EAState.STANDBY,
                    f"Pending order #{sym_state.pending_ticket} expired/cancelled",
                )
                sym_state.pending_ticket = 0
                return "ORDER_EXPIRED"

        return "PENDING_WAITING"

    def _handle_in_trade(self, sym_state: SymbolState) -> str:
        """
        Monitor open position:
        - Check if position is still open (SL/TP managed by MT5)
        - Apply Break Even when RR 1:1 reached
        """
        positions = get_open_positions(
            sym_state.symbol, self.config.execution.magic_number,
        )

        if not positions:
            sym_state.transition(
                EAState.STANDBY,
                "Position closed (SL/TP hit or manual close)",
            )
            return "POSITION_CLOSED"

        # ── Break Even Check ──
        if not sym_state.break_even_applied and self.be_config.enabled:
            for pos in positions:
                price_data = get_current_price(sym_state.symbol)
                if price_data is None:
                    continue

                # Determine direction from position type
                # MT5: type 0 = BUY, type 1 = SELL
                if pos.type == 0:
                    direction = Direction.UPTREND
                    current_check_price = price_data["bid"]
                else:
                    direction = Direction.DOWNTREND
                    current_check_price = price_data["ask"]

                if should_apply_break_even(
                    entry_price=pos.price_open,
                    current_price=current_check_price,
                    sl_price=pos.sl,
                    tp_price=pos.tp,
                    direction=direction,
                    be_config=self.be_config,
                ):
                    # Calculate new BE SL
                    point_value = 0.0001  # EUR pairs
                    sym_info = get_symbol_info(sym_state.symbol)
                    if sym_info:
                        point_value = sym_info.point * 10

                    new_sl = get_break_even_sl(
                        entry_price=pos.price_open,
                        direction=direction,
                        spread_buffer_pips=self.be_config.spread_buffer_pips,
                        point_value=point_value,
                    )

                    # Modify position SL
                    result = modify_position_sl(
                        ticket=pos.ticket,
                        new_sl=new_sl,
                        symbol=sym_state.symbol,
                        current_tp=pos.tp,
                        config=self.config.execution,
                    )

                    if result.status == OrderStatus.SUCCESS:
                        sym_state.break_even_applied = True
                        log_system(
                            f"🔒 {sym_state.symbol}: Break Even applied! "
                            f"SL moved to {new_sl:.5f} (entry={pos.price_open:.5f})"
                        )
                        return "BREAK_EVEN_APPLIED"

        return "IN_TRADE_MONITORING"

    # ─── Helpers ─────────────────────────────────────────────────────────

    def _find_opposing_zone(
        self,
        all_zones: List[Zone],
        trend: Direction,
        entry_price: float,
    ) -> Optional[float]:
        """
        Find the nearest opposing zone price.
        For UPTREND (buy): find nearest resistance above entry.
        For DOWNTREND (sell): find nearest support below entry.
        """
        if trend == Direction.UPTREND:
            resistance_zones = [z for z in all_zones if z.type == ZoneType.RESISTANCE]
            above = [z for z in resistance_zones if z.lower > entry_price]
            if above:
                return min(above, key=lambda z: z.lower).lower
        else:
            support_zones = [z for z in all_zones if z.type == ZoneType.SUPPORT]
            below = [z for z in support_zones if z.upper < entry_price]
            if below:
                return max(below, key=lambda z: z.upper).upper

        return None
