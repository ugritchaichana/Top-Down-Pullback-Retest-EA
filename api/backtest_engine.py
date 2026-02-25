"""
Backtest Engine — Simulates trading on historical MT5 data using the EA's rules.

Usage:
    POST /api/backtest with { symbol, start_date, end_date }
    Returns: KPIs, equity curve, and trade list.
"""

import sys
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
import numpy as np

# Add parent directory so we can import EA modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import TradingConfig, Direction


@dataclass
class BacktestTrade:
    """A simulated trade."""
    id: int = 0
    symbol: str = ""
    direction: str = ""
    entry_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    lot: float = 0.01
    open_time: str = ""
    close_time: str = ""
    close_price: float = 0.0
    pnl: float = 0.0
    pnl_pips: float = 0.0
    rr_actual: float = 0.0
    status: str = "OPEN"
    break_even_applied: bool = False
    d1_trend: str = ""
    h4_zone_type: str = ""
    h1_pattern: str = ""
    fib_level: float = 0.0
    rules_matched: List[str] = field(default_factory=list)
    close_reason: str = ""


@dataclass
class BacktestResult:
    """Complete backtest result."""
    symbol: str = ""
    start_date: str = ""
    end_date: str = ""
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    net_profit: float = 0.0
    avg_rr: float = 0.0
    max_consecutive_losses: int = 0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    avg_trade_duration: str = ""
    equity_curve: List[Dict] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    signals_generated: int = 0
    signals_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    status: str = "completed"
    error: str = ""
    execution_time: float = 0.0


@dataclass
class PortfolioBacktestResult:
    """Complete portfolio (multi-symbol) backtest result."""
    symbols: List[str] = field(default_factory=list)
    start_date: str = ""
    end_date: str = ""
    initial_balance: float = 10000.0
    final_equity: float = 0.0
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    net_profit: float = 0.0
    avg_rr: float = 0.0
    max_consecutive_losses: int = 0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    equity_curve: List[Dict] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    per_symbol_stats: Dict[str, Dict] = field(default_factory=dict)
    daily_target_stops: int = 0
    days_target_reached: List[str] = field(default_factory=list)
    daily_loss_stops: int = 0
    drawdown_lot_reductions: int = 0
    max_concurrent_positions: int = 0
    signals_generated: int = 0
    signals_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    status: str = "completed"
    error: str = ""
    execution_time: float = 0.0


def _rates_to_arrays(rates) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert MT5 rates to separate OHLC numpy arrays."""
    opens = np.array([float(r['open']) for r in rates])
    highs = np.array([float(r['high']) for r in rates])
    lows = np.array([float(r['low']) for r in rates])
    closes = np.array([float(r['close']) for r in rates])
    return opens, highs, lows, closes


def run_backtest(
    symbol: str,
    start_date: str,
    end_date: str,
    initial_balance: float = 10000.0,
    risk_percent: float = 1.0,
    min_rr: float = 3.0,
    sl_buffer_pips: float = 5.0,
    use_fib: bool = True,
    use_zones: bool = True,
    use_break_even: bool = True,
) -> BacktestResult:
    """
    Run a backtest simulation on historical data.
    """
    import time
    start_time = time.time()

    result = BacktestResult(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )

    config = TradingConfig()

    try:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            result.status = "error"
            result.error = "Failed to initialize MT5. Make sure MT5 is running."
            return result

        # Parse dates
        dt_start = datetime.strptime(start_date, "%Y-%m-%d")
        dt_end = datetime.strptime(end_date, "%Y-%m-%d")

        # Ensure symbol is in Market Watch
        if not mt5.symbol_select(symbol, True):
            # Try common variations
            variations = [symbol, f"{symbol}.iux", f"{symbol}.", f"{symbol}m", f"{symbol}M"]
            found = False
            for var in variations:
                if mt5.symbol_select(var, True):
                    symbol = var
                    found = True
                    break
            if not found:
                # List available symbols containing the base currencies
                base = symbol[:3] if len(symbol) >= 6 else symbol
                all_symbols = mt5.symbols_get()
                matching = [s.name for s in (all_symbols or []) if base in s.name][:10]
                result.status = "error"
                result.error = (f"Symbol '{symbol}' not found in MT5 Market Watch. "
                               f"Available similar symbols: {', '.join(matching) if matching else 'none found'}. "
                               f"Check your broker's symbol naming convention.")
                mt5.shutdown()
                return result

        # Fetch historical data
        rates_d1 = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_D1,
                                         dt_start - timedelta(days=60), dt_end)
        rates_h4 = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_H4,
                                         dt_start - timedelta(days=30), dt_end)
        rates_h1 = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_H1,
                                         dt_start, dt_end)

        if rates_d1 is None or rates_h4 is None or rates_h1 is None:
            err = mt5.last_error()
            result.status = "error"
            result.error = (f"Failed to fetch historical data for {symbol}. "
                          f"MT5 error: {err}. "
                          f"Make sure the symbol is visible in Market Watch and has history loaded.")
            mt5.shutdown()
            return result

        if len(rates_h1) == 0:
            result.status = "error"
            result.error = "No H1 data available for the selected date range."
            mt5.shutdown()
            return result

        # Get symbol info
        sym_info = mt5.symbol_info(symbol)
        if sym_info is None:
            result.status = "error"
            result.error = f"Symbol {symbol} not found in MT5."
            mt5.shutdown()
            return result

        point = sym_info.point
        pip_value = point * 10  # For 5-digit brokers

        mt5.shutdown()

        # Import EA modules (after MT5 is ready)
        from market_structure import detect_swing_points, classify_trend
        from zone_identifier import identify_zones, is_price_in_zone, filter_zones_by_trend
        from signal_generator import (
            detect_reversal_signals, calculate_fibonacci,
            extract_fib_swings, FibLevels,
        )
        from risk_manager import (
            calculate_sl, calculate_tp, validate_rr,
            check_spread, SymbolInfo,
        )

        # Build SymbolInfo for risk_manager
        sym_rm = SymbolInfo(
            name=symbol,
            point=sym_info.point,
            digits=sym_info.digits,
            trade_tick_value=sym_info.trade_tick_value,
            trade_tick_size=sym_info.trade_tick_size,
            volume_min=sym_info.volume_min,
            volume_max=sym_info.volume_max,
            volume_step=sym_info.volume_step,
        )

        # ── Run simulation ──
        balance = initial_balance
        equity_curve = [{"time": start_date, "equity": balance}]
        trades: List[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None
        trade_counter = 0
        daily_pnl = 0.0
        last_d1_idx = 0
        last_h4_idx = 0
        current_trend = Direction.RANGING
        current_zones = []
        rejection_reasons: Dict[str, int] = {}

        def reject(reason: str):
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            result.signals_rejected += 1

        # Precompute D1 arrays
        d1_highs = np.array([float(r['high']) for r in rates_d1])
        d1_lows = np.array([float(r['low']) for r in rates_d1])

        # Precompute H4 arrays
        h4_highs = np.array([float(r['high']) for r in rates_h4])
        h4_lows = np.array([float(r['low']) for r in rates_h4])
        h4_closes = np.array([float(r['close']) for r in rates_h4])

        # Walk through H1 bars
        for i in range(50, len(rates_h1)):
            bar = rates_h1[i]
            bar_time = datetime.utcfromtimestamp(int(bar['time']))
            bar_close = float(bar['close'])
            bar_high = float(bar['high'])
            bar_low = float(bar['low'])

            # ── Check open trade ──
            if open_trade is not None:
                hit_sl = False
                hit_tp = False

                if open_trade.direction == "BUY":
                    hit_sl = bar_low <= open_trade.sl
                    hit_tp = bar_high >= open_trade.tp
                else:
                    hit_sl = bar_high >= open_trade.sl
                    hit_tp = bar_low <= open_trade.tp

                if hit_sl:
                    _close_trade(open_trade, open_trade.sl, bar_time, "SL Hit", pip_value)
                elif hit_tp:
                    _close_trade(open_trade, open_trade.tp, bar_time, "TP Hit", pip_value)
                else:
                    # Check break-even (simple: if price moved 1:1 RR in favor)
                    if use_break_even and not open_trade.break_even_applied:
                        sl_dist = abs(open_trade.entry_price - open_trade.sl)
                        if open_trade.direction == "BUY" and bar_close >= open_trade.entry_price + sl_dist:
                            open_trade.sl = open_trade.entry_price + (point * 10)
                            open_trade.break_even_applied = True
                        elif open_trade.direction == "SELL" and bar_close <= open_trade.entry_price - sl_dist:
                            open_trade.sl = open_trade.entry_price - (point * 10)
                            open_trade.break_even_applied = True

                if open_trade.status == "CLOSED":
                    balance += open_trade.pnl
                    daily_pnl += open_trade.pnl
                    trades.append(open_trade)
                    equity_curve.append({
                        "time": bar_time.isoformat(),
                        "equity": round(balance, 2),
                    })
                    open_trade = None
                continue

            # ── Reset daily PnL at midnight ──
            if bar_time.hour == 0:
                daily_pnl = 0.0

            # ── Daily loss check ──
            if daily_pnl <= -(initial_balance * 0.03):
                continue

            # ── D1 Trend ──
            d1_bar_idx = _find_bar_for_time(rates_d1, int(bar['time']))
            if d1_bar_idx > last_d1_idx and d1_bar_idx >= 20:
                last_d1_idx = d1_bar_idx
                d1_h = d1_highs[max(0, d1_bar_idx - 120):d1_bar_idx + 1]
                d1_l = d1_lows[max(0, d1_bar_idx - 120):d1_bar_idx + 1]
                swings = detect_swing_points(d1_h, d1_l, lookback=config.market_structure.swing_lookback)
                current_trend = classify_trend(swings, min_swings=config.market_structure.min_swings_for_trend)

            if current_trend == Direction.RANGING:
                continue

            # ── H4 Zones ──
            h4_bar_idx = _find_bar_for_time(rates_h4, int(bar['time']))
            if h4_bar_idx > last_h4_idx and h4_bar_idx >= 20:
                last_h4_idx = h4_bar_idx
                h4_h = h4_highs[max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                h4_l = h4_lows[max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                h4_c = h4_closes[max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                all_zones = identify_zones(h4_h, h4_l, h4_c, config=config.zones)
                current_zones = filter_zones_by_trend(all_zones, current_trend)

            if use_zones:
                if not current_zones:
                    continue

                active_zone = is_price_in_zone(
                    bar_close, current_zones,
                    proximity_pips=config.zones.proximity_pips,
                    point_value=point,
                )
                if active_zone is None:
                    continue
            else:
                active_zone = None

            # ── H1 Signals ──
            h1_slice = rates_h1[max(0, i - 100):i + 1]
            h1_opens, h1_highs, h1_lows, h1_closes = _rates_to_arrays(h1_slice)

            signals = detect_reversal_signals(
                opens=h1_opens,
                highs=h1_highs,
                lows=h1_lows,
                closes=h1_closes,
                trend=current_trend,
            )

            if not signals:
                continue

            result.signals_generated += 1
            signal = signals[0]

            # ── Fibonacci ──
            if use_fib:
                swings_fib = extract_fib_swings(
                    highs=h1_highs,
                    lows=h1_lows,
                    trend=current_trend,
                    lookback=30,
                )

                if swings_fib is None:
                    reject("No Fib Swings")
                    continue

                swing_low, swing_high = swings_fib
                try:
                    fib = calculate_fibonacci(swing_low, swing_high, current_trend)
                except ValueError:
                    reject("Invalid Fib")
                    continue

                entry = fib.get_entry_price()
            else:
                # Without Fib, use current close as entry
                entry = bar_close
                swing_low = min(h1_lows[-30:]) if len(h1_lows) >= 30 else min(h1_lows)
                swing_high = max(h1_highs[-30:]) if len(h1_highs) >= 30 else max(h1_highs)
                fib = None

            # ── SL / TP ──
            if current_trend == Direction.UPTREND:
                sl_swing = swing_low
            else:
                sl_swing = swing_high

            sl = calculate_sl(
                swing_price=sl_swing,
                direction=current_trend,
                buffer_pips=sl_buffer_pips,
                point_value=point,
            )

            tp = calculate_tp(
                entry_price=entry,
                sl_price=sl,
                direction=current_trend,
                min_rr=min_rr,
            )

            # ── RR Validation ──
            rr_ok, actual_rr, rr_msg = validate_rr(
                entry_price=entry,
                sl_price=sl,
                tp_price=tp,
                next_zone_price=None,
                direction=current_trend,
                min_rr=min_rr,
            )
            if not rr_ok:
                reject(rr_msg)
                continue

            # ── Spread check (simulated) ──
            spread_ok, spread_pips = check_spread(
                current_spread_points=15,  # ~1.5 pips for 5-digit
                symbol_name=symbol,
                point_value=point,
            )
            if not spread_ok:
                reject("Spread")
                continue

            # ── Lot size (simple risk-based) ──
            sl_pips = abs(entry - sl) / pip_value
            if sl_pips <= 0:
                reject("Zero SL")
                continue
            risk_amount = balance * (risk_percent / 100)
            lot = round(risk_amount / (sl_pips * 10), 2)  # $10/pip per lot
            lot = max(0.01, min(lot, 10.0))

            # ── Open trade ──
            trade_counter += 1
            direction_str = "BUY" if current_trend == Direction.UPTREND else "SELL"
            rules = [
                "R1:D1 Trend", "R2:H4 Zone", f"R3:{signal.pattern}",
                "R4:Fib Entry", "R5:SL Set", "R6:RR Valid", "R7:Lot Calc",
            ]

            open_trade = BacktestTrade(
                id=trade_counter,
                symbol=symbol,
                direction=direction_str,
                entry_price=round(entry, 5),
                sl=round(sl, 5),
                tp=round(tp, 5),
                lot=lot,
                open_time=bar_time.isoformat(),
                status="OPEN",
                d1_trend=current_trend.value if hasattr(current_trend, 'value') else str(current_trend),
                h4_zone_type=active_zone.type.value if (active_zone and hasattr(active_zone, 'type')) else "N/A",
                h1_pattern=signal.pattern,
                fib_level=round(fib.level_500, 5) if fib else 0.0,
                rules_matched=rules,
            )

        # Close any remaining open trade
        if open_trade is not None:
            last_bar = rates_h1[-1]
            last_time = datetime.utcfromtimestamp(int(last_bar['time']))
            _close_trade(open_trade, float(last_bar['close']), last_time, "End of Backtest", pip_value)
            balance += open_trade.pnl
            trades.append(open_trade)
            equity_curve.append({
                "time": last_time.isoformat(),
                "equity": round(balance, 2),
            })

        # ── Calculate results ──
        result.total_trades = len(trades)
        closed = [t for t in trades if t.status == "CLOSED"]
        result.wins = len([t for t in closed if t.pnl > 0])
        result.losses = len([t for t in closed if t.pnl <= 0])
        result.win_rate = round((result.wins / result.total_trades * 100) if result.total_trades > 0 else 0, 2)
        result.net_profit = round(sum(t.pnl for t in closed), 2)

        gross_profit = sum(t.pnl for t in closed if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in closed if t.pnl <= 0))
        result.profit_factor = round((gross_profit / gross_loss) if gross_loss > 0 else 0, 2)
        result.max_drawdown = round(_calc_max_dd(closed), 2)

        rr_vals = [t.rr_actual for t in closed if t.rr_actual != 0]
        result.avg_rr = round((sum(rr_vals) / len(rr_vals)) if rr_vals else 0, 2)
        result.max_consecutive_losses = _calc_max_consec_losses(closed)
        result.best_trade = round(max((t.pnl for t in closed), default=0), 2)
        result.worst_trade = round(min((t.pnl for t in closed), default=0), 2)

        result.equity_curve = equity_curve
        result.trades = [asdict(t) for t in trades]
        result.rejection_reasons = rejection_reasons
        result.execution_time = round(time.time() - start_time, 2)

    except ImportError as e:
        result.status = "error"
        result.error = f"Missing dependency: {e}. Make sure all EA modules are accessible."
    except Exception as e:
        import traceback
        result.status = "error"
        result.error = f"{str(e)}\n{traceback.format_exc()}"

    return result


def _close_trade(trade: BacktestTrade, close_price: float, close_time: datetime,
                 reason: str, pip_value: float):
    """Close a simulated trade and calculate PnL."""
    trade.close_price = round(close_price, 5)
    trade.close_time = close_time.isoformat()
    trade.close_reason = reason
    trade.status = "CLOSED"

    if trade.direction == "BUY":
        trade.pnl_pips = round((close_price - trade.entry_price) / pip_value, 1)
    else:
        trade.pnl_pips = round((trade.entry_price - close_price) / pip_value, 1)

    # PnL = pips * lot * $10/pip per standard lot
    trade.pnl = round(trade.pnl_pips * trade.lot * 10, 2)

    sl_dist = abs(trade.entry_price - trade.sl)
    if sl_dist > 0:
        if trade.direction == "BUY":
            trade.rr_actual = round((close_price - trade.entry_price) / sl_dist, 2)
        else:
            trade.rr_actual = round((trade.entry_price - close_price) / sl_dist, 2)


def _calc_max_dd(trades: List[BacktestTrade]) -> float:
    """Calculate max drawdown percentage."""
    if not trades:
        return 0.0
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        cum += t.pnl
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    return (max_dd / peak * 100) if peak > 0 else 0.0


def _calc_max_consec_losses(trades: List[BacktestTrade]) -> int:
    """Calculate max consecutive losses."""
    max_s = 0
    cur = 0
    for t in trades:
        if t.pnl <= 0:
            cur += 1
            max_s = max(max_s, cur)
        else:
            cur = 0
    return max_s


def _find_bar_for_time(rates, unix_time: int) -> int:
    """Find the bar index that corresponds to a given unix timestamp."""
    for i in range(len(rates) - 1, -1, -1):
        if int(rates[i]['time']) <= unix_time:
            return i
    return 0


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-SYMBOL PORTFOLIO BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════

def run_portfolio_backtest(
    symbols: List[str] = None,
    start_date: str = "2020-01-01",
    end_date: str = "2022-12-31",
    initial_balance: float = 10000.0,
    risk_percent: float = 1.0,
    min_rr: float = 3.0,
    sl_buffer_pips: float = 5.0,
    daily_profit_target_pct: float = 2.0,
    daily_loss_limit_pct: float = 3.0,
    max_equity_drawdown_pct: float = 5.0,
    max_open_trades: int = 3,
    use_fib: bool = True,
    use_zones: bool = True,
    use_break_even: bool = True,
) -> PortfolioBacktestResult:
    """
    Run a multi-symbol portfolio backtest with:
    - Shared equity across all symbols
    - Dynamic lot sizing based on current equity (compounding)
    - Daily profit target stop (+2% → disable new trades)
    - Daily loss limit (-3% → disable new trades)
    - Emergency drawdown hard stop (-5% → close all)
    - Max concurrent positions limit (3)

    Args:
        symbols: List of symbols to trade. Defaults to EA config symbols.
        start_date: Backtest start date (YYYY-MM-DD).
        end_date: Backtest end date (YYYY-MM-DD).
        initial_balance: Starting account balance.
        risk_percent: Risk per trade as % of current equity.
        min_rr: Minimum risk:reward ratio.
        sl_buffer_pips: SL buffer beyond swing point.
        daily_profit_target_pct: Daily profit target (%).
        daily_loss_limit_pct: Daily loss limit (%).
        max_equity_drawdown_pct: Emergency drawdown threshold (%).
        max_open_trades: Max simultaneous positions.
        use_fib: Use Fibonacci entry.
        use_zones: Use H4 zone filter.
        use_break_even: Apply break-even logic.

    Returns:
        PortfolioBacktestResult with aggregated stats.
    """
    import time as _time
    start_exec = _time.time()

    if symbols is None:
        symbols = ["EURUSD", "EURGBP", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]

    result = PortfolioBacktestResult(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        initial_balance=initial_balance,
    )

    config = TradingConfig()

    try:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            result.status = "error"
            result.error = "Failed to initialize MT5. Make sure MT5 is running."
            return result

        dt_start = datetime.strptime(start_date, "%Y-%m-%d")
        dt_end = datetime.strptime(end_date, "%Y-%m-%d")

        # ── Fetch data for all symbols ──
        symbol_data: Dict[str, Dict[str, Any]] = {}
        for sym in symbols:
            if not mt5.symbol_select(sym, True):
                # Try common broker variations
                variations = [sym, f"{sym}.iux", f"{sym}.", f"{sym}m"]
                found = False
                for var in variations:
                    if mt5.symbol_select(var, True):
                        sym = var
                        found = True
                        break
                if not found:
                    continue

            rates_d1 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_D1,
                                             dt_start - timedelta(days=60), dt_end)
            rates_h4 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_H4,
                                             dt_start - timedelta(days=30), dt_end)
            rates_h1 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_H1,
                                             dt_start, dt_end)
            sym_info = mt5.symbol_info(sym)

            if rates_d1 is None or rates_h4 is None or rates_h1 is None:
                continue
            if len(rates_h1) == 0 or sym_info is None:
                continue

            symbol_data[sym] = {
                "rates_d1": rates_d1,
                "rates_h4": rates_h4,
                "rates_h1": rates_h1,
                "sym_info": sym_info,
                "point": sym_info.point,
                "pip_value": sym_info.point * 10,
            }

        mt5.shutdown()

        if not symbol_data:
            result.status = "error"
            result.error = "No valid symbol data fetched. Check symbol names and MT5."
            return result

        # Import EA modules
        from market_structure import detect_swing_points, classify_trend
        from zone_identifier import identify_zones, is_price_in_zone, filter_zones_by_trend
        from signal_generator import (
            detect_reversal_signals, calculate_fibonacci,
            extract_fib_swings, FibLevels,
        )
        from risk_manager import (
            calculate_sl, calculate_tp, validate_rr,
            check_spread, SymbolInfo,
        )

        # ── Simulation state ──
        equity = initial_balance
        balance = initial_balance
        daily_starting_equity = initial_balance
        equity_curve = [{"time": start_date, "equity": equity}]
        all_trades: List[BacktestTrade] = []
        open_trades: Dict[str, BacktestTrade] = {}  # symbol → trade
        trade_counter = 0
        daily_pnl = 0.0
        current_date_str = ""
        daily_target_stopped = False
        emergency_stopped = False
        rejection_reasons: Dict[str, int] = {}
        daily_target_stops = 0
        daily_loss_stops = 0
        days_target_reached: List[str] = []
        drawdown_lot_reductions = 0
        max_concurrent = 0
        signals_generated = 0
        signals_rejected = 0
        baseline_lot_at_start = 0.0  # track lot reduction from equity decline

        # Per-symbol analysis state
        per_sym_state: Dict[str, Dict[str, Any]] = {}
        for sym in symbol_data:
            per_sym_state[sym] = {
                "last_d1_idx": 0,
                "last_h4_idx": 0,
                "current_trend": Direction.RANGING,
                "current_zones": [],
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "pnl": 0.0,
            }

        def reject(reason: str):
            nonlocal signals_rejected
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            signals_rejected += 1

        # ── Build unified H1 timeline from all symbols ──
        # Merge all H1 bar times into a sorted unique set for walk-forward
        all_h1_times = set()
        for sym, data in symbol_data.items():
            for bar in data["rates_h1"]:
                all_h1_times.add(int(bar['time']))
        sorted_times = sorted(all_h1_times)

        # Pre-compute per-symbol arrays
        sym_arrays: Dict[str, Dict] = {}
        for sym, data in symbol_data.items():
            d1 = data["rates_d1"]
            h4 = data["rates_h4"]
            sym_arrays[sym] = {
                "d1_highs": np.array([float(r['high']) for r in d1]),
                "d1_lows": np.array([float(r['low']) for r in d1]),
                "h4_highs": np.array([float(r['high']) for r in h4]),
                "h4_lows": np.array([float(r['low']) for r in h4]),
                "h4_closes": np.array([float(r['close']) for r in h4]),
            }

        # ── Walk through unified timeline ──
        for t_unix in sorted_times:
            bar_time = datetime.utcfromtimestamp(t_unix)
            date_str = bar_time.strftime("%Y-%m-%d")

            # ── Daily reset ──
            if date_str != current_date_str:
                current_date_str = date_str
                daily_starting_equity = equity
                daily_pnl = 0.0
                daily_target_stopped = False
                # Track reference lot for drawdown compounding detection
                baseline_lot_at_start = (equity * (risk_percent / 100.0)) / (50.0 * 10.0)

            # ── Emergency drawdown check ──
            if not emergency_stopped and daily_starting_equity > 0:
                dd_pct = ((daily_starting_equity - equity) / daily_starting_equity) * 100.0
                if dd_pct >= max_equity_drawdown_pct:
                    emergency_stopped = True
                    # Close all open trades at current prices
                    for sym, ot in list(open_trades.items()):
                        data = symbol_data[sym]
                        h1_idx = _find_bar_for_time(data["rates_h1"], t_unix)
                        close_price = float(data["rates_h1"][h1_idx]['close'])
                        _close_trade(ot, close_price, bar_time, "Emergency DD Close",
                                     data["pip_value"])
                        equity += ot.pnl
                        balance += ot.pnl
                        daily_pnl += ot.pnl
                        all_trades.append(ot)
                        per_sym_state[sym]["pnl"] += ot.pnl
                        if ot.pnl > 0:
                            per_sym_state[sym]["wins"] += 1
                        else:
                            per_sym_state[sym]["losses"] += 1
                    open_trades.clear()
                    equity_curve.append({
                        "time": bar_time.isoformat(),
                        "equity": round(equity, 2),
                    })
                    continue

            if emergency_stopped:
                continue

            # ── Process each symbol ──
            for sym, data in symbol_data.items():
                rates_h1 = data["rates_h1"]
                pip_value = data["pip_value"]
                point = data["point"]

                # Find this symbol's bar matching current time
                h1_idx = _find_bar_for_time(rates_h1, t_unix)
                if h1_idx < 50:
                    continue
                bar = rates_h1[h1_idx]
                if int(bar['time']) != t_unix:
                    continue  # this symbol has no bar at this time

                bar_close = float(bar['close'])
                bar_high = float(bar['high'])
                bar_low = float(bar['low'])

                # ── Check existing open trade for this symbol ──
                if sym in open_trades:
                    ot = open_trades[sym]
                    hit_sl = False
                    hit_tp = False

                    if ot.direction == "BUY":
                        hit_sl = bar_low <= ot.sl
                        hit_tp = bar_high >= ot.tp
                    else:
                        hit_sl = bar_high >= ot.sl
                        hit_tp = bar_low <= ot.tp

                    if hit_sl:
                        _close_trade(ot, ot.sl, bar_time, "SL Hit", pip_value)
                    elif hit_tp:
                        _close_trade(ot, ot.tp, bar_time, "TP Hit", pip_value)
                    else:
                        # Break-even check
                        if use_break_even and not ot.break_even_applied:
                            sl_dist = abs(ot.entry_price - ot.sl)
                            if (ot.direction == "BUY"
                                    and bar_close >= ot.entry_price + sl_dist):
                                ot.sl = ot.entry_price + (point * 10)
                                ot.break_even_applied = True
                            elif (ot.direction == "SELL"
                                  and bar_close <= ot.entry_price - sl_dist):
                                ot.sl = ot.entry_price - (point * 10)
                                ot.break_even_applied = True

                    if ot.status == "CLOSED":
                        equity += ot.pnl
                        balance += ot.pnl
                        daily_pnl += ot.pnl
                        all_trades.append(ot)
                        per_sym_state[sym]["pnl"] += ot.pnl
                        if ot.pnl > 0:
                            per_sym_state[sym]["wins"] += 1
                        else:
                            per_sym_state[sym]["losses"] += 1
                        del open_trades[sym]
                        equity_curve.append({
                            "time": bar_time.isoformat(),
                            "equity": round(equity, 2),
                        })
                    continue  # skip signal scanning if we had an open trade

                # ── Portfolio guards: skip new entries? ──
                # Daily profit target
                if daily_target_stopped:
                    continue
                if daily_starting_equity > 0:
                    pnl_pct = (daily_pnl / daily_starting_equity) * 100.0
                    if pnl_pct >= daily_profit_target_pct:
                        daily_target_stopped = True
                        daily_target_stops += 1
                        days_target_reached.append(date_str)
                        continue

                # Daily loss limit
                if daily_starting_equity > 0:
                    loss_pct = (-daily_pnl / daily_starting_equity) * 100.0 if daily_pnl < 0 else 0.0
                    if loss_pct >= daily_loss_limit_pct:
                        daily_loss_stops += 1
                        continue

                # Max open trades
                if len(open_trades) >= max_open_trades:
                    continue

                # Already have a position on this symbol
                if sym in open_trades:
                    continue

                # ── D1 Trend ──
                st = per_sym_state[sym]
                arrs = sym_arrays[sym]
                d1_bar_idx = _find_bar_for_time(data["rates_d1"], t_unix)
                if d1_bar_idx > st["last_d1_idx"] and d1_bar_idx >= 20:
                    st["last_d1_idx"] = d1_bar_idx
                    d1_h = arrs["d1_highs"][max(0, d1_bar_idx - 120):d1_bar_idx + 1]
                    d1_l = arrs["d1_lows"][max(0, d1_bar_idx - 120):d1_bar_idx + 1]
                    swings = detect_swing_points(
                        d1_h, d1_l,
                        lookback=config.market_structure.swing_lookback,
                    )
                    st["current_trend"] = classify_trend(
                        swings,
                        min_swings=config.market_structure.min_swings_for_trend,
                    )

                current_trend = st["current_trend"]
                if current_trend == Direction.RANGING:
                    continue

                # ── H4 Zones ──
                h4_bar_idx = _find_bar_for_time(data["rates_h4"], t_unix)
                if h4_bar_idx > st["last_h4_idx"] and h4_bar_idx >= 20:
                    st["last_h4_idx"] = h4_bar_idx
                    h4_h = arrs["h4_highs"][max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                    h4_l = arrs["h4_lows"][max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                    h4_c = arrs["h4_closes"][max(0, h4_bar_idx - 100):h4_bar_idx + 1]
                    all_zones = identify_zones(h4_h, h4_l, h4_c, config=config.zones)
                    st["current_zones"] = filter_zones_by_trend(all_zones, current_trend)

                current_zones = st["current_zones"]

                if use_zones:
                    if not current_zones:
                        continue
                    active_zone = is_price_in_zone(
                        bar_close, current_zones,
                        proximity_pips=config.zones.proximity_pips,
                        point_value=point,
                    )
                    if active_zone is None:
                        continue
                else:
                    active_zone = None

                # ── H1 Signals ──
                h1_slice = rates_h1[max(0, h1_idx - 100):h1_idx + 1]
                h1_opens, h1_highs_arr, h1_lows_arr, h1_closes_arr = _rates_to_arrays(
                    h1_slice,
                )

                signals = detect_reversal_signals(
                    opens=h1_opens,
                    highs=h1_highs_arr,
                    lows=h1_lows_arr,
                    closes=h1_closes_arr,
                    trend=current_trend,
                )

                if not signals:
                    continue

                signals_generated += 1
                signal = signals[0]

                # ── Fibonacci ──
                if use_fib:
                    swings_fib = extract_fib_swings(
                        highs=h1_highs_arr,
                        lows=h1_lows_arr,
                        trend=current_trend,
                        lookback=30,
                    )
                    if swings_fib is None:
                        reject("No Fib Swings")
                        continue

                    swing_low, swing_high = swings_fib
                    try:
                        fib = calculate_fibonacci(swing_low, swing_high, current_trend)
                    except ValueError:
                        reject("Invalid Fib")
                        continue

                    entry = fib.get_entry_price()
                else:
                    entry = bar_close
                    swing_low = (min(h1_lows_arr[-30:])
                                 if len(h1_lows_arr) >= 30 else min(h1_lows_arr))
                    swing_high = (max(h1_highs_arr[-30:])
                                  if len(h1_highs_arr) >= 30 else max(h1_highs_arr))
                    fib = None

                # ── SL / TP ──
                sl_swing = swing_low if current_trend == Direction.UPTREND else swing_high
                sl = calculate_sl(
                    swing_price=sl_swing,
                    direction=current_trend,
                    buffer_pips=sl_buffer_pips,
                    point_value=point,
                )
                tp = calculate_tp(
                    entry_price=entry,
                    sl_price=sl,
                    direction=current_trend,
                    min_rr=min_rr,
                )

                # ── RR Validation ──
                rr_ok, actual_rr, rr_msg = validate_rr(
                    entry_price=entry,
                    sl_price=sl,
                    tp_price=tp,
                    next_zone_price=None,
                    direction=current_trend,
                    min_rr=min_rr,
                )
                if not rr_ok:
                    reject(rr_msg)
                    continue

                # ── Spread check (simulated) ──
                spread_ok, spread_pips = check_spread(
                    current_spread_points=15,
                    symbol_name=sym,
                    point_value=point,
                )
                if not spread_ok:
                    reject("Spread")
                    continue

                # ── Dynamic lot sizing based on CURRENT equity ──
                sl_pips = abs(entry - sl) / pip_value
                if sl_pips <= 0:
                    reject("Zero SL")
                    continue

                risk_amount = equity * (risk_percent / 100.0)
                lot = round(risk_amount / (sl_pips * 10.0), 2)
                lot = max(0.01, min(lot, 10.0))

                # Track if lot was reduced due to equity decline (compounding down)
                expected_full_lot = (initial_balance * (risk_percent / 100.0)) / (sl_pips * 10.0)
                if lot < expected_full_lot * 0.95:
                    drawdown_lot_reductions += 1

                # ── Open trade ──
                trade_counter += 1
                direction_str = "BUY" if current_trend == Direction.UPTREND else "SELL"
                rules = [
                    "R1:D1 Trend", "R2:H4 Zone",
                    f"R3:{signal.pattern}",
                    "R4:Fib Entry", "R5:SL Set", "R6:RR Valid", "R7:Lot Calc",
                ]

                trade = BacktestTrade(
                    id=trade_counter,
                    symbol=sym,
                    direction=direction_str,
                    entry_price=round(entry, 5),
                    sl=round(sl, 5),
                    tp=round(tp, 5),
                    lot=lot,
                    open_time=bar_time.isoformat(),
                    status="OPEN",
                    d1_trend=(current_trend.value if hasattr(current_trend, 'value')
                              else str(current_trend)),
                    h4_zone_type=(active_zone.type.value
                                  if (active_zone and hasattr(active_zone, 'type'))
                                  else "N/A"),
                    h1_pattern=signal.pattern,
                    fib_level=round(fib.level_500, 5) if fib else 0.0,
                    rules_matched=rules,
                )

                open_trades[sym] = trade
                per_sym_state[sym]["trades"] += 1
                max_concurrent = max(max_concurrent, len(open_trades))

        # ── Close remaining open trades ──
        for sym, ot in open_trades.items():
            data = symbol_data[sym]
            last_bar = data["rates_h1"][-1]
            last_time = datetime.utcfromtimestamp(int(last_bar['time']))
            _close_trade(ot, float(last_bar['close']), last_time,
                         "End of Backtest", data["pip_value"])
            equity += ot.pnl
            balance += ot.pnl
            all_trades.append(ot)
            per_sym_state[sym]["pnl"] += ot.pnl
            if ot.pnl > 0:
                per_sym_state[sym]["wins"] += 1
            else:
                per_sym_state[sym]["losses"] += 1
            equity_curve.append({
                "time": last_time.isoformat(),
                "equity": round(equity, 2),
            })

        # ── Aggregate results ──
        closed = [t for t in all_trades if t.status == "CLOSED"]
        result.final_equity = round(equity, 2)
        result.total_trades = len(closed)
        result.wins = len([t for t in closed if t.pnl > 0])
        result.losses = len([t for t in closed if t.pnl <= 0])
        result.win_rate = round(
            (result.wins / result.total_trades * 100) if result.total_trades > 0 else 0, 2,
        )
        result.net_profit = round(sum(t.pnl for t in closed), 2)

        gross_profit = sum(t.pnl for t in closed if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in closed if t.pnl <= 0))
        result.profit_factor = round(
            (gross_profit / gross_loss) if gross_loss > 0 else 0, 2,
        )
        result.max_drawdown_pct = round(_calc_max_dd(closed), 2)
        rr_vals = [t.rr_actual for t in closed if t.rr_actual != 0]
        result.avg_rr = round(
            (sum(rr_vals) / len(rr_vals)) if rr_vals else 0, 2,
        )
        result.max_consecutive_losses = _calc_max_consec_losses(closed)
        result.best_trade = round(max((t.pnl for t in closed), default=0), 2)
        result.worst_trade = round(min((t.pnl for t in closed), default=0), 2)
        result.equity_curve = equity_curve
        result.trades = [asdict(t) for t in all_trades]
        result.daily_target_stops = daily_target_stops
        result.days_target_reached = days_target_reached
        result.daily_loss_stops = daily_loss_stops
        result.drawdown_lot_reductions = drawdown_lot_reductions
        result.max_concurrent_positions = max_concurrent
        result.signals_generated = signals_generated
        result.signals_rejected = signals_rejected
        result.rejection_reasons = rejection_reasons

        # Per-symbol stats
        for sym, st in per_sym_state.items():
            sym_trades = st["trades"]
            result.per_symbol_stats[sym] = {
                "total_trades": sym_trades,
                "wins": st["wins"],
                "losses": st["losses"],
                "win_rate": round(
                    (st["wins"] / sym_trades * 100) if sym_trades > 0 else 0, 2,
                ),
                "net_pnl": round(st["pnl"], 2),
            }

        result.execution_time = round(_time.time() - start_exec, 2)

    except ImportError as e:
        result.status = "error"
        result.error = f"Missing dependency: {e}."
    except Exception as e:
        import traceback
        result.status = "error"
        result.error = f"{str(e)}\n{traceback.format_exc()}"

    return result
