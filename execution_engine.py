"""
Execution Engine module — MetaTrader 5 Order Management.
Handles all MT5 interactions: placing limit orders, cancelling pending orders,
querying positions, daily P&L tracking, and position modification.
Includes Exponential Backoff retry for transient broker errors.
"""

import time as _time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import List, Optional, Set

from config import Direction, ExecutionConfig
from logger import log_system, log_trade_entry, log_trade_rejected

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # allow module import for testing without MT5


# ─── Retryable Error Codes ───────────────────────────────────────────────────
# MT5 trade server errors that are transient and worth retrying
RETRYABLE_RETCODES: Set[int] = {
    10004,   # TRADE_RETCODE_REQUOTE
    10006,   # TRADE_RETCODE_REJECT (server busy)
    10007,   # TRADE_RETCODE_CANCEL (cancelled by dealer)
    10012,   # TRADE_RETCODE_INVALID_EXPIRATION
    10013,   # TRADE_RETCODE_ERROR (general error)
    10014,   # TRADE_RETCODE_DONE_PARTIAL
    10015,   # TRADE_RETCODE_ERROR (timeout)
    10021,   # TRADE_RETCODE_NO_CHANGES
    10024,   # TRADE_RETCODE_TOO_FREQUENT
    10031,   # TRADE_RETCODE_CONNECTION
    10033,   # TRADE_RETCODE_PRICE_OFF
}


# ─── Data Structures ─────────────────────────────────────────────────────────

class OrderStatus(Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    INVALID = "INVALID"


@dataclass
class OrderResult:
    """Result of an order placement attempt."""
    status: OrderStatus
    ticket: int = 0
    message: str = ""
    retcode: int = 0


# ─── MT5 Connection ─────────────────────────────────────────────────────────

def initialize_mt5() -> bool:
    """
    Initialize MetaTrader 5 connection.

    Returns:
        True if connection successful.
    """
    if mt5 is None:
        log_system("MetaTrader5 module not available", level=40)
        return False

    if not mt5.initialize():
        log_system(f"MT5 initialization failed: {mt5.last_error()}", level=40)
        return False

    info = mt5.terminal_info()
    if info is not None:
        log_system(f"MT5 connected: {info.name}, Build {info.build}")

    return True


def shutdown_mt5():
    """Gracefully shutdown MT5 connection."""
    if mt5 is not None:
        mt5.shutdown()
        log_system("MT5 connection closed")


# ─── Symbol Info ─────────────────────────────────────────────────────────────

def get_symbol_info(symbol: str):
    """
    Get symbol properties from MT5.

    Returns:
        mt5.SymbolInfo or None if symbol not found.
    """
    if mt5 is None:
        return None

    info = mt5.symbol_info(symbol)
    if info is None:
        log_system(f"Symbol {symbol} not found in MT5", level=40)
        return None

    # Ensure symbol is visible in Market Watch
    if not info.visible:
        mt5.symbol_select(symbol, True)

    return info


def get_current_price(symbol: str) -> Optional[dict]:
    """
    Get current bid/ask prices for a symbol.

    Returns:
        Dict with 'bid', 'ask', 'spread' or None.
    """
    if mt5 is None:
        return None

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None

    return {
        "bid": tick.bid,
        "ask": tick.ask,
        "spread": tick.ask - tick.bid,
        "time": tick.time,
    }


# ─── Rate Data Fetching ─────────────────────────────────────────────────────

def get_rates(symbol: str, timeframe, count: int):
    """
    Fetch OHLC candle data from MT5.

    Args:
        symbol: Trading symbol.
        timeframe: MT5 timeframe constant (e.g. mt5.TIMEFRAME_D1).
        count: Number of bars to fetch.

    Returns:
        Numpy structured array or None.
    """
    if mt5 is None:
        return None

    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    return rates


# ─── Order Placement ────────────────────────────────────────────────────────

def place_limit_order(
    symbol: str,
    direction: Direction,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    lot_size: float,
    config: Optional[ExecutionConfig] = None,
) -> OrderResult:
    """
    Place a Buy Limit or Sell Limit pending order.

    Args:
        symbol: Trading symbol.
        direction: UPTREND = Buy Limit, DOWNTREND = Sell Limit.
        entry_price: Limit order price.
        sl_price: Stop Loss price.
        tp_price: Take Profit price.
        lot_size: Position size in lots.
        config: Execution configuration.

    Returns:
        OrderResult with status and ticket.
    """
    if mt5 is None:
        return OrderResult(status=OrderStatus.FAILED, message="MT5 not available")

    if config is None:
        config = ExecutionConfig()

    # Determine order type
    if direction == Direction.UPTREND:
        order_type = mt5.ORDER_TYPE_BUY_LIMIT
        type_str = "BUY_LIMIT"
    else:
        order_type = mt5.ORDER_TYPE_SELL_LIMIT
        type_str = "SELL_LIMIT"

    # Calculate expiry time
    expiry_time = datetime.now(timezone.utc) + timedelta(hours=config.pending_order_expiry_hours)

    request = {
        "action": mt5.TRADE_ACTION_PENDING,
        "symbol": symbol,
        "volume": lot_size,
        "type": order_type,
        "price": entry_price,
        "sl": sl_price,
        "tp": tp_price,
        "deviation": config.slippage_points,
        "magic": config.magic_number,
        "comment": f"TDPR_{type_str}",
        "type_time": mt5.ORDER_TIME_SPECIFIED,
        "expiration": int(expiry_time.timestamp()),
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    # Retry logic with Exponential Backoff
    last_retcode = 0
    last_comment = ""

    for attempt in range(config.max_retries):
        result = mt5.order_send(request)

        if result is None:
            log_system(
                f"Order send returned None, attempt {attempt + 1}/{config.max_retries}",
                level=40,
            )
            last_retcode = -1
            last_comment = "order_send returned None"
        elif result.retcode == mt5.TRADE_RETCODE_DONE:
            log_trade_entry(
                symbol=symbol,
                direction=type_str,
                entry_price=entry_price,
                sl=sl_price,
                tp=tp_price,
                lot=lot_size,
                reason="Signal confirmed, limit order placed",
                details={"ticket": result.order, "attempt": attempt + 1},
            )
            return OrderResult(
                status=OrderStatus.SUCCESS,
                ticket=result.order,
                message="Order placed successfully",
                retcode=result.retcode,
            )
        else:
            last_retcode = result.retcode
            last_comment = getattr(result, "comment", "")
            error_msg = f"Order failed: retcode={last_retcode}, comment={last_comment}"

            # Check if error is retryable
            if last_retcode not in RETRYABLE_RETCODES:
                log_system(
                    f"{error_msg} — NON-RETRYABLE, aborting immediately",
                    level=50,  # CRITICAL
                )
                log_trade_rejected(
                    symbol=symbol,
                    reason=f"Non-retryable error: retcode={last_retcode} {last_comment}",
                    details={"entry": entry_price, "sl": sl_price, "tp": tp_price, "lot": lot_size},
                )
                return OrderResult(
                    status=OrderStatus.FAILED,
                    message=f"Non-retryable: {last_comment}",
                    retcode=last_retcode,
                )

            log_system(
                f"{error_msg}, attempt {attempt + 1}/{config.max_retries}",
                level=40,
            )

        # Exponential Backoff: 1s, 2s, 4s, ...
        if attempt < config.max_retries - 1:
            backoff_seconds = 2 ** attempt  # 1, 2, 4
            log_system(f"Retrying in {backoff_seconds}s (exponential backoff)...")
            _time.sleep(backoff_seconds)

    # All retries exhausted — log as CRITICAL
    log_system(
        f"CRITICAL: Order placement exhausted {config.max_retries} retries. "
        f"Last error: retcode={last_retcode}, comment={last_comment}",
        level=50,  # CRITICAL level
    )
    log_trade_rejected(
        symbol=symbol,
        reason=f"Order placement failed after {config.max_retries} retries",
        details={
            "entry": entry_price, "sl": sl_price, "tp": tp_price,
            "lot": lot_size, "last_retcode": last_retcode,
            "last_comment": last_comment,
        },
    )
    return OrderResult(
        status=OrderStatus.FAILED,
        message=f"Failed after {config.max_retries} retries (last: {last_comment})",
        retcode=last_retcode,
    )


# ─── Pending Order Management ───────────────────────────────────────────────

def get_pending_orders(
    symbol: Optional[str] = None,
    magic: Optional[int] = None,
) -> list:
    """Get pending orders, optionally filtered by symbol and magic number."""
    if mt5 is None:
        return []

    if symbol:
        orders = mt5.orders_get(symbol=symbol)
    else:
        orders = mt5.orders_get()

    if orders is None:
        return []

    orders_list = list(orders)

    # Filter by magic number if specified
    if magic is not None:
        orders_list = [o for o in orders_list if o.magic == magic]

    return orders_list


def cancel_pending_orders(
    symbol: Optional[str] = None,
    magic: Optional[int] = None,
) -> int:
    """
    Cancel pending orders.

    Args:
        symbol: Cancel only for this symbol. None = all.
        magic: Cancel only orders with this magic number.

    Returns:
        Number of orders cancelled.
    """
    if mt5 is None:
        return 0

    orders = get_pending_orders(symbol=symbol, magic=magic)
    cancelled = 0

    for order in orders:
        request = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": order.ticket,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            cancelled += 1
            log_system(f"Cancelled pending order #{order.ticket} ({order.symbol})")
        else:
            log_system(
                f"Failed to cancel order #{order.ticket}: "
                f"{result.comment if result else 'No result'}",
                level=40,
            )

    return cancelled


# ─── Position Queries ────────────────────────────────────────────────────────

def get_open_positions(
    symbol: Optional[str] = None,
    magic: Optional[int] = None,
) -> list:
    """Get open positions, optionally filtered by symbol and magic."""
    if mt5 is None:
        return []

    if symbol:
        positions = mt5.positions_get(symbol=symbol)
    else:
        positions = mt5.positions_get()

    if positions is None:
        return []

    positions_list = list(positions)

    if magic is not None:
        positions_list = [p for p in positions_list if p.magic == magic]

    return positions_list


# ─── Daily P&L ──────────────────────────────────────────────────────────────

def get_daily_pnl(magic: Optional[int] = None) -> float:
    """
    Calculate today's realized P&L from closed trades.

    Returns:
        Total P&L in account currency.
    """
    if mt5 is None:
        return 0.0

    # Today's start in UTC
    today_start = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    deals = mt5.history_deals_get(today_start, datetime.now(timezone.utc))
    if deals is None:
        return 0.0

    total_pnl = 0.0
    for deal in deals:
        if magic is not None and deal.magic != magic:
            continue
        if deal.entry == 1:  # DEAL_ENTRY_OUT (closing trades)
            total_pnl += deal.profit + deal.commission + deal.swap

    return total_pnl


# ─── Position Modification (Break Even) ─────────────────────────────────────

def modify_position_sl(
    ticket: int,
    new_sl: float,
    symbol: str,
    current_tp: float,
    config: Optional[ExecutionConfig] = None,
) -> OrderResult:
    """
    Modify the Stop Loss of an open position (used for Break Even).

    Uses Exponential Backoff on retryable errors.

    Args:
        ticket: Position ticket to modify.
        new_sl: New Stop Loss price.
        symbol: Symbol name.
        current_tp: Current TP (must be re-sent in modify request).
        config: Execution configuration.

    Returns:
        OrderResult with status.
    """
    if mt5 is None:
        return OrderResult(status=OrderStatus.FAILED, message="MT5 not available")

    if config is None:
        config = ExecutionConfig()

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": symbol,
        "sl": new_sl,
        "tp": current_tp,
        "magic": config.magic_number,
    }

    for attempt in range(config.max_retries):
        result = mt5.order_send(request)

        if result is None:
            log_system(f"SL modify returned None, attempt {attempt + 1}", level=40)
        elif result.retcode == mt5.TRADE_RETCODE_DONE:
            log_system(
                f"Break Even applied: position #{ticket} SL → {new_sl:.5f}"
            )
            return OrderResult(
                status=OrderStatus.SUCCESS,
                ticket=ticket,
                message="SL modified successfully",
                retcode=result.retcode,
            )
        else:
            retcode = result.retcode
            comment = getattr(result, "comment", "")
            log_system(
                f"SL modify failed: retcode={retcode}, {comment}, "
                f"attempt {attempt + 1}/{config.max_retries}",
                level=40,
            )
            if retcode not in RETRYABLE_RETCODES:
                return OrderResult(
                    status=OrderStatus.FAILED,
                    message=f"Non-retryable: {comment}",
                    retcode=retcode,
                )

        if attempt < config.max_retries - 1:
            backoff = 2 ** attempt
            _time.sleep(backoff)

    return OrderResult(
        status=OrderStatus.FAILED,
        message=f"SL modify failed after {config.max_retries} retries",
    )


# ─── Account Info ────────────────────────────────────────────────────────────


@dataclass
class AccountHealth:
    """Snapshot of account health metrics."""
    equity: float = 0.0
    balance: float = 0.0
    margin_level: float = 0.0    # % (e.g. 500.0 = 500%)
    free_margin: float = 0.0
    margin_used: float = 0.0
    profit: float = 0.0          # unrealized P&L


def get_account_info() -> AccountHealth:
    """Get full account health snapshot from MT5."""
    if mt5 is None:
        return AccountHealth()

    info = mt5.account_info()
    if info is None:
        return AccountHealth()

    return AccountHealth(
        equity=info.equity,
        balance=info.balance,
        margin_level=info.margin_level if info.margin_level else 0.0,
        free_margin=info.free_margin if hasattr(info, 'free_margin') else 0.0,
        margin_used=info.margin if hasattr(info, 'margin') else 0.0,
        profit=info.profit if hasattr(info, 'profit') else 0.0,
    )


def get_account_equity() -> float:
    """Get current account equity."""
    if mt5 is None:
        return 0.0

    info = mt5.account_info()
    return info.equity if info else 0.0


def get_account_balance() -> float:
    """Get current account balance."""
    if mt5 is None:
        return 0.0

    info = mt5.account_info()
    return info.balance if info else 0.0


def get_margin_level() -> float:
    """Get current margin level percentage."""
    if mt5 is None:
        return 0.0

    info = mt5.account_info()
    return info.margin_level if (info and info.margin_level) else 0.0


def close_all_positions(magic: Optional[int] = None) -> int:
    """
    Emergency close: close ALL open positions.

    Args:
        magic: Only close positions with this magic number. None = all.

    Returns:
        Number of positions closed.
    """
    if mt5 is None:
        return 0

    positions = mt5.positions_get()
    if positions is None or len(positions) == 0:
        return 0

    closed = 0
    for pos in positions:
        if magic is not None and pos.magic != magic:
            continue

        # Determine close direction
        close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY

        # Get current price
        tick = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            log_system(f"❌ Cannot get tick for {pos.symbol}, skip close", level=40)
            continue

        price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": close_type,
            "position": pos.ticket,
            "price": price,
            "deviation": 30,
            "magic": pos.magic,
            "comment": "EMERGENCY_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            closed += 1
            log_system(
                f"🔴 Emergency closed {pos.symbol} #{pos.ticket} "
                f"vol={pos.volume} pnl={pos.profit:.2f}"
            )
        else:
            retcode = result.retcode if result else "None"
            log_system(
                f"❌ Failed to close {pos.symbol} #{pos.ticket}: {retcode}",
                level=40,
            )

    return closed
