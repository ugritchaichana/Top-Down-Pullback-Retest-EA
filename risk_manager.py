"""
Risk Manager module — Position Sizing, SL/TP Calculation & Safety Filters.
Enforces strict risk limits: dynamic lot sizing, RR validation,
spread checks, daily loss limits, and trading hours filter.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

from config import Direction, RiskConfig, RiskMode, TimeFilterConfig


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class SymbolInfo:
    """Essential symbol properties for calculations."""
    name: str
    point: float           # e.g. 0.00001 for 5-digit broker
    digits: int            # e.g. 5
    trade_tick_value: float # value of 1 tick (1 point) per 1 lot
    trade_tick_size: float  # size of 1 tick in price terms
    volume_min: float      # minimum lot size
    volume_max: float      # maximum lot size
    volume_step: float     # lot step increment


@dataclass
class OrderParams:
    """Calculated order parameters ready for execution."""
    entry_price: float
    sl_price: float
    tp_price: float
    lot_size: float
    sl_pips: float
    tp_pips: float
    rr_ratio: float


# ─── Lot Size Calculation ────────────────────────────────────────────────────

def calculate_lot_size(
    equity: float,
    sl_pips: float,
    symbol_info: SymbolInfo,
    config: Optional[RiskConfig] = None,
) -> float:
    """
    Calculate position size based on risk parameters.

    Supports two modes:
    - PERCENTAGE: risk_percent% of equity
    - FIXED_DOLLAR: fixed USD amount

    Formula: lot = risk_amount / (sl_pips × pip_value_per_lot)

    Args:
        equity: Current account equity.
        sl_pips: Stop loss distance in pips.
        symbol_info: Symbol properties for value calculation.
        config: Risk configuration.

    Returns:
        Calculated lot size, clamped to symbol limits and rounded to step.

    Raises:
        ValueError: If sl_pips is zero or negative.
    """
    if config is None:
        config = RiskConfig()

    if sl_pips <= 0:
        raise ValueError(f"Stop loss pips must be positive, got {sl_pips}")

    # Determine risk amount in account currency
    if config.mode == RiskMode.PERCENTAGE:
        risk_amount = equity * (config.risk_percent / 100.0)
    else:
        risk_amount = config.fixed_risk_usd

    # Pip value calculation
    # pip = 10 points for 5-digit broker, 1 point for 4-digit
    pip_in_points = 10.0 if symbol_info.digits == 5 or symbol_info.digits == 3 else 1.0
    pip_value_per_lot = symbol_info.trade_tick_value * (pip_in_points / (symbol_info.trade_tick_size / symbol_info.point))

    if pip_value_per_lot <= 0:
        raise ValueError(f"Invalid pip value per lot: {pip_value_per_lot}")

    # Raw lot calculation
    raw_lot = risk_amount / (sl_pips * pip_value_per_lot)

    # Clamp to symbol limits
    lot = max(symbol_info.volume_min, min(raw_lot, symbol_info.volume_max))

    # Round to volume step
    if symbol_info.volume_step > 0:
        lot = round(lot / symbol_info.volume_step) * symbol_info.volume_step
        lot = round(lot, 2)  # clean floating point artifacts

    return lot


# ─── Stop Loss Calculation ───────────────────────────────────────────────────

def calculate_sl(
    swing_price: float,
    direction: Direction,
    buffer_pips: float = 5.0,
    point_value: float = 0.0001,
) -> float:
    """
    Calculate SL price with buffer beyond swing point.

    For BUY:  SL = swing_low - buffer (below the low)
    For SELL: SL = swing_high + buffer (above the high)

    Args:
        swing_price: The swing low (for buy) or swing high (for sell).
        direction: UPTREND = buy → SL below; DOWNTREND = sell → SL above.
        buffer_pips: Extra pips beyond swing for stop-hunt protection.
        point_value: Point value (0.0001 for EUR pairs).

    Returns:
        SL price.
    """
    buffer = buffer_pips * point_value * 10  # pips to price

    if direction == Direction.UPTREND:
        return swing_price - buffer  # below swing low
    else:
        return swing_price + buffer  # above swing high


# ─── Take Profit Calculation ─────────────────────────────────────────────────

def calculate_tp(
    entry_price: float,
    sl_price: float,
    direction: Direction,
    min_rr: float = 3.0,
) -> float:
    """
    Calculate TP price for minimum Risk:Reward ratio.

    TP distance = SL distance × min_rr

    Args:
        entry_price: Entry price.
        sl_price: Stop loss price.
        direction: Trade direction.
        min_rr: Minimum Risk:Reward ratio (e.g., 3.0 for 1:3).

    Returns:
        TP price.
    """
    sl_distance = abs(entry_price - sl_price)
    tp_distance = sl_distance * min_rr

    if direction == Direction.UPTREND:
        return entry_price + tp_distance
    else:
        return entry_price - tp_distance


# ─── RR Validation ───────────────────────────────────────────────────────────

def validate_rr(
    entry_price: float,
    sl_price: float,
    tp_price: float,
    next_zone_price: Optional[float],
    direction: Direction,
    min_rr: float = 3.0,
) -> Tuple[bool, float, str]:
    """
    Validate that Risk:Reward ratio meets minimum and TP doesn't hit
    an opposing zone before reaching target.

    Args:
        entry_price: Entry price.
        sl_price: Stop loss price.
        tp_price: Take profit price.
        next_zone_price: Price of the next opposing zone (if any).
        direction: Trade direction.
        min_rr: Minimum required RR ratio.

    Returns:
        Tuple of (is_valid, actual_rr, rejection_reason).
    """
    sl_distance = abs(entry_price - sl_price)
    if sl_distance == 0:
        return False, 0.0, "SL distance is zero"

    tp_distance = abs(tp_price - entry_price)
    actual_rr = tp_distance / sl_distance

    if actual_rr < min_rr:
        return False, actual_rr, f"RR {actual_rr:.2f} below minimum {min_rr}"

    # Check if opposing zone blocks TP
    if next_zone_price is not None:
        if direction == Direction.UPTREND:
            # Buy trade: check if resistance zone is between entry and TP
            if entry_price < next_zone_price < tp_price:
                # Can we still get min_rr before hitting the zone?
                available_distance = next_zone_price - entry_price
                achievable_rr = available_distance / sl_distance
                if achievable_rr < min_rr:
                    return (
                        False,
                        achievable_rr,
                        f"Opposing zone at {next_zone_price} blocks TP, "
                        f"achievable RR={achievable_rr:.2f} < {min_rr}",
                    )
        else:
            # Sell trade: check if support zone is between entry and TP
            if tp_price < next_zone_price < entry_price:
                available_distance = entry_price - next_zone_price
                achievable_rr = available_distance / sl_distance
                if achievable_rr < min_rr:
                    return (
                        False,
                        achievable_rr,
                        f"Opposing zone at {next_zone_price} blocks TP, "
                        f"achievable RR={achievable_rr:.2f} < {min_rr}",
                    )

    return True, actual_rr, "OK"


# ─── Spread Check ────────────────────────────────────────────────────────────

def check_spread(
    current_spread_points: int,
    symbol_name: str,
    point_value: float = 0.00001,
    max_spread_pips: Optional[Dict[str, float]] = None,
) -> Tuple[bool, float]:
    """
    Check if current spread is acceptable.

    Args:
        current_spread_points: Current spread in points from MT5.
        symbol_name: Symbol name (e.g. "EURUSD").
        point_value: Point value.
        max_spread_pips: Dict of symbol → max allowed spread in pips.

    Returns:
        Tuple of (is_acceptable, spread_in_pips).
    """
    if max_spread_pips is None:
        max_spread_pips = {"EURUSD": 2.0, "EURGBP": 3.0}

    spread_pips = current_spread_points * point_value / 0.0001  # points to pips

    max_allowed = max_spread_pips.get(symbol_name, 3.0)
    return spread_pips <= max_allowed, spread_pips


# ─── Daily Loss Check ────────────────────────────────────────────────────────

def check_daily_loss(
    current_equity: float,
    starting_equity: float,
    max_loss_percent: float = 3.0,
) -> Tuple[bool, float]:
    """
    Check if daily loss limit has been breached.

    Args:
        current_equity: Current account equity.
        starting_equity: Equity at start of day.
        max_loss_percent: Maximum allowed daily loss as %.

    Returns:
        Tuple of (can_trade, current_loss_percent).
        can_trade is False if loss >= max_loss_percent.
    """
    if starting_equity <= 0:
        return False, 0.0

    loss = starting_equity - current_equity
    loss_percent = (loss / starting_equity) * 100.0

    return loss_percent < max_loss_percent, loss_percent


# ─── Daily Profit Target ─────────────────────────────────────────────────────

def is_daily_target_reached(
    realized_pnl: float,
    starting_equity: float,
    target_pct: float = 2.0,
) -> Tuple[bool, float]:
    """
    Check if daily profit target has been reached.

    Args:
        realized_pnl: Today's realized P&L (closed trades).
        starting_equity: Equity at start of day.
        target_pct: Target profit as % of starting equity.

    Returns:
        Tuple of (target_reached, current_profit_pct).
    """
    if starting_equity <= 0:
        return False, 0.0

    profit_pct = (realized_pnl / starting_equity) * 100.0
    return profit_pct >= target_pct, profit_pct


# ─── Margin Level Check ──────────────────────────────────────────────────────

def check_margin_level(
    current_margin_level: float,
    min_margin_level: float = 500.0,
) -> Tuple[bool, float]:
    """
    Check if margin level is above the minimum threshold.

    Args:
        current_margin_level: Current margin level % from broker.
        min_margin_level: Minimum allowed margin level %.

    Returns:
        Tuple of (can_open_new_trade, current_margin_level).
        can_open_new_trade is False if margin is below threshold.
    """
    # margin_level == 0 means no open positions (infinite margin)
    if current_margin_level == 0.0:
        return True, 0.0

    return current_margin_level >= min_margin_level, current_margin_level


# ─── Max Open Trades Check ───────────────────────────────────────────────────

def check_max_open_trades(
    current_open_count: int,
    max_total: int = 3,
) -> bool:
    """
    Check if we can open more trades.

    Args:
        current_open_count: Number of currently open positions.
        max_total: Maximum allowed open positions across all symbols.

    Returns:
        True if we can open more trades.
    """
    return current_open_count < max_total



def is_trading_hours(
    current_utc: datetime,
    config: Optional[TimeFilterConfig] = None,
) -> bool:
    """
    Check if current time is within allowed trading hours.

    Trading window: 20:00 - 00:00 GMT+7 (13:00 - 17:00 UTC).

    Args:
        current_utc: Current UTC datetime.
        config: Time filter configuration.

    Returns:
        True if within trading hours.
    """
    if config is None:
        config = TimeFilterConfig()

    # Convert UTC to GMT+7
    gmt7 = timezone(timedelta(hours=config.gmt_offset))
    current_local = current_utc.astimezone(gmt7)

    current_minutes = current_local.hour * 60 + current_local.minute
    start_minutes = config.start_hour * 60 + config.start_minute
    end_minutes = config.end_hour * 60 + config.end_minute

    # Handle overnight window (20:00 → 00:00)
    if end_minutes <= start_minutes:
        # Overnight: valid if after start OR before end
        return current_minutes >= start_minutes or current_minutes < end_minutes
    else:
        return start_minutes <= current_minutes < end_minutes


# ─── Break Even (Risk-Free Trade) ────────────────────────────────────────────

@dataclass
class BreakEvenConfig:
    """Configuration for Break Even management."""
    enabled: bool = True
    trigger_rr: float = 1.0          # trigger at RR 1:1
    trigger_tp_percent: float = 50.0  # or when 50% of TP distance is reached
    spread_buffer_pips: float = 1.0   # add small buffer above entry for spread/commission


def should_apply_break_even(
    entry_price: float,
    current_price: float,
    sl_price: float,
    tp_price: float,
    direction: Direction,
    be_config: Optional[BreakEvenConfig] = None,
) -> bool:
    """
    Check if Break Even should be applied.

    Triggers when unrealized profit reaches RR 1:1 (or 50% of TP distance).
    Only applies if SL has NOT already been moved to break even.

    Args:
        entry_price: Original entry price.
        current_price: Current market price (bid for buy, ask for sell).
        sl_price: Current SL price.
        tp_price: Take profit price.
        direction: Trade direction.
        be_config: Break even configuration.

    Returns:
        True if break even should be applied now.
    """
    if be_config is None:
        be_config = BreakEvenConfig()

    if not be_config.enabled:
        return False

    sl_distance = abs(entry_price - sl_price)
    tp_distance = abs(tp_price - entry_price)

    if direction == Direction.UPTREND:
        # Buy trade: price must be above entry
        current_profit_distance = current_price - entry_price
        # Check if SL is already at or above entry (already break-even)
        if sl_price >= entry_price:
            return False
    else:
        # Sell trade: price must be below entry
        current_profit_distance = entry_price - current_price
        # Check if SL is already at or below entry (already break-even)
        if sl_price <= entry_price:
            return False

    if current_profit_distance <= 0:
        return False

    # Check trigger conditions (whichever is met first)
    # Condition 1: RR trigger (profit >= sl_distance × trigger_rr)
    rr_threshold = sl_distance * be_config.trigger_rr
    # Condition 2: TP% trigger (profit >= tp_distance × trigger_tp_percent/100)
    tp_threshold = tp_distance * (be_config.trigger_tp_percent / 100.0)

    trigger_distance = min(rr_threshold, tp_threshold)

    return current_profit_distance >= trigger_distance


def get_break_even_sl(
    entry_price: float,
    direction: Direction,
    spread_buffer_pips: float = 1.0,
    point_value: float = 0.0001,
) -> float:
    """
    Calculate the new SL price for Break Even.

    Moves SL to entry price + small buffer to cover spread/commission,
    ensuring 100% capital protection.

    Args:
        entry_price: Original entry price.
        direction: Trade direction.
        spread_buffer_pips: Extra pips above entry to cover spread/commission.
        point_value: Point value for the symbol.

    Returns:
        New SL price at break-even level.
    """
    buffer = spread_buffer_pips * point_value * 10  # pips to price

    if direction == Direction.UPTREND:
        # Buy: move SL just above entry
        return entry_price + buffer
    else:
        # Sell: move SL just below entry
        return entry_price - buffer


# ─── Pips Calculation Helper ─────────────────────────────────────────────────

def price_to_pips(
    price_distance: float,
    point_value: float = 0.0001,
) -> float:
    """Convert a price distance to pips (1 pip = 10 points for 5-digit)."""
    return abs(price_distance) / point_value
