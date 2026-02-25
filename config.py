"""
Configuration module for Top-Down Pullback & Retest EA.
All tunable parameters are centralized here as dataclasses.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


# ─── Enums ───────────────────────────────────────────────────────────────────

class Direction(Enum):
    """Market direction from D1 trend analysis."""
    UPTREND = "UPTREND"
    DOWNTREND = "DOWNTREND"
    RANGING = "RANGING"


class EAState(Enum):
    """State machine states for each symbol."""
    STANDBY = "STANDBY"
    ZONE_ALERT = "ZONE_ALERT"
    CONFIRMATION = "CONFIRMATION"
    PENDING_ORDER = "PENDING_ORDER"
    IN_TRADE = "IN_TRADE"


class RiskMode(Enum):
    """How to calculate position risk."""
    PERCENTAGE = "PERCENTAGE"       # % of account equity
    FIXED_DOLLAR = "FIXED_DOLLAR"   # fixed USD amount


# ─── Configuration Dataclasses ───────────────────────────────────────────────

@dataclass
class TimeFilterConfig:
    """Trading hours filter (GMT+7 / Indochina Time)."""
    start_hour: int = 14   # 14:00 GMT+7 (London open)
    start_minute: int = 0
    end_hour: int = 4      # 04:00 GMT+7 (NY close, next day)
    end_minute: int = 0
    gmt_offset: int = 7    # GMT+7


@dataclass
class FibonacciConfig:
    """Fibonacci retracement parameters."""
    entry_zone_start: float = 0.500   # 50.0%
    entry_zone_end: float = 0.618     # 61.8%
    levels: List[float] = field(default_factory=lambda: [
        0.0, 0.236, 0.382, 0.500, 0.618, 0.786, 1.0
    ])


@dataclass
class ZoneConfig:
    """H4 supply/demand zone parameters."""
    proximity_pips: float = 20.0          # distance to trigger zone alert
    min_touches: int = 2                  # minimum touches for valid zone
    lookback_bars: int = 100              # how many H4 bars to scan
    merge_tolerance_atr_mult: float = 0.5 # merge swing points within this × ATR


@dataclass
class RiskConfig:
    """Risk management parameters."""
    mode: RiskMode = RiskMode.PERCENTAGE
    risk_percent: float = 1.0             # 1% of equity per trade
    fixed_risk_usd: float = 16.67         # fixed dollar risk when in FIXED_DOLLAR mode
    min_rr_ratio: float = 3.0             # minimum Risk:Reward = 1:3
    max_daily_loss_percent: float = 3.0   # halt trading after 3% daily loss
    daily_profit_target_pct: float = 2.0  # stop trading after +2% daily profit
    max_equity_drawdown_pct: float = 5.0  # emergency close ALL at -5% intraday
    sl_buffer_pips: float = 5.0           # buffer beyond swing for SL
    max_spread_pips: Dict[str, float] = field(default_factory=lambda: {
        "EURUSD": 2.0,
        "EURGBP": 3.0,
        "GBPUSD": 2.5,
        "AUDUSD": 2.0,
        "USDCHF": 2.5,
        "USDJPY": 2.0,
    })


@dataclass
class NewsConfig:
    """Forex Factory news filter parameters."""
    enabled: bool = True
    api_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    blackout_minutes: int = 60            # block trading ±60 min around event
    impact_levels: List[str] = field(default_factory=lambda: ["High"])
    currencies: List[str] = field(default_factory=lambda: ["USD", "EUR", "GBP"])
    cache_refresh_hours: int = 6


@dataclass
class MarketStructureConfig:
    """D1 trend detection parameters."""
    swing_lookback: int = 5        # bars left/right for swing detection
    d1_bars_to_fetch: int = 120    # ~6 months of D1 data
    min_swings_for_trend: int = 4  # need at least 4 swing points


@dataclass
class SignalConfig:
    """H1 reversal pattern detection parameters."""
    pin_bar_wick_ratio: float = 2.0     # wick must be ≥ 2× body
    engulfing_body_ratio: float = 1.0   # engulfing body must fully cover prior
    bos_lookback: int = 10              # bars to check for Break of Structure
    h1_bars_to_fetch: int = 100


@dataclass
class AccountSafetyConfig:
    """Portfolio-level safety limits."""
    min_margin_level_pct: float = 500.0    # block new orders below this margin level
    max_open_trades_total: int = 3         # max simultaneous positions across all symbols


@dataclass
class ExecutionConfig:
    """Order execution parameters."""
    pending_order_expiry_hours: int = 24
    magic_number: int = 20250225    # unique EA identifier
    slippage_points: int = 30
    max_retries: int = 3


@dataclass
class BreakEvenConfig:
    """Break Even (Risk-Free Trade) parameters."""
    enabled: bool = True
    trigger_rr: float = 1.0          # trigger at RR 1:1
    trigger_tp_percent: float = 50.0  # or when 50% of TP distance reached
    spread_buffer_pips: float = 1.0   # buffer above entry for spread/commission


@dataclass
class TradingConfig:
    """Master configuration aggregating all sub-configs."""
    symbols: List[str] = field(default_factory=lambda: [
        "EURUSD", "EURGBP", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY",
    ])
    loop_interval_seconds: int = 60     # main loop tick interval

    time_filter: TimeFilterConfig = field(default_factory=TimeFilterConfig)
    fibonacci: FibonacciConfig = field(default_factory=FibonacciConfig)
    zones: ZoneConfig = field(default_factory=ZoneConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    news: NewsConfig = field(default_factory=NewsConfig)
    market_structure: MarketStructureConfig = field(default_factory=MarketStructureConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    break_even: BreakEvenConfig = field(default_factory=BreakEvenConfig)
    account_safety: AccountSafetyConfig = field(default_factory=AccountSafetyConfig)


# ─── Singleton Default Config ───────────────────────────────────────────────

DEFAULT_CONFIG = TradingConfig()
