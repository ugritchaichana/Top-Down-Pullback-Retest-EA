"""
Signal Generator module — H1 Reversal Patterns & Fibonacci Calculation.
Detects Pin Bar, Engulfing, and Break of Structure on H1,
then computes Fibonacci retracement levels for entry.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from config import Direction, FibonacciConfig, SignalConfig
from market_structure import SwingPoint, SwingType, detect_swing_points


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class FibLevels:
    """Fibonacci retracement levels calculated wick-to-wick."""
    swing_low: float
    swing_high: float
    direction: Direction  # direction of the impulse move
    level_0: float        # 0.0% (swing start)
    level_236: float      # 23.6%
    level_382: float      # 38.2%
    level_500: float      # 50.0%
    level_618: float      # 61.8%
    level_786: float      # 78.6%
    level_100: float      # 100.0% (swing end)

    def get_entry_price(self) -> float:
        """Midpoint of the 50.0% – 61.8% discount zone."""
        return (self.level_500 + self.level_618) / 2.0

    def get_entry_zone(self) -> Tuple[float, float]:
        """Return (upper, lower) bounds of the entry zone."""
        prices = [self.level_500, self.level_618]
        return (max(prices), min(prices))


@dataclass
class ReversalSignal:
    """A detected reversal pattern on H1."""
    pattern: str           # "PIN_BAR", "ENGULFING", "BOS"
    direction: Direction   # expected reversal direction
    bar_index: int
    strength: float = 1.0  # signal quality 0-1


# ─── Fibonacci Calculation ───────────────────────────────────────────────────

def calculate_fibonacci(
    swing_low: float,
    swing_high: float,
    direction: Direction,
) -> FibLevels:
    """
    Calculate Fibonacci retracement levels from wick-to-wick.

    For UPTREND (bullish impulse → retracement down):
        Levels are measured from swing_high back toward swing_low.
        0% = swing_high, 100% = swing_low.
        50% = swing_high - 0.5 * range

    For DOWNTREND (bearish impulse → retracement up):
        Levels are measured from swing_low back toward swing_high.
        0% = swing_low, 100% = swing_high.
        50% = swing_low + 0.5 * range

    Args:
        swing_low: Absolute low price (wick).
        swing_high: Absolute high price (wick).
        direction: The trend direction (determines retracement direction).

    Returns:
        FibLevels dataclass.

    Raises:
        ValueError: If swing_low >= swing_high.
    """
    if swing_low >= swing_high:
        raise ValueError(
            f"swing_low ({swing_low}) must be less than swing_high ({swing_high})"
        )

    price_range = swing_high - swing_low

    if direction == Direction.UPTREND:
        # Bullish impulse up → retracement pulls BACK DOWN
        # 0% = top (swing_high), 100% = bottom (swing_low)
        return FibLevels(
            swing_low=swing_low,
            swing_high=swing_high,
            direction=direction,
            level_0=swing_high,
            level_236=swing_high - 0.236 * price_range,
            level_382=swing_high - 0.382 * price_range,
            level_500=swing_high - 0.500 * price_range,
            level_618=swing_high - 0.618 * price_range,
            level_786=swing_high - 0.786 * price_range,
            level_100=swing_low,
        )
    else:
        # Bearish impulse down → retracement pulls BACK UP
        # 0% = bottom (swing_low), 100% = top (swing_high)
        return FibLevels(
            swing_low=swing_low,
            swing_high=swing_high,
            direction=direction,
            level_0=swing_low,
            level_236=swing_low + 0.236 * price_range,
            level_382=swing_low + 0.382 * price_range,
            level_500=swing_low + 0.500 * price_range,
            level_618=swing_low + 0.618 * price_range,
            level_786=swing_low + 0.786 * price_range,
            level_100=swing_high,
        )


# ─── Reversal Pattern Detection ─────────────────────────────────────────────

def detect_pin_bar(
    open_price: float,
    high: float,
    low: float,
    close: float,
    trend: Direction,
    wick_ratio: float = 2.0,
) -> bool:
    """
    Detect a Pin Bar (rejection candle).

    Bullish Pin Bar (in UPTREND at support):
      - Long lower wick (≥ wick_ratio × body)
      - Body in upper third of candle range

    Bearish Pin Bar (in DOWNTREND at resistance):
      - Long upper wick (≥ wick_ratio × body)
      - Body in lower third of candle range
    """
    body = abs(close - open_price)
    candle_range = high - low

    if candle_range == 0 or body == 0:
        return False

    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low

    if trend == Direction.UPTREND:
        # Bullish pin bar: long lower wick
        if lower_wick >= wick_ratio * body:
            body_top = max(open_price, close)
            # Body should be in upper third
            if body_top >= low + candle_range * (2 / 3):
                return True
    elif trend == Direction.DOWNTREND:
        # Bearish pin bar: long upper wick
        if upper_wick >= wick_ratio * body:
            body_bottom = min(open_price, close)
            # Body should be in lower third
            if body_bottom <= low + candle_range * (1 / 3):
                return True

    return False


def detect_engulfing(
    prev_open: float,
    prev_close: float,
    curr_open: float,
    curr_close: float,
    trend: Direction,
) -> bool:
    """
    Detect a Bullish or Bearish Engulfing pattern.

    Bullish Engulfing (at support in UPTREND):
      - Previous candle is bearish (close < open)
      - Current candle is bullish (close > open)
      - Current body fully engulfs previous body

    Bearish Engulfing (at resistance in DOWNTREND):
      - Previous candle is bullish (close > open)
      - Current candle is bearish (close < open)
      - Current body fully engulfs previous body
    """
    prev_body_high = max(prev_open, prev_close)
    prev_body_low = min(prev_open, prev_close)
    curr_body_high = max(curr_open, curr_close)
    curr_body_low = min(curr_open, curr_close)

    if trend == Direction.UPTREND:
        # Bullish engulfing
        prev_bearish = prev_close < prev_open
        curr_bullish = curr_close > curr_open
        engulfs = curr_body_high > prev_body_high and curr_body_low < prev_body_low
        return prev_bearish and curr_bullish and engulfs

    elif trend == Direction.DOWNTREND:
        # Bearish engulfing
        prev_bullish = prev_close > prev_open
        curr_bearish = curr_close < curr_open
        engulfs = curr_body_high > prev_body_high and curr_body_low < prev_body_low
        return prev_bullish and curr_bearish and engulfs

    return False


def detect_bos(
    highs: np.ndarray,
    lows: np.ndarray,
    trend: Direction,
    lookback: int = 10,
) -> bool:
    """
    Detect Break of Structure (BOS) — minor structure break
    indicating reversal momentum.

    In UPTREND (looking for bullish BOS at support):
      - Price breaks above the most recent swing high in the last N bars.

    In DOWNTREND (looking for bearish BOS at resistance):
      - Price breaks below the most recent swing low in the last N bars.

    Args:
        highs: Array of recent H1 high prices.
        lows: Array of recent H1 low prices.
        trend: Expected reversal direction.
        lookback: Number of bars to analyze.

    Returns:
        True if BOS detected.
    """
    if len(highs) < lookback:
        return False

    recent_highs = highs[-lookback:]
    recent_lows = lows[-lookback:]

    if trend == Direction.UPTREND:
        # Looking for bullish break: current high breaks above recent swing high
        swing_high_idx = np.argmax(recent_highs[:-1])  # exclude last bar
        swing_high = recent_highs[swing_high_idx]
        current_high = recent_highs[-1]
        return bool(current_high > swing_high)

    elif trend == Direction.DOWNTREND:
        # Looking for bearish break: current low breaks below recent swing low
        swing_low_idx = np.argmin(recent_lows[:-1])  # exclude last bar
        swing_low = recent_lows[swing_low_idx]
        current_low = recent_lows[-1]
        return bool(current_low < swing_low)

    return False


# ─── Combined Signal Detection ──────────────────────────────────────────────

def detect_reversal_signals(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend: Direction,
    config: Optional[SignalConfig] = None,
) -> List[ReversalSignal]:
    """
    Scan recent H1 candles for any reversal pattern.

    Checks (in order of preference):
    1. Engulfing pattern (last 2 candles)
    2. Pin Bar (last candle)
    3. Break of Structure (last N candles)

    Returns all detected signals, strongest first.
    """
    if config is None:
        config = SignalConfig()

    signals: List[ReversalSignal] = []

    if len(opens) < 2:
        return signals

    last_idx = len(opens) - 1

    # 1. Engulfing (highest conviction)
    if detect_engulfing(
        prev_open=opens[-2],
        prev_close=closes[-2],
        curr_open=opens[-1],
        curr_close=closes[-1],
        trend=trend,
    ):
        signals.append(ReversalSignal(
            pattern="ENGULFING",
            direction=trend,
            bar_index=last_idx,
            strength=0.9,
        ))

    # 2. Pin Bar
    if detect_pin_bar(
        open_price=opens[-1],
        high=highs[-1],
        low=lows[-1],
        close=closes[-1],
        trend=trend,
        wick_ratio=config.pin_bar_wick_ratio,
    ):
        signals.append(ReversalSignal(
            pattern="PIN_BAR",
            direction=trend,
            bar_index=last_idx,
            strength=0.8,
        ))

    # 3. Break of Structure
    if detect_bos(
        highs=highs,
        lows=lows,
        trend=trend,
        lookback=config.bos_lookback,
    ):
        signals.append(ReversalSignal(
            pattern="BOS",
            direction=trend,
            bar_index=last_idx,
            strength=0.7,
        ))

    # Sort by strength descending
    signals.sort(key=lambda s: s.strength, reverse=True)
    return signals


# ─── Swing Extraction for Fibonacci ─────────────────────────────────────────

def extract_fib_swings(
    highs: np.ndarray,
    lows: np.ndarray,
    trend: Direction,
    lookback: int = 30,
) -> Optional[Tuple[float, float]]:
    """
    Extract the absolute swing low and swing high of the reversal leg
    for Fibonacci calculation (wick-to-wick).

    For UPTREND (at support zone):
      swing_low  = absolute min of lows in recent bars
      swing_high = absolute max of highs from swing_low onward

    For DOWNTREND (at resistance zone):
      swing_high = absolute max of highs in recent bars
      swing_low  = absolute min of lows from swing_high onward

    Returns:
        (swing_low, swing_high) or None if insufficient data.
    """
    if len(highs) < 5:
        return None

    recent_highs = highs[-lookback:]
    recent_lows = lows[-lookback:]

    if trend == Direction.UPTREND:
        swing_low = float(np.min(recent_lows))
        low_idx = int(np.argmin(recent_lows))
        # Swing high is the highest point after the low
        if low_idx < len(recent_highs) - 1:
            swing_high = float(np.max(recent_highs[low_idx:]))
        else:
            swing_high = float(np.max(recent_highs))
    else:
        swing_high = float(np.max(recent_highs))
        high_idx = int(np.argmax(recent_highs))
        # Swing low is the lowest point after the high
        if high_idx < len(recent_lows) - 1:
            swing_low = float(np.min(recent_lows[high_idx:]))
        else:
            swing_low = float(np.min(recent_lows))

    if swing_low >= swing_high:
        return None

    return (swing_low, swing_high)
