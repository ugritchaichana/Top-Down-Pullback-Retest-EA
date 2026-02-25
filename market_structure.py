"""
Market Structure module — D1 Trend Detection.
Identifies swing points (HH/HL/LH/LL) on the Daily timeframe
to classify the prevailing trend direction.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from config import Direction, MarketStructureConfig


# ─── Data Structures ─────────────────────────────────────────────────────────

class SwingType(Enum):
    HIGH = "SWING_HIGH"
    LOW = "SWING_LOW"


@dataclass
class SwingPoint:
    """A detected swing high or low."""
    type: SwingType
    price: float
    bar_index: int
    time: Optional[object] = None  # datetime from MT5 rates


# ─── Swing Detection ─────────────────────────────────────────────────────────

def detect_swing_points(
    highs: np.ndarray,
    lows: np.ndarray,
    times: Optional[np.ndarray] = None,
    lookback: int = 5,
) -> List[SwingPoint]:
    """
    Detect swing highs and lows using a rolling window approach.

    A swing high at index i exists if highs[i] is the maximum
    of highs[i-lookback : i+lookback+1].
    A swing low at index i exists if lows[i] is the minimum
    of lows[i-lookback : i+lookback+1].

    Args:
        highs: Array of high prices.
        lows: Array of low prices.
        times: Optional array of bar timestamps.
        lookback: Number of bars on each side to confirm a swing.

    Returns:
        List of SwingPoint sorted by bar_index.
    """
    swings: List[SwingPoint] = []
    n = len(highs)

    for i in range(lookback, n - lookback):
        window_high = highs[i - lookback: i + lookback + 1]
        window_low = lows[i - lookback: i + lookback + 1]

        # Swing High: current bar's high is the highest in the window
        if highs[i] == np.max(window_high):
            swings.append(SwingPoint(
                type=SwingType.HIGH,
                price=float(highs[i]),
                bar_index=i,
                time=times[i] if times is not None else None,
            ))

        # Swing Low: current bar's low is the lowest in the window
        if lows[i] == np.min(window_low):
            swings.append(SwingPoint(
                type=SwingType.LOW,
                price=float(lows[i]),
                bar_index=i,
                time=times[i] if times is not None else None,
            ))

    # Sort by bar index (chronological order)
    swings.sort(key=lambda s: s.bar_index)
    return swings


# ─── Trend Classification ────────────────────────────────────────────────────

def classify_trend(
    swing_points: List[SwingPoint],
    min_swings: int = 4,
) -> Direction:
    """
    Classify market trend from swing points.

    UPTREND:   Last 2 swing highs are ascending AND last 2 swing lows are ascending.
    DOWNTREND: Last 2 swing highs are descending AND last 2 swing lows are descending.
    RANGING:   Otherwise.

    Args:
        swing_points: List of detected swing points (chronological).
        min_swings: Minimum total swing points required for classification.

    Returns:
        Direction enum value.
    """
    if len(swing_points) < min_swings:
        return Direction.RANGING

    # Separate highs and lows
    swing_highs = [s for s in swing_points if s.type == SwingType.HIGH]
    swing_lows = [s for s in swing_points if s.type == SwingType.LOW]

    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return Direction.RANGING

    # Take the last 2 of each
    last_highs = swing_highs[-2:]
    last_lows = swing_lows[-2:]

    highs_ascending = last_highs[1].price > last_highs[0].price
    highs_descending = last_highs[1].price < last_highs[0].price
    lows_ascending = last_lows[1].price > last_lows[0].price
    lows_descending = last_lows[1].price < last_lows[0].price

    if highs_ascending and lows_ascending:
        return Direction.UPTREND
    elif highs_descending and lows_descending:
        return Direction.DOWNTREND
    else:
        return Direction.RANGING


# ─── Convenience Wrapper ─────────────────────────────────────────────────────

def analyze_d1_trend(
    rates: np.ndarray,
    config: Optional[MarketStructureConfig] = None,
) -> Tuple[Direction, List[SwingPoint]]:
    """
    Full D1 trend analysis from raw MT5 rates array.

    Args:
        rates: Structured numpy array from mt5.copy_rates_from_pos()
               with fields 'high', 'low', 'time'.
        config: Optional MarketStructureConfig overrides.

    Returns:
        Tuple of (Direction, list of SwingPoint).
    """
    if config is None:
        config = MarketStructureConfig()

    highs = rates["high"] if isinstance(rates, np.ndarray) and rates.dtype.names else np.array([r[3] for r in rates])
    lows = rates["low"] if isinstance(rates, np.ndarray) and rates.dtype.names else np.array([r[4] for r in rates])
    times = rates["time"] if isinstance(rates, np.ndarray) and rates.dtype.names else np.array([r[0] for r in rates])

    swings = detect_swing_points(
        highs=highs,
        lows=lows,
        times=times,
        lookback=config.swing_lookback,
    )

    direction = classify_trend(swings, min_swings=config.min_swings_for_trend)
    return direction, swings
