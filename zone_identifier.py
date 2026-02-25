"""
Zone Identifier module — H4 Supply/Demand Zone Detection.
Identifies significant support/resistance zones on the H4 timeframe
by clustering swing points and checking price proximity.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from config import Direction, ZoneConfig
from market_structure import SwingPoint, SwingType, detect_swing_points


# ─── Data Structures ─────────────────────────────────────────────────────────

class ZoneType(Enum):
    SUPPORT = "SUPPORT"       # demand zone — buy zone
    RESISTANCE = "RESISTANCE" # supply zone — sell zone


@dataclass
class Zone:
    """A support/resistance zone with boundaries and metadata."""
    type: ZoneType
    upper: float          # upper boundary price
    lower: float          # lower boundary price
    strength: int         # number of swing touches
    midpoint: float = 0.0
    last_touch_index: int = 0

    def __post_init__(self):
        self.midpoint = (self.upper + self.lower) / 2.0


# ─── ATR Calculation ─────────────────────────────────────────────────────────

def calculate_atr(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> float:
    """Calculate Average True Range for zone merge tolerance."""
    if len(highs) < period + 1:
        # Fallback: simple range average
        return float(np.mean(highs - lows))

    tr_values = []
    for i in range(1, len(highs)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        tr_values.append(tr)

    return float(np.mean(tr_values[-period:]))


# ─── Zone Identification ─────────────────────────────────────────────────────

def _cluster_swing_points(
    points: List[SwingPoint],
    tolerance: float,
) -> List[Tuple[float, float, int, int]]:
    """
    Cluster nearby swing points into zones.

    Returns list of (upper, lower, touch_count, last_index).
    """
    if not points:
        return []

    # Sort by price
    sorted_points = sorted(points, key=lambda p: p.price)
    clusters: List[List[SwingPoint]] = []
    current_cluster: List[SwingPoint] = [sorted_points[0]]

    for point in sorted_points[1:]:
        if point.price - current_cluster[-1].price <= tolerance:
            current_cluster.append(point)
        else:
            clusters.append(current_cluster)
            current_cluster = [point]
    clusters.append(current_cluster)

    results = []
    for cluster in clusters:
        prices = [p.price for p in cluster]
        upper = max(prices) + tolerance * 0.25  # small buffer
        lower = min(prices) - tolerance * 0.25
        touch_count = len(cluster)
        last_index = max(p.bar_index for p in cluster)
        results.append((upper, lower, touch_count, last_index))

    return results


def identify_zones(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    times: Optional[np.ndarray] = None,
    config: Optional[ZoneConfig] = None,
) -> List[Zone]:
    """
    Identify supply/demand zones from H4 price data.

    Process:
    1. Detect swing highs and lows
    2. Calculate ATR-based merge tolerance
    3. Cluster nearby swing highs → resistance zones
    4. Cluster nearby swing lows → support zones
    5. Filter by minimum touches

    Args:
        highs: Array of H4 high prices.
        lows: Array of H4 low prices.
        closes: Array of H4 close prices.
        times: Optional array of bar timestamps.
        config: Zone configuration parameters.

    Returns:
        List of Zone objects, sorted by price (descending).
    """
    if config is None:
        config = ZoneConfig()

    # Detect swing points
    swings = detect_swing_points(
        highs=highs,
        lows=lows,
        times=times,
        lookback=3,  # tighter lookback for H4
    )

    if not swings:
        return []

    # Calculate merge tolerance from ATR
    atr = calculate_atr(highs, lows, closes)
    tolerance = atr * config.merge_tolerance_atr_mult

    # Separate and cluster
    swing_highs = [s for s in swings if s.type == SwingType.HIGH]
    swing_lows = [s for s in swings if s.type == SwingType.LOW]

    zones: List[Zone] = []

    # Resistance zones from swing highs
    for upper, lower, touches, last_idx in _cluster_swing_points(swing_highs, tolerance):
        if touches >= config.min_touches:
            zones.append(Zone(
                type=ZoneType.RESISTANCE,
                upper=upper,
                lower=lower,
                strength=touches,
                last_touch_index=last_idx,
            ))

    # Support zones from swing lows
    for upper, lower, touches, last_idx in _cluster_swing_points(swing_lows, tolerance):
        if touches >= config.min_touches:
            zones.append(Zone(
                type=ZoneType.SUPPORT,
                upper=upper,
                lower=lower,
                strength=touches,
                last_touch_index=last_idx,
            ))

    # Sort by price descending (highest zones first)
    zones.sort(key=lambda z: z.midpoint, reverse=True)
    return zones


# ─── Price Proximity Check ───────────────────────────────────────────────────

def is_price_in_zone(
    price: float,
    zones: List[Zone],
    proximity_pips: float,
    point_value: float = 0.0001,  # for EUR pairs
) -> Optional[Zone]:
    """
    Check if current price is within proximity of any zone.

    Args:
        price: Current market price.
        zones: List of identified zones.
        proximity_pips: How close price must be (in pips).
        point_value: Point value for the symbol (0.0001 for most EUR pairs).

    Returns:
        The nearest qualifying Zone, or None.
    """
    proximity = proximity_pips * point_value * 10  # pips to price distance

    nearest_zone: Optional[Zone] = None
    nearest_distance = float("inf")

    for zone in zones:
        # Distance from price to zone boundary
        if price > zone.upper:
            distance = price - zone.upper
        elif price < zone.lower:
            distance = zone.lower - price
        else:
            # Price is inside the zone
            distance = 0.0

        if distance <= proximity and distance < nearest_distance:
            nearest_distance = distance
            nearest_zone = zone

    return nearest_zone


# ─── Trend-Aligned Zone Filter ───────────────────────────────────────────────

def filter_zones_by_trend(
    zones: List[Zone],
    trend: Direction,
) -> List[Zone]:
    """
    Filter zones to only those aligned with D1 trend.

    - UPTREND:   only SUPPORT zones (buy the dip)
    - DOWNTREND: only RESISTANCE zones (sell the rally)
    - RANGING:   no zones (don't trade)

    Args:
        zones: All identified H4 zones.
        trend: D1 trend direction.

    Returns:
        Filtered list of trend-aligned zones.
    """
    if trend == Direction.UPTREND:
        return [z for z in zones if z.type == ZoneType.SUPPORT]
    elif trend == Direction.DOWNTREND:
        return [z for z in zones if z.type == ZoneType.RESISTANCE]
    else:
        return []  # RANGING — no trading
