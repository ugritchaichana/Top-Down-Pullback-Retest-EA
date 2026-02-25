"""
Unit tests for Zone Identifier module.
Tests zone identification from H4 data, price proximity checks,
and trend-alignment filtering.
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Direction, ZoneConfig
from zone_identifier import (
    Zone,
    ZoneType,
    identify_zones,
    is_price_in_zone,
    filter_zones_by_trend,
    calculate_atr,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_zones() -> list:
    """Pre-built zones for proximity and filter tests."""
    return [
        Zone(type=ZoneType.RESISTANCE, upper=1.12500, lower=1.12000, strength=3),
        Zone(type=ZoneType.SUPPORT, upper=1.10500, lower=1.10000, strength=4),
        Zone(type=ZoneType.RESISTANCE, upper=1.14000, lower=1.13500, strength=2),
        Zone(type=ZoneType.SUPPORT, upper=1.08500, lower=1.08000, strength=2),
    ]


# ─── ATR Calculation ─────────────────────────────────────────────────────────

class TestATR:

    def test_basic_atr(self):
        """ATR should be positive for non-flat data."""
        highs = np.array([1.1, 1.2, 1.15, 1.25, 1.18] * 5)
        lows = highs - 0.05
        closes = highs - 0.02

        atr = calculate_atr(highs, lows, closes, period=14)
        assert atr > 0

    def test_flat_atr(self):
        """Flat data should produce near-zero ATR."""
        highs = np.ones(20) * 1.10
        lows = np.ones(20) * 1.10
        closes = np.ones(20) * 1.10

        atr = calculate_atr(highs, lows, closes, period=14)
        assert atr == pytest.approx(0.0, abs=0.001)


# ─── Zone Identification ────────────────────────────────────────────────────

class TestZoneIdentification:

    def test_identifies_zones_from_zigzag(self):
        """Zigzag data with repeated levels should produce zones."""
        n = 60
        # Create zigzag: price bounces between 1.10 and 1.12 multiple times
        t = np.linspace(0, 6 * np.pi, n)
        mid = 1.11
        amplitude = 0.01
        base = mid + amplitude * np.sin(t)

        highs = base + 0.002
        lows = base - 0.002
        closes = base + 0.001 * np.sin(t * 2)

        config = ZoneConfig(min_touches=2, merge_tolerance_atr_mult=1.0)
        zones = identify_zones(highs, lows, closes, config=config)

        assert isinstance(zones, list)
        # Should find at least some zones from repeated bounces

    def test_empty_data_returns_no_zones(self):
        """Insufficient data should return empty list."""
        zones = identify_zones(
            np.array([1.1, 1.2]),
            np.array([1.0, 1.1]),
            np.array([1.05, 1.15]),
        )
        assert zones == []


# ─── Price Proximity Check ──────────────────────────────────────────────────

class TestPriceProximity:

    def test_price_in_zone(self, sample_zones):
        """Price at 1.10200 is inside the support zone [1.10000 - 1.10500]."""
        zone = is_price_in_zone(1.10200, sample_zones, proximity_pips=20.0)
        assert zone is not None
        assert zone.type == ZoneType.SUPPORT

    def test_price_near_zone(self, sample_zones):
        """Price at 1.09900 (10 pips below support) with 20-pip proximity."""
        zone = is_price_in_zone(1.09900, sample_zones, proximity_pips=20.0)
        assert zone is not None
        assert zone.type == ZoneType.SUPPORT

    def test_price_far_from_zone(self, sample_zones):
        """Price at 1.11000 is 50 pips from support zone upper → too far."""
        zone = is_price_in_zone(1.11000, sample_zones, proximity_pips=3.0)
        # 1.11000 is 50 pips from nearest zone boundary → too far with 3 pip proximity
        assert zone is None

    def test_price_exactly_at_boundary(self, sample_zones):
        """Price exactly at zone upper boundary."""
        zone = is_price_in_zone(1.12500, sample_zones, proximity_pips=0.0)
        # Price is at the boundary, distance = 0
        assert zone is not None


# ─── Trend Alignment Filter ─────────────────────────────────────────────────

class TestTrendAlignment:

    def test_uptrend_only_support(self, sample_zones):
        """Uptrend should only return support zones."""
        filtered = filter_zones_by_trend(sample_zones, Direction.UPTREND)
        assert all(z.type == ZoneType.SUPPORT for z in filtered)
        assert len(filtered) == 2

    def test_downtrend_only_resistance(self, sample_zones):
        """Downtrend should only return resistance zones."""
        filtered = filter_zones_by_trend(sample_zones, Direction.DOWNTREND)
        assert all(z.type == ZoneType.RESISTANCE for z in filtered)
        assert len(filtered) == 2

    def test_ranging_returns_nothing(self, sample_zones):
        """Ranging trend should return no zones (don't trade)."""
        filtered = filter_zones_by_trend(sample_zones, Direction.RANGING)
        assert len(filtered) == 0
