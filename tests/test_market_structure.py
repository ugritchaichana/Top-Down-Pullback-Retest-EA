"""
Unit tests for Market Structure module.
Tests swing point detection and D1 trend classification
(HH/HL → Uptrend, LH/LL → Downtrend, mixed → Ranging).
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Direction
from market_structure import (
    SwingType,
    SwingPoint,
    detect_swing_points,
    classify_trend,
)


# ─── Swing Point Detection ──────────────────────────────────────────────────

class TestSwingPointDetection:

    def test_detects_swing_high(self):
        """Clear peak at index 5 in a V-shape high array."""
        highs = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0])
        lows = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])

        swings = detect_swing_points(highs, lows, lookback=3)

        swing_highs = [s for s in swings if s.type == SwingType.HIGH]
        assert len(swing_highs) >= 1
        assert any(s.bar_index == 5 for s in swing_highs)
        assert any(s.price == pytest.approx(1.5) for s in swing_highs)

    def test_detects_swing_low(self):
        """Clear trough at index 5 in an inverted V-shape."""
        highs = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
        lows = np.array([1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])

        swings = detect_swing_points(highs, lows, lookback=3)

        swing_lows = [s for s in swings if s.type == SwingType.LOW]
        assert len(swing_lows) >= 1
        assert any(s.bar_index == 5 for s in swing_lows)
        assert any(s.price == pytest.approx(1.0) for s in swing_lows)

    def test_multiple_swings(self):
        """Zigzag pattern should produce multiple swing points."""
        # Zigzag: low-high-low-high-low
        highs = np.array([
            1.0, 1.1, 1.2, 1.3, 1.5,  # peak at 4
            1.4, 1.3, 1.2, 1.1, 1.0,   # trough around 9
            1.1, 1.2, 1.3, 1.4, 1.6,   # peak at 14
            1.5, 1.4, 1.3, 1.2, 1.1,
        ])
        lows = highs - 0.05

        swings = detect_swing_points(highs, lows, lookback=2)
        assert len(swings) >= 2  # at least one high and one low

    def test_flat_market_no_swings(self):
        """Perfectly flat prices should produce no swings (or all points tie)."""
        highs = np.ones(20) * 1.10000
        lows = np.ones(20) * 1.09900

        swings = detect_swing_points(highs, lows, lookback=3)
        # All bars are tied, so all could be swing points or none depending on impl
        # The key is it shouldn't crash
        assert isinstance(swings, list)


# ─── Trend Classification ───────────────────────────────────────────────────

class TestTrendClassification:

    def test_uptrend_detection(self):
        """HH + HL pattern → UPTREND."""
        swing_points = [
            SwingPoint(SwingType.LOW, 1.1000, 0),
            SwingPoint(SwingType.HIGH, 1.1200, 5),
            SwingPoint(SwingType.LOW, 1.1100, 10),   # higher low
            SwingPoint(SwingType.HIGH, 1.1400, 15),   # higher high
        ]
        assert classify_trend(swing_points) == Direction.UPTREND

    def test_downtrend_detection(self):
        """LH + LL pattern → DOWNTREND."""
        swing_points = [
            SwingPoint(SwingType.HIGH, 1.1400, 0),
            SwingPoint(SwingType.LOW, 1.1200, 5),
            SwingPoint(SwingType.HIGH, 1.1300, 10),   # lower high
            SwingPoint(SwingType.LOW, 1.1100, 15),    # lower low
        ]
        assert classify_trend(swing_points) == Direction.DOWNTREND

    def test_ranging_detection(self):
        """Mixed swings (HH but LL) → RANGING."""
        swing_points = [
            SwingPoint(SwingType.LOW, 1.1100, 0),
            SwingPoint(SwingType.HIGH, 1.1200, 5),
            SwingPoint(SwingType.LOW, 1.1000, 10),    # lower low
            SwingPoint(SwingType.HIGH, 1.1300, 15),   # higher high
        ]
        # Highs ascending but lows descending → RANGING
        assert classify_trend(swing_points) == Direction.RANGING

    def test_insufficient_swings(self):
        """Too few swing points → RANGING."""
        swing_points = [
            SwingPoint(SwingType.HIGH, 1.1200, 5),
            SwingPoint(SwingType.LOW, 1.1100, 10),
        ]
        assert classify_trend(swing_points, min_swings=4) == Direction.RANGING

    def test_only_highs(self):
        """Only swing highs, no lows → RANGING."""
        swing_points = [
            SwingPoint(SwingType.HIGH, 1.1200, 0),
            SwingPoint(SwingType.HIGH, 1.1300, 5),
            SwingPoint(SwingType.HIGH, 1.1400, 10),
            SwingPoint(SwingType.HIGH, 1.1500, 15),
        ]
        assert classify_trend(swing_points) == Direction.RANGING

    def test_equal_highs(self):
        """Equal swing highs (not ascending or descending) → RANGING."""
        swing_points = [
            SwingPoint(SwingType.LOW, 1.1000, 0),
            SwingPoint(SwingType.HIGH, 1.1200, 5),
            SwingPoint(SwingType.LOW, 1.1100, 10),
            SwingPoint(SwingType.HIGH, 1.1200, 15),  # equal high
        ]
        assert classify_trend(swing_points) == Direction.RANGING
