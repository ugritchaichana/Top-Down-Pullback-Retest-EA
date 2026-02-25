"""
Unit tests for Fibonacci Retracement calculation.
Tests level accuracy for both uptrend and downtrend,
entry zone calculation, and edge cases.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Direction
from signal_generator import calculate_fibonacci, FibLevels


# ─── Fibonacci Level Tests ───────────────────────────────────────────────────

class TestFibonacciLevels:

    def test_fibo_uptrend_levels(self):
        """
        Uptrend: swing_low=1.10000, swing_high=1.12000.
        Range = 0.02000
        Retracement DOWN from high:
          0%   = 1.12000
          23.6%= 1.11528
          38.2%= 1.11236
          50%  = 1.11000
          61.8%= 1.10764
          78.6%= 1.10428
          100% = 1.10000
        """
        fib = calculate_fibonacci(1.10000, 1.12000, Direction.UPTREND)

        assert fib.level_0 == pytest.approx(1.12000, abs=0.00001)
        assert fib.level_236 == pytest.approx(1.11528, abs=0.00001)
        assert fib.level_382 == pytest.approx(1.11236, abs=0.00001)
        assert fib.level_500 == pytest.approx(1.11000, abs=0.00001)
        assert fib.level_618 == pytest.approx(1.10764, abs=0.00001)
        assert fib.level_786 == pytest.approx(1.10428, abs=0.00001)
        assert fib.level_100 == pytest.approx(1.10000, abs=0.00001)

    def test_fibo_downtrend_levels(self):
        """
        Downtrend: swing_low=1.08000, swing_high=1.10000.
        Range = 0.02000
        Retracement UP from low:
          0%   = 1.08000
          23.6%= 1.08472
          38.2%= 1.08764
          50%  = 1.09000
          61.8%= 1.09236
          78.6%= 1.09572
          100% = 1.10000
        """
        fib = calculate_fibonacci(1.08000, 1.10000, Direction.DOWNTREND)

        assert fib.level_0 == pytest.approx(1.08000, abs=0.00001)
        assert fib.level_236 == pytest.approx(1.08472, abs=0.00001)
        assert fib.level_382 == pytest.approx(1.08764, abs=0.00001)
        assert fib.level_500 == pytest.approx(1.09000, abs=0.00001)
        assert fib.level_618 == pytest.approx(1.09236, abs=0.00001)
        assert fib.level_786 == pytest.approx(1.09572, abs=0.00001)
        assert fib.level_100 == pytest.approx(1.10000, abs=0.00001)

    def test_fibo_small_range(self):
        """Small range (10 pips) should still compute correctly."""
        fib = calculate_fibonacci(1.10000, 1.10100, Direction.UPTREND)
        assert fib.level_500 == pytest.approx(1.10050, abs=0.00001)
        assert fib.level_618 == pytest.approx(1.10038, abs=0.00002)


# ─── Entry Zone Tests ────────────────────────────────────────────────────────

class TestEntryZone:

    def test_entry_zone_midpoint_uptrend(self):
        """Entry price = midpoint of Fibo 50% and 61.8% in uptrend."""
        fib = calculate_fibonacci(1.10000, 1.12000, Direction.UPTREND)
        entry = fib.get_entry_price()

        expected = (fib.level_500 + fib.level_618) / 2.0
        assert entry == pytest.approx(expected, abs=0.00001)

    def test_entry_zone_midpoint_downtrend(self):
        """Entry price = midpoint of Fibo 50% and 61.8% in downtrend."""
        fib = calculate_fibonacci(1.08000, 1.10000, Direction.DOWNTREND)
        entry = fib.get_entry_price()

        expected = (fib.level_500 + fib.level_618) / 2.0
        assert entry == pytest.approx(expected, abs=0.00001)

    def test_entry_zone_bounds(self):
        """get_entry_zone should return (upper, lower) of the discount zone."""
        fib = calculate_fibonacci(1.10000, 1.12000, Direction.UPTREND)
        upper, lower = fib.get_entry_zone()

        # In uptrend, 50% > 61.8% (retracing down)
        assert upper >= lower
        assert upper == pytest.approx(fib.level_500, abs=0.00001)
        assert lower == pytest.approx(fib.level_618, abs=0.00001)


# ─── Edge Cases ──────────────────────────────────────────────────────────────

class TestFibEdgeCases:

    def test_equal_high_low_raises(self):
        """swing_low == swing_high should raise ValueError."""
        with pytest.raises(ValueError, match="must be less than"):
            calculate_fibonacci(1.10000, 1.10000, Direction.UPTREND)

    def test_inverted_high_low_raises(self):
        """swing_low > swing_high should raise ValueError."""
        with pytest.raises(ValueError, match="must be less than"):
            calculate_fibonacci(1.12000, 1.10000, Direction.UPTREND)

    def test_fib_preserves_swing_values(self):
        """FibLevels should store original swing values."""
        fib = calculate_fibonacci(1.05000, 1.15000, Direction.UPTREND)
        assert fib.swing_low == pytest.approx(1.05000)
        assert fib.swing_high == pytest.approx(1.15000)
        assert fib.direction == Direction.UPTREND
