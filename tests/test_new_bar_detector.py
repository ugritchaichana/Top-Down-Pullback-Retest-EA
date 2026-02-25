"""
Tests for NewBarDetector — Resource optimization (On New Bar event).
Verifies that D1/H4 recalculation triggers only on new candle events.
"""

import pytest
import numpy as np

from state_machine import NewBarDetector


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_rates(timestamps):
    """Create a minimal numpy structured array mimicking MT5 rates."""
    dtype = np.dtype([
        ("time", np.int64),
        ("open", np.float64),
        ("high", np.float64),
        ("low", np.float64),
        ("close", np.float64),
    ])
    data = np.zeros(len(timestamps), dtype=dtype)
    data["time"] = timestamps
    data["open"] = 1.10
    data["high"] = 1.11
    data["low"] = 1.09
    data["close"] = 1.105
    return data


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestNewBarDetector:
    """Test the New Bar detection mechanism."""

    def test_first_call_is_always_new(self):
        """First call for a symbol/timeframe → always returns True."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        result = detector.is_new_bar("EURUSD", 16408, rates)
        assert result is True

    def test_same_bar_returns_false(self):
        """Same bar time on subsequent call → returns False."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)
        result = detector.is_new_bar("EURUSD", 16408, rates)
        assert result is False

    def test_new_bar_detected(self):
        """New bar time → returns True."""
        detector = NewBarDetector()
        rates1 = _make_rates([1000, 2000, 3000])
        rates2 = _make_rates([1000, 2000, 3000, 4000])

        detector.is_new_bar("EURUSD", 16408, rates1)
        result = detector.is_new_bar("EURUSD", 16408, rates2)
        assert result is True

    def test_different_symbols_tracked_independently(self):
        """EURUSD and EURGBP track bars independently."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)
        result = detector.is_new_bar("EURGBP", 16408, rates)
        assert result is True  # first call for EURGBP

    def test_different_timeframes_tracked_independently(self):
        """D1 and H4 for same symbol track bars independently."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)  # D1
        result = detector.is_new_bar("EURUSD", 16388, rates)  # H4
        assert result is True  # first call for H4

    def test_none_rates_returns_false(self):
        """None rates → returns False (no data)."""
        detector = NewBarDetector()
        result = detector.is_new_bar("EURUSD", 16408, None)
        assert result is False

    def test_empty_rates_returns_false(self):
        """Empty array → returns False."""
        detector = NewBarDetector()
        rates = _make_rates([])
        result = detector.is_new_bar("EURUSD", 16408, rates)
        assert result is False

    def test_reset_specific_symbol(self):
        """Resetting a symbol forces re-detection on next call."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)
        detector.reset("EURUSD")

        # After reset, same bar should be treated as new
        result = detector.is_new_bar("EURUSD", 16408, rates)
        assert result is True

    def test_reset_all(self):
        """Full reset clears all tracking."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)
        detector.is_new_bar("EURGBP", 16408, rates)
        detector.reset()

        assert detector.is_new_bar("EURUSD", 16408, rates) is True
        assert detector.is_new_bar("EURGBP", 16408, rates) is True

    def test_rapid_successive_checks_no_false_positive(self):
        """Multiple rapid checks with unchanged bar → all return False."""
        detector = NewBarDetector()
        rates = _make_rates([1000, 2000, 3000])

        detector.is_new_bar("EURUSD", 16408, rates)  # True (first)

        for _ in range(10):
            assert detector.is_new_bar("EURUSD", 16408, rates) is False

    def test_bar_time_goes_forward_then_back(self):
        """Bar time goes backward (rare edge case) → treated as new bar."""
        detector = NewBarDetector()
        rates1 = _make_rates([1000, 2000, 3000])
        rates2 = _make_rates([1000, 2000])  # last bar = 2000 (went back)

        detector.is_new_bar("EURUSD", 16408, rates1)
        result = detector.is_new_bar("EURUSD", 16408, rates2)
        assert result is True  # different bar time → True
