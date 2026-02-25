"""
Unit tests for Risk Manager module.
Tests lot sizing, SL/TP calculation, RR validation, spread check,
daily loss check, and trading hours filter.
"""

import sys
import os
import pytest
from datetime import datetime, timezone, timedelta

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Direction, RiskConfig, RiskMode, TimeFilterConfig
from risk_manager import (
    SymbolInfo,
    calculate_lot_size,
    calculate_sl,
    calculate_tp,
    validate_rr,
    check_spread,
    check_daily_loss,
    is_trading_hours,
    price_to_pips,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def eurusd_info() -> SymbolInfo:
    """Typical EURUSD 5-digit broker symbol info."""
    return SymbolInfo(
        name="EURUSD",
        point=0.00001,
        digits=5,
        trade_tick_value=1.0,   # $1 per tick per lot
        trade_tick_size=0.00001,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
    )


@pytest.fixture
def risk_config_pct() -> RiskConfig:
    """Percentage-based risk config."""
    return RiskConfig(mode=RiskMode.PERCENTAGE, risk_percent=1.0)


@pytest.fixture
def risk_config_fixed() -> RiskConfig:
    """Fixed dollar risk config."""
    return RiskConfig(mode=RiskMode.FIXED_DOLLAR, fixed_risk_usd=16.67)


# ─── Lot Size Tests ──────────────────────────────────────────────────────────

class TestLotSize:

    def test_lot_size_percentage_risk(self, eurusd_info, risk_config_pct):
        """1% of $10,000 equity with 50-pip SL → $100 / (50 × $10) = 0.20 lot."""
        lot = calculate_lot_size(
            equity=10000.0,
            sl_pips=50.0,
            symbol_info=eurusd_info,
            config=risk_config_pct,
        )
        assert lot == pytest.approx(0.20, abs=0.01)

    def test_lot_size_fixed_dollar(self, eurusd_info, risk_config_fixed):
        """$16.67 risk with 30-pip SL → $16.67 / (30 × $10) = 0.056 → 0.06 lot."""
        lot = calculate_lot_size(
            equity=10000.0,
            sl_pips=30.0,
            symbol_info=eurusd_info,
            config=risk_config_fixed,
        )
        assert lot == pytest.approx(0.06, abs=0.01)

    def test_lot_size_zero_sl_raises(self, eurusd_info, risk_config_pct):
        """Division by zero guard."""
        with pytest.raises(ValueError, match="positive"):
            calculate_lot_size(
                equity=10000.0,
                sl_pips=0.0,
                symbol_info=eurusd_info,
                config=risk_config_pct,
            )

    def test_lot_size_negative_sl_raises(self, eurusd_info, risk_config_pct):
        """Negative SL should raise."""
        with pytest.raises(ValueError, match="positive"):
            calculate_lot_size(
                equity=10000.0,
                sl_pips=-10.0,
                symbol_info=eurusd_info,
                config=risk_config_pct,
            )

    def test_lot_size_clamped_to_min(self, eurusd_info, risk_config_pct):
        """Tiny equity should clamp to volume_min."""
        lot = calculate_lot_size(
            equity=100.0,      # very small
            sl_pips=500.0,     # very large SL
            symbol_info=eurusd_info,
            config=risk_config_pct,
        )
        assert lot >= eurusd_info.volume_min

    def test_lot_size_clamped_to_max(self, eurusd_info, risk_config_pct):
        """Huge equity should clamp to volume_max."""
        lot = calculate_lot_size(
            equity=100_000_000.0,
            sl_pips=1.0,
            symbol_info=eurusd_info,
            config=risk_config_pct,
        )
        assert lot <= eurusd_info.volume_max


# ─── SL Calculation Tests ────────────────────────────────────────────────────

class TestSLCalculation:

    def test_sl_buy(self):
        """Buy SL = swing_low - buffer_pips (below the low)."""
        sl = calculate_sl(1.10000, Direction.UPTREND, buffer_pips=5.0, point_value=0.0001)
        expected = 1.10000 - (5.0 * 0.0001 * 10)  # 1.09500
        assert sl == pytest.approx(expected, abs=0.00001)

    def test_sl_sell(self):
        """Sell SL = swing_high + buffer_pips (above the high)."""
        sl = calculate_sl(1.12000, Direction.DOWNTREND, buffer_pips=5.0, point_value=0.0001)
        expected = 1.12000 + (5.0 * 0.0001 * 10)  # 1.12500
        assert sl == pytest.approx(expected, abs=0.00001)


# ─── TP & RR Tests ───────────────────────────────────────────────────────────

class TestTPAndRR:

    def test_tp_rr_ratio_buy(self):
        """Buy TP at exactly 1:3 RR."""
        tp = calculate_tp(
            entry_price=1.10000,
            sl_price=1.09500,
            direction=Direction.UPTREND,
            min_rr=3.0,
        )
        sl_distance = 1.10000 - 1.09500  # 0.005
        expected = 1.10000 + sl_distance * 3.0  # 1.11500
        assert tp == pytest.approx(expected, abs=0.00001)

    def test_tp_rr_ratio_sell(self):
        """Sell TP at exactly 1:3 RR."""
        tp = calculate_tp(
            entry_price=1.12000,
            sl_price=1.12500,
            direction=Direction.DOWNTREND,
            min_rr=3.0,
        )
        sl_distance = 1.12500 - 1.12000  # 0.005
        expected = 1.12000 - sl_distance * 3.0  # 1.10500
        assert tp == pytest.approx(expected, abs=0.00001)

    def test_rr_valid(self):
        """Valid RR without opposing zone."""
        valid, rr, reason = validate_rr(
            entry_price=1.10000,
            sl_price=1.09500,
            tp_price=1.11600,  # slightly above 1:3 to avoid float boundary
            next_zone_price=None,
            direction=Direction.UPTREND,
        )
        assert valid is True
        assert rr >= 3.0

    def test_rr_too_low(self):
        """RR below minimum should be rejected."""
        valid, rr, reason = validate_rr(
            entry_price=1.10000,
            sl_price=1.09500,
            tp_price=1.10800,  # only 1.6 RR
            next_zone_price=None,
            direction=Direction.UPTREND,
        )
        assert valid is False
        assert "below minimum" in reason

    def test_rr_blocked_by_zone(self):
        """TP hits opposing zone before reaching 1:3 → rejected."""
        valid, rr, reason = validate_rr(
            entry_price=1.10000,
            sl_price=1.09500,
            tp_price=1.11600,     # TP past 1:3
            next_zone_price=1.10800,  # resistance blocks at 1:1.6 (< 1:3)
            direction=Direction.UPTREND,
            min_rr=3.0,
        )
        assert valid is False
        assert "Opposing zone" in reason


# ─── Spread Check Tests ──────────────────────────────────────────────────────

class TestSpreadCheck:

    def test_spread_acceptable(self):
        """Spread within limit should pass."""
        ok, pips = check_spread(15, "EURUSD", 0.00001)  # 1.5 pips
        assert ok is True
        assert pips == pytest.approx(1.5, abs=0.1)

    def test_spread_too_wide(self):
        """Spread above limit should fail."""
        ok, pips = check_spread(30, "EURUSD", 0.00001)  # 3.0 pips > 2.0 max
        assert ok is False


# ─── Daily Loss Check Tests ──────────────────────────────────────────────────

class TestDailyLoss:

    def test_within_limit(self):
        """2% loss should still allow trading (max 3%)."""
        can_trade, loss = check_daily_loss(9800, 10000, max_loss_percent=3.0)
        assert can_trade is True
        assert loss == pytest.approx(2.0)

    def test_at_limit(self):
        """Exactly 3% loss should halt trading."""
        can_trade, loss = check_daily_loss(9700, 10000, max_loss_percent=3.0)
        assert can_trade is False
        assert loss == pytest.approx(3.0)

    def test_profit_day(self):
        """Profitable day should always allow trading."""
        can_trade, loss = check_daily_loss(10200, 10000, max_loss_percent=3.0)
        assert can_trade is True


# ─── Trading Hours Tests ─────────────────────────────────────────────────────

class TestTradingHours:

    @pytest.fixture
    def time_config(self):
        return TimeFilterConfig(start_hour=20, end_hour=0, gmt_offset=7)

    def test_within_hours(self, time_config):
        """21:00 GMT+7 = 14:00 UTC → should be in trading hours."""
        utc_time = datetime(2025, 1, 15, 14, 0, 0, tzinfo=timezone.utc)
        assert is_trading_hours(utc_time, time_config) is True

    def test_outside_hours_morning(self, time_config):
        """10:00 GMT+7 = 03:00 UTC → should be outside."""
        utc_time = datetime(2025, 1, 15, 3, 0, 0, tzinfo=timezone.utc)
        assert is_trading_hours(utc_time, time_config) is False

    def test_boundary_start(self, time_config):
        """Exactly 20:00 GMT+7 = 13:00 UTC → should be in hours."""
        utc_time = datetime(2025, 1, 15, 13, 0, 0, tzinfo=timezone.utc)
        assert is_trading_hours(utc_time, time_config) is True

    def test_boundary_end(self, time_config):
        """Exactly 00:00 GMT+7 = 17:00 UTC → should be outside (end exclusive)."""
        utc_time = datetime(2025, 1, 15, 17, 0, 0, tzinfo=timezone.utc)
        assert is_trading_hours(utc_time, time_config) is False


# ─── Pips Helper Tests ───────────────────────────────────────────────────────

class TestPipsHelper:

    def test_price_to_pips(self):
        """50 pips = 0.005 price distance for EUR pairs."""
        pips = price_to_pips(0.00500, point_value=0.0001)
        assert pips == pytest.approx(50.0)

    def test_price_to_pips_negative(self):
        """Should handle negative distances (absolute value)."""
        pips = price_to_pips(-0.00300, point_value=0.0001)
        assert pips == pytest.approx(30.0)
