"""
Tests for Break Even (Risk-Free Trade) logic in risk_manager.py.
Covers trigger conditions, edge cases, and SL calculation.
"""

import pytest

from config import Direction
from risk_manager import (
    BreakEvenConfig,
    should_apply_break_even,
    get_break_even_sl,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def default_be_config():
    return BreakEvenConfig(
        enabled=True,
        trigger_rr=1.0,
        trigger_tp_percent=50.0,
        spread_buffer_pips=1.0,
    )


# ─── should_apply_break_even tests ──────────────────────────────────────────

class TestShouldApplyBreakEven:
    """Test break even trigger logic."""

    def test_buy_rr_1_1_reached(self, default_be_config):
        """Buy: price moved past 1:1 distance → should trigger BE."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.10510,  # +51 pips profit (past 1:1 threshold)
            sl_price=1.09500,       # SL is 50 pips below → RR = 1:1 at +50
            tp_price=1.11500,       # TP = 1:3
            direction=Direction.UPTREND,
            be_config=default_be_config,
        )
        assert result is True

    def test_sell_rr_1_1_reached(self, default_be_config):
        """Sell: price moved 1:1 distance → should trigger BE."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.09500,  # +50 pips profit
            sl_price=1.10500,       # SL is 50 pips above
            tp_price=1.08500,       # TP = 1:3
            direction=Direction.DOWNTREND,
            be_config=default_be_config,
        )
        assert result is True

    def test_buy_price_not_enough_profit(self, default_be_config):
        """Buy: price only moved 30/50 pips → NOT enough for 1:1."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.10300,  # only +30 pips
            sl_price=1.09500,       # SL = 50 pips
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=default_be_config,
        )
        assert result is False

    def test_buy_price_below_entry(self, default_be_config):
        """Buy: price is below entry → no profit, no BE."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.09800,  # negative P&L
            sl_price=1.09500,
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=default_be_config,
        )
        assert result is False

    def test_sell_price_above_entry(self, default_be_config):
        """Sell: price is above entry → no profit, no BE."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.10200,  # negative P&L for sell
            sl_price=1.10500,
            tp_price=1.08500,
            direction=Direction.DOWNTREND,
            be_config=default_be_config,
        )
        assert result is False

    def test_already_break_even_buy(self, default_be_config):
        """Buy: SL already at entry → should NOT apply again."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.10600,
            sl_price=1.10010,  # SL already above entry (BE applied)
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=default_be_config,
        )
        assert result is False

    def test_already_break_even_sell(self, default_be_config):
        """Sell: SL already at entry → should NOT apply again."""
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.09400,
            sl_price=1.09990,  # SL already below entry (BE applied)
            tp_price=1.08500,
            direction=Direction.DOWNTREND,
            be_config=default_be_config,
        )
        assert result is False

    def test_disabled_config(self):
        """BE disabled → always False."""
        config = BreakEvenConfig(enabled=False)
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.11000,
            sl_price=1.09500,
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=config,
        )
        assert result is False

    def test_tp_percent_trigger(self):
        """BE triggers at 50% of TP distance when that's less than RR 1:1."""
        # SL distance = 100 pips, TP distance = 300 pips (1:3)
        # RR trigger = 100 pips (1:1), TP% trigger = 150 pips (50% of 300)
        # min(100, 150) = 100, so RR trigger wins
        config = BreakEvenConfig(trigger_rr=1.0, trigger_tp_percent=50.0)
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.11000,  # +100 pips
            sl_price=1.09000,       # SL = 100 pips
            tp_price=1.13000,       # TP = 300 pips (1:3)
            direction=Direction.UPTREND,
            be_config=config,
        )
        assert result is True

    def test_custom_trigger_rr(self):
        """Custom RR trigger at 2:1 → requires more profit."""
        config = BreakEvenConfig(trigger_rr=2.0, trigger_tp_percent=100.0)
        # SL = 50 pips, need 100 pips profit for 2:1
        result = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.10800,  # +80 pips, less than 100
            sl_price=1.09500,
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=config,
        )
        assert result is False

        # Price reaches past 100 pips → triggers 2:1
        result2 = should_apply_break_even(
            entry_price=1.10000,
            current_price=1.11010,  # +101 pips, past 2:1 threshold
            sl_price=1.09500,
            tp_price=1.11500,
            direction=Direction.UPTREND,
            be_config=config,
        )
        assert result2 is True


# ─── get_break_even_sl tests ────────────────────────────────────────────────

class TestGetBreakEvenSL:
    """Test break even SL calculation."""

    def test_buy_sl_above_entry(self):
        """Buy BE: SL should be entry + buffer."""
        sl = get_break_even_sl(
            entry_price=1.10000,
            direction=Direction.UPTREND,
            spread_buffer_pips=1.0,
            point_value=0.0001,
        )
        # 1 pip buffer = 0.0001 * 10 * 1.0 = 0.001
        expected = 1.10000 + 0.001
        assert abs(sl - expected) < 1e-6

    def test_sell_sl_below_entry(self):
        """Sell BE: SL should be entry - buffer."""
        sl = get_break_even_sl(
            entry_price=1.10000,
            direction=Direction.DOWNTREND,
            spread_buffer_pips=1.0,
            point_value=0.0001,
        )
        expected = 1.10000 - 0.001
        assert abs(sl - expected) < 1e-6

    def test_zero_buffer(self):
        """Zero buffer → SL exactly at entry."""
        sl = get_break_even_sl(
            entry_price=1.10000,
            direction=Direction.UPTREND,
            spread_buffer_pips=0.0,
            point_value=0.0001,
        )
        assert abs(sl - 1.10000) < 1e-8

    def test_large_spread_buffer(self):
        """Large buffer for high-spread symbols."""
        sl = get_break_even_sl(
            entry_price=1.10000,
            direction=Direction.UPTREND,
            spread_buffer_pips=3.0,
            point_value=0.0001,
        )
        # 3 pips = 0.003
        expected = 1.10000 + 0.003
        assert abs(sl - expected) < 1e-6
