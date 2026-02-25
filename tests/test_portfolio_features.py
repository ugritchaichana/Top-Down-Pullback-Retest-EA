"""
Tests for Multi-Symbol Portfolio Features.

Covers:
- Daily profit target detection (is_daily_target_reached)
- Margin level check (check_margin_level)
- Max open trades guard (check_max_open_trades)
- Dynamic equity-based lot sizing (compounding down)
- Account health logging (log_account_health, log_portfolio_status)
- StateManager portfolio-level guards
"""

import sys
import os
import pytest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TradingConfig, Direction, EAState, RiskConfig, RiskMode,
    AccountSafetyConfig,
)
from risk_manager import (
    is_daily_target_reached,
    check_margin_level,
    check_max_open_trades,
    calculate_lot_size,
    SymbolInfo,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def eurusd_info() -> SymbolInfo:
    return SymbolInfo(
        name="EURUSD",
        point=0.00001,
        digits=5,
        trade_tick_value=1.0,
        trade_tick_size=0.00001,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
    )


@pytest.fixture
def risk_config() -> RiskConfig:
    return RiskConfig(mode=RiskMode.PERCENTAGE, risk_percent=1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Daily Profit Target Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestDailyProfitTarget:

    def test_target_not_reached_zero_pnl(self):
        """No trades today → target not reached."""
        hit, pct = is_daily_target_reached(0.0, 10000.0, target_pct=2.0)
        assert hit is False
        assert pct == 0.0

    def test_target_not_reached_small_profit(self):
        """1% profit → target not reached (need 2%)."""
        hit, pct = is_daily_target_reached(100.0, 10000.0, target_pct=2.0)
        assert hit is False
        assert pct == pytest.approx(1.0)

    def test_target_reached_exactly(self):
        """Exactly 2% profit → target reached."""
        hit, pct = is_daily_target_reached(200.0, 10000.0, target_pct=2.0)
        assert hit is True
        assert pct == pytest.approx(2.0)

    def test_target_exceeded(self):
        """3% profit → target reached."""
        hit, pct = is_daily_target_reached(300.0, 10000.0, target_pct=2.0)
        assert hit is True
        assert pct == pytest.approx(3.0)

    def test_negative_pnl(self):
        """Loss day → target not reached."""
        hit, pct = is_daily_target_reached(-150.0, 10000.0, target_pct=2.0)
        assert hit is False
        assert pct == pytest.approx(-1.5)

    def test_zero_starting_equity(self):
        """Safety: zero starting equity → target not reached."""
        hit, pct = is_daily_target_reached(100.0, 0.0, target_pct=2.0)
        assert hit is False


# ═══════════════════════════════════════════════════════════════════════════════
# Margin Level Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestMarginLevel:

    def test_margin_above_threshold(self):
        """1200% margin → can open trades."""
        ok, lvl = check_margin_level(1200.0, min_margin_level=500.0)
        assert ok is True
        assert lvl == 1200.0

    def test_margin_exactly_at_threshold(self):
        """Exactly 500% → can open trades."""
        ok, lvl = check_margin_level(500.0, min_margin_level=500.0)
        assert ok is True

    def test_margin_below_threshold(self):
        """300% < 500% → blocked."""
        ok, lvl = check_margin_level(300.0, min_margin_level=500.0)
        assert ok is False
        assert lvl == 300.0

    def test_margin_zero_no_positions(self):
        """0% margin = no positions → always OK."""
        ok, lvl = check_margin_level(0.0, min_margin_level=500.0)
        assert ok is True

    def test_margin_very_low(self):
        """100% margin → definitely blocked."""
        ok, lvl = check_margin_level(100.0, min_margin_level=500.0)
        assert ok is False


# ═══════════════════════════════════════════════════════════════════════════════
# Max Open Trades Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestMaxOpenTrades:

    def test_can_open_when_empty(self):
        """No positions → can open."""
        assert check_max_open_trades(0, max_total=3) is True

    def test_can_open_when_below_limit(self):
        """2 positions, max 3 → can open."""
        assert check_max_open_trades(2, max_total=3) is True

    def test_blocked_at_limit(self):
        """3 positions, max 3 → blocked."""
        assert check_max_open_trades(3, max_total=3) is False

    def test_blocked_above_limit(self):
        """4 positions, max 3 → blocked."""
        assert check_max_open_trades(4, max_total=3) is False

    def test_single_trade_limit(self):
        """Max 1 trade only."""
        assert check_max_open_trades(0, max_total=1) is True
        assert check_max_open_trades(1, max_total=1) is False


# ═══════════════════════════════════════════════════════════════════════════════
# Dynamic Equity-Based Lot Sizing (Compounding)
# ═══════════════════════════════════════════════════════════════════════════════

class TestEquityBasedLotSizing:

    def test_lot_scales_with_equity(self, eurusd_info, risk_config):
        """Lot should be proportional to equity."""
        lot_10k = calculate_lot_size(10000.0, 50.0, eurusd_info, risk_config)
        lot_5k = calculate_lot_size(5000.0, 50.0, eurusd_info, risk_config)
        # Half equity → half lot (approximately)
        assert lot_5k == pytest.approx(lot_10k / 2, abs=0.02)

    def test_lot_reduces_on_drawdown(self, eurusd_info, risk_config):
        """After a drawdown (equity down), lot size should be smaller."""
        lot_before = calculate_lot_size(10000.0, 50.0, eurusd_info, risk_config)
        # Simulate 10% drawdown
        lot_after = calculate_lot_size(9000.0, 50.0, eurusd_info, risk_config)
        assert lot_after < lot_before

    def test_lot_increases_on_profit(self, eurusd_info, risk_config):
        """After profit (equity up), lot size should be larger."""
        lot_before = calculate_lot_size(10000.0, 50.0, eurusd_info, risk_config)
        lot_after = calculate_lot_size(11000.0, 50.0, eurusd_info, risk_config)
        assert lot_after > lot_before

    def test_lot_formula_equity_based(self, eurusd_info, risk_config):
        """Lot = (Equity * risk%) / (SL_Pips * PipValue)."""
        # 1% of $10,000 = $100. With 50 pip SL and $10/pip: 100 / 500 = 0.20
        lot = calculate_lot_size(10000.0, 50.0, eurusd_info, risk_config)
        assert lot == pytest.approx(0.20, abs=0.01)

    def test_lot_with_reduced_equity(self, eurusd_info, risk_config):
        """$8,000 equity with same SL → smaller lot."""
        # 1% of $8,000 = $80. With 50 pip SL: 80 / 500 = 0.16
        lot = calculate_lot_size(8000.0, 50.0, eurusd_info, risk_config)
        assert lot == pytest.approx(0.16, abs=0.01)


# ═══════════════════════════════════════════════════════════════════════════════
# Logger: Account Health & Portfolio Status
# ═══════════════════════════════════════════════════════════════════════════════

class TestHealthLogging:

    def test_log_account_health_calls(self):
        """log_account_health should emit a structured log."""
        from logger import log_account_health
        # Should not raise — just verify callable
        log_account_health(
            equity=10500.0,
            margin_level=1200.0,
            daily_pnl_pct=1.5,
            daily_pnl_usd=150.0,
            balance=10000.0,
            unrealized_pnl=500.0,
        )

    def test_log_portfolio_status_calls(self):
        """log_portfolio_status should emit a structured log."""
        from logger import log_portfolio_status
        log_portfolio_status(
            active_trades=2,
            max_trades=3,
            symbols_scanning=6,
            daily_target_hit=False,
            emergency_halted=False,
        )

    def test_log_portfolio_status_with_flags(self):
        """log_portfolio_status with target hit should include flag."""
        from logger import log_portfolio_status
        log_portfolio_status(
            active_trades=0,
            max_trades=3,
            symbols_scanning=6,
            daily_target_hit=True,
            emergency_halted=False,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# StateManager Portfolio Guards (Integration)
# ═══════════════════════════════════════════════════════════════════════════════

class TestStateManagerPortfolioGuards:
    """Test StateManager's portfolio-level pre-flight checks."""

    @pytest.fixture
    def config(self):
        return TradingConfig(
            symbols=["EURUSD", "GBPUSD"],
        )

    @pytest.fixture
    def mock_execution_deps(self):
        """Mock all execution engine dependencies."""
        with patch("state_machine.get_account_info") as mock_info, \
             patch("state_machine.get_account_equity") as mock_equity, \
             patch("state_machine.get_daily_pnl") as mock_pnl, \
             patch("state_machine.get_open_positions") as mock_pos, \
             patch("state_machine.close_all_positions") as mock_close, \
             patch("state_machine.cancel_pending_orders") as mock_cancel, \
             patch("state_machine.get_margin_level") as mock_margin:

            mock_equity.return_value = 10000.0
            mock_pnl.return_value = 0.0
            mock_pos.return_value = []
            mock_close.return_value = 0
            mock_cancel.return_value = 0
            mock_margin.return_value = 1500.0

            health = SimpleNamespace(
                equity=10000.0,
                balance=10000.0,
                margin_level=1500.0,
                free_margin=9000.0,
                margin_used=1000.0,
                profit=0.0,
            )
            mock_info.return_value = health

            yield {
                "info": mock_info,
                "equity": mock_equity,
                "pnl": mock_pnl,
                "positions": mock_pos,
                "close": mock_close,
                "cancel": mock_cancel,
                "margin": mock_margin,
                "health": health,
            }

    def test_daily_target_stops_new_trades(self, config, mock_execution_deps):
        """When daily PnL >= 2%, new trades should be blocked."""
        from state_machine import StateManager

        mocks = mock_execution_deps
        mocks["pnl"].return_value = 250.0  # 2.5% of $10,000

        mgr = StateManager(config)
        mgr.starting_equity = 10000.0

        results = mgr.evaluate_all()

        assert mgr.daily_target_hit is True
        for sym in config.symbols:
            assert results[sym] == "DAILY_TARGET_REACHED"

    def test_emergency_drawdown_closes_all(self, config, mock_execution_deps):
        """When drawdown >= 5%, emergency close should trigger."""
        from state_machine import StateManager

        mocks = mock_execution_deps
        # Simulate 6% drawdown
        mocks["health"].equity = 9400.0
        mocks["info"].return_value = mocks["health"]

        mgr = StateManager(config)
        mgr.starting_equity = 10000.0

        results = mgr.evaluate_all()

        assert mgr.emergency_triggered is True
        for sym in config.symbols:
            assert results[sym] == "EMERGENCY_CLOSE"

    def test_max_trades_blocks_new_entries(self, config, mock_execution_deps):
        """When at max positions, new entries should be blocked."""
        from state_machine import StateManager

        mocks = mock_execution_deps
        # Simulate 3 open positions (max = 3)
        mocks["positions"].return_value = [
            SimpleNamespace(magic=config.execution.magic_number),
            SimpleNamespace(magic=config.execution.magic_number),
            SimpleNamespace(magic=config.execution.magic_number),
        ]

        mgr = StateManager(config)
        mgr.starting_equity = 10000.0

        results = mgr.evaluate_all()

        for sym in config.symbols:
            assert "MAX_TRADES_REACHED" in results[sym]

    def test_low_margin_blocks_new_trades(self, config, mock_execution_deps):
        """When margin level < 500%, new trades should be blocked."""
        from state_machine import StateManager

        mocks = mock_execution_deps
        mocks["health"].margin_level = 300.0
        mocks["info"].return_value = mocks["health"]

        mgr = StateManager(config)
        mgr.starting_equity = 10000.0

        results = mgr.evaluate_all()

        for sym in config.symbols:
            assert results[sym] == "NEW_TRADES_BLOCKED"

    def test_normal_conditions_allow_evaluation(self, config, mock_execution_deps):
        """Normal conditions should allow per-symbol evaluation."""
        from state_machine import StateManager

        mgr = StateManager(config)
        mgr.starting_equity = 10000.0

        # This will proceed to per-symbol evaluation (which may fail on data)
        # but importantly it won't return portfolio-level blocks
        results = mgr.evaluate_all()

        for sym in config.symbols:
            assert results[sym] not in (
                "DAILY_TARGET_REACHED",
                "EMERGENCY_CLOSE",
                "EMERGENCY_HALTED",
                "NEW_TRADES_BLOCKED",
            )


# ═══════════════════════════════════════════════════════════════════════════════
# Symbol State Isolation Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSymbolStateIsolation:
    """Ensure each symbol maintains independent state."""

    def test_states_are_independent(self):
        """Each symbol should have its own SymbolState instance."""
        from state_machine import StateManager

        config = TradingConfig(symbols=["EURUSD", "GBPUSD", "USDJPY"])
        mgr = StateManager(config)

        assert len(mgr.states) == 3
        assert mgr.states["EURUSD"] is not mgr.states["GBPUSD"]
        assert mgr.states["GBPUSD"] is not mgr.states["USDJPY"]

    def test_state_transition_isolated(self):
        """Transitioning one symbol should not affect others."""
        from state_machine import SymbolState

        eu = SymbolState(symbol="EURUSD")
        gb = SymbolState(symbol="GBPUSD")

        eu.transition(EAState.ZONE_ALERT, "Test zone")

        assert eu.state == EAState.ZONE_ALERT
        assert gb.state == EAState.STANDBY  # unchanged

    def test_trend_stored_per_symbol(self):
        """Each symbol tracks its own D1 trend."""
        from state_machine import SymbolState

        eu = SymbolState(symbol="EURUSD")
        gb = SymbolState(symbol="GBPUSD")

        eu.trend = Direction.UPTREND
        gb.trend = Direction.DOWNTREND

        assert eu.trend == Direction.UPTREND
        assert gb.trend == Direction.DOWNTREND
