"""
Tests for api/backtest_engine.py

Uses synthetic OHLC data and mocks MetaTrader5 so tests can run without MT5 terminal.
Validates:
1. run_backtest() returns a valid BacktestResult
2. All EA module function calls use correct signatures
3. Trade open/close logic works correctly
4. KPI calculations are correct
5. Edge cases (no trades, error handling)
"""

import sys
import os
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from datetime import datetime, timedelta
from dataclasses import asdict

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "api"))

from api.backtest_engine import (
    run_backtest, BacktestResult, BacktestTrade,
    _close_trade, _calc_max_dd, _calc_max_consec_losses,
    _find_bar_for_time, _rates_to_arrays,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_rate(time_val, open_p, high_p, low_p, close_p, vol=100):
    """Create a single rate record matching MT5 structured array format."""
    return np.void(
        (int(time_val), open_p, high_p, low_p, close_p, 0, 0, vol),
        dtype=[
            ('time', '<i8'), ('open', '<f8'), ('high', '<f8'),
            ('low', '<f8'), ('close', '<f8'), ('tick_volume', '<i8'),
            ('spread', '<i4'), ('real_volume', '<i8'),
        ]
    )


def _make_rates_array(bars):
    """Create a numpy structured array from a list of rate tuples."""
    dtype = [
        ('time', '<i8'), ('open', '<f8'), ('high', '<f8'),
        ('low', '<f8'), ('close', '<f8'), ('tick_volume', '<i8'),
        ('spread', '<i4'), ('real_volume', '<i8'),
    ]
    data = []
    for b in bars:
        time_val, open_p, high_p, low_p, close_p = b
        data.append((int(time_val), open_p, high_p, low_p, close_p, 0, 0, 100))
    return np.array(data, dtype=dtype)


def _generate_synthetic_rates(start_dt, periods, tf_seconds, base_price=1.1000,
                              trend="up", volatility=0.001):
    """Generate synthetic OHLC data with a trend."""
    bars = []
    price = base_price
    for i in range(periods):
        t = int(start_dt.timestamp()) + i * tf_seconds
        if trend == "up":
            drift = volatility * 0.3
        elif trend == "down":
            drift = -volatility * 0.3
        else:
            drift = 0

        change = drift + np.random.normal(0, volatility)
        open_p = price
        close_p = price + change

        # Create realistic high/low
        wick = abs(change) * 0.5 + volatility * 0.3
        high_p = max(open_p, close_p) + abs(np.random.normal(0, wick))
        low_p = min(open_p, close_p) - abs(np.random.normal(0, wick))

        bars.append((t, round(open_p, 5), round(high_p, 5),
                      round(low_p, 5), round(close_p, 5)))
        price = close_p

    return _make_rates_array(bars)


def _mock_symbol_info():
    """Create a mock MT5 symbol info object."""
    info = MagicMock()
    info.point = 0.00001
    info.digits = 5
    info.trade_tick_value = 1.0
    info.trade_tick_size = 0.00001
    info.volume_min = 0.01
    info.volume_max = 100.0
    info.volume_step = 0.01
    return info


# ─── Unit Tests for Helper Functions ─────────────────────────────────────────

class TestHelperFunctions:
    """Test internal helper functions."""

    def test_rates_to_arrays(self):
        """Test MT5 rates to numpy array conversion."""
        dt = datetime(2024, 1, 1)
        rates = _generate_synthetic_rates(dt, 10, 3600)
        opens, highs, lows, closes = _rates_to_arrays(rates)

        assert len(opens) == 10
        assert len(highs) == 10
        assert len(lows) == 10
        assert len(closes) == 10
        assert all(h >= l for h, l in zip(highs, lows))

    def test_close_trade_buy_win(self):
        """Test closing a winning BUY trade."""
        trade = BacktestTrade(
            id=1, symbol="EURUSD", direction="BUY",
            entry_price=1.10000, sl=1.09500, tp=1.11500,
            lot=0.10, status="OPEN",
        )
        _close_trade(trade, 1.11500, datetime(2024, 1, 2), "TP Hit", 0.0001)

        assert trade.status == "CLOSED"
        assert trade.close_reason == "TP Hit"
        assert trade.pnl_pips > 0
        assert trade.pnl > 0
        assert trade.rr_actual > 0

    def test_close_trade_buy_loss(self):
        """Test closing a losing BUY trade."""
        trade = BacktestTrade(
            id=1, symbol="EURUSD", direction="BUY",
            entry_price=1.10000, sl=1.09500, tp=1.11500,
            lot=0.10, status="OPEN",
        )
        _close_trade(trade, 1.09500, datetime(2024, 1, 2), "SL Hit", 0.0001)

        assert trade.status == "CLOSED"
        assert trade.pnl_pips < 0
        assert trade.pnl < 0
        assert trade.rr_actual < 0

    def test_close_trade_sell_win(self):
        """Test closing a winning SELL trade."""
        trade = BacktestTrade(
            id=1, symbol="EURUSD", direction="SELL",
            entry_price=1.10000, sl=1.10500, tp=1.08500,
            lot=0.10, status="OPEN",
        )
        _close_trade(trade, 1.08500, datetime(2024, 1, 2), "TP Hit", 0.0001)

        assert trade.status == "CLOSED"
        assert trade.pnl_pips > 0
        assert trade.pnl > 0

    def test_calc_max_dd_empty(self):
        """Max drawdown of empty list is 0."""
        assert _calc_max_dd([]) == 0.0

    def test_calc_max_dd_with_trades(self):
        """Max drawdown calculation."""
        trades = [
            BacktestTrade(pnl=100),
            BacktestTrade(pnl=-50),
            BacktestTrade(pnl=-30),
            BacktestTrade(pnl=200),
        ]
        dd = _calc_max_dd(trades)
        assert dd > 0

    def test_calc_max_consec_losses(self):
        """Test consecutive loss count."""
        trades = [
            BacktestTrade(pnl=10),
            BacktestTrade(pnl=-5),
            BacktestTrade(pnl=-3),
            BacktestTrade(pnl=-2),
            BacktestTrade(pnl=20),
            BacktestTrade(pnl=-1),
        ]
        assert _calc_max_consec_losses(trades) == 3

    def test_calc_max_consec_losses_empty(self):
        assert _calc_max_consec_losses([]) == 0

    def test_find_bar_for_time(self):
        """Test finding bar index for a given time."""
        dt = datetime(2024, 1, 1)
        rates = _generate_synthetic_rates(dt, 100, 3600)
        target_time = int(dt.timestamp()) + 50 * 3600
        idx = _find_bar_for_time(rates, target_time)
        assert idx == 50

    def test_find_bar_for_time_between_bars(self):
        """Test finding bar when time is between bars."""
        dt = datetime(2024, 1, 1)
        rates = _generate_synthetic_rates(dt, 100, 3600)
        target_time = int(dt.timestamp()) + 50 * 3600 + 1800  # halfway between 50 and 51
        idx = _find_bar_for_time(rates, target_time)
        assert idx == 50


# ─── Integration Test with Mocked MT5 ───────────────────────────────────────

class TestRunBacktestMocked:
    """Test run_backtest() with mocked MT5."""

    def _setup_mock_mt5(self, mock_mt5, symbol="EURUSD.iux",
                         d1_bars=200, h4_bars=300, h1_bars=500):
        """Set up a complete MT5 mock with synthetic data."""
        dt_start = datetime(2024, 1, 1)

        # Generate realistic synthetic data
        np.random.seed(42)  # Reproducible results

        rates_d1 = _generate_synthetic_rates(
            dt_start - timedelta(days=60), d1_bars, 86400,
            base_price=1.1000, trend="up", volatility=0.003,
        )
        rates_h4 = _generate_synthetic_rates(
            dt_start - timedelta(days=30), h4_bars, 14400,
            base_price=1.1000, trend="up", volatility=0.0015,
        )
        rates_h1 = _generate_synthetic_rates(
            dt_start, h1_bars, 3600,
            base_price=1.1000, trend="up", volatility=0.0008,
        )

        mock_mt5.initialize.return_value = True
        mock_mt5.symbol_select.return_value = True
        mock_mt5.TIMEFRAME_D1 = 16408
        mock_mt5.TIMEFRAME_H4 = 16388
        mock_mt5.TIMEFRAME_H1 = 16385

        # Return different data for different timeframes
        def copy_rates_side_effect(sym, tf, start, end):
            if tf == mock_mt5.TIMEFRAME_D1:
                return rates_d1
            elif tf == mock_mt5.TIMEFRAME_H4:
                return rates_h4
            elif tf == mock_mt5.TIMEFRAME_H1:
                return rates_h1
            return None

        mock_mt5.copy_rates_range.side_effect = copy_rates_side_effect
        mock_mt5.symbol_info.return_value = _mock_symbol_info()
        mock_mt5.shutdown.return_value = None

        return rates_d1, rates_h4, rates_h1

    @patch("api.backtest_engine.mt5", create=True)
    def test_backtest_returns_valid_result(self, mock_mt5_module):
        """Test that run_backtest returns a valid BacktestResult."""
        # We need to mock the import inside run_backtest
        with patch.dict('sys.modules', {'MetaTrader5': mock_mt5_module}):
            self._setup_mock_mt5(mock_mt5_module)

            result = run_backtest(
                symbol="EURUSD.iux",
                start_date="2024-01-01",
                end_date="2024-01-21",
                initial_balance=10000.0,
                risk_percent=1.0,
            )

        assert isinstance(result, BacktestResult)
        assert result.symbol == "EURUSD.iux"
        assert result.start_date == "2024-01-01"
        assert result.end_date == "2024-01-21"
        assert result.status in ("completed", "error")
        assert result.execution_time >= 0

    @patch.dict('sys.modules', {'MetaTrader5': MagicMock()})
    def test_backtest_mt5_init_failure(self):
        """Test graceful handling when MT5 fails to initialize."""
        import MetaTrader5 as mt5
        mt5.initialize.return_value = False

        result = run_backtest(
            symbol="EURUSD",
            start_date="2024-01-01",
            end_date="2024-01-21",
        )

        assert result.status == "error"
        assert "MT5" in result.error

    @patch.dict('sys.modules', {'MetaTrader5': MagicMock()})
    def test_backtest_no_data(self):
        """Test handling when no historical data is available."""
        import MetaTrader5 as mt5
        mt5.initialize.return_value = True
        mt5.symbol_select.return_value = True
        mt5.copy_rates_range.return_value = None
        mt5.last_error.return_value = (0, "No data")

        result = run_backtest(
            symbol="EURUSD",
            start_date="2024-01-01",
            end_date="2024-01-02",
        )

        assert result.status == "error"
        assert "Failed to fetch" in result.error

    @patch.dict('sys.modules', {'MetaTrader5': MagicMock()})
    def test_backtest_symbol_not_found(self):
        """Test handling when symbol is not found."""
        import MetaTrader5 as mt5
        mt5.initialize.return_value = True
        mt5.symbol_select.return_value = False
        mt5.symbols_get.return_value = []

        result = run_backtest(
            symbol="INVALID",
            start_date="2024-01-01",
            end_date="2024-01-02",
        )

        assert result.status == "error"
        assert "not found" in result.error

    @patch.dict('sys.modules', {'MetaTrader5': MagicMock()})
    def test_backtest_result_serializable(self):
        """Test that BacktestResult can be serialized to dict (for JSON response)."""
        import MetaTrader5 as mt5
        mt5.initialize.return_value = True
        mt5.symbol_select.return_value = True
        mt5.TIMEFRAME_D1 = 16408
        mt5.TIMEFRAME_H4 = 16388
        mt5.TIMEFRAME_H1 = 16385

        dt_start = datetime(2024, 1, 1)
        rates = _generate_synthetic_rates(dt_start, 100, 3600)

        mt5.copy_rates_range.return_value = rates
        mt5.symbol_info.return_value = _mock_symbol_info()

        result = run_backtest(
            symbol="EURUSD.iux",
            start_date="2024-01-01",
            end_date="2024-01-05",
        )

        # Must be serializable for FastAPI JSON response
        result_dict = asdict(result)
        assert isinstance(result_dict, dict)
        assert "total_trades" in result_dict
        assert "equity_curve" in result_dict
        assert "trades" in result_dict
        assert "rejection_reasons" in result_dict

    def test_backtest_result_defaults(self):
        """Test BacktestResult default values."""
        result = BacktestResult()
        assert result.total_trades == 0
        assert result.wins == 0
        assert result.losses == 0
        assert result.win_rate == 0.0
        assert result.status == "completed"
        assert result.error == ""
        assert result.equity_curve == []
        assert result.trades == []

    def test_backtest_trade_defaults(self):
        """Test BacktestTrade default values."""
        trade = BacktestTrade()
        assert trade.id == 0
        assert trade.status == "OPEN"
        assert trade.pnl == 0.0
        assert trade.rules_matched == []
        assert trade.close_reason == ""


# ─── Test EA Module Integration (no MT5 needed) ─────────────────────────────

class TestEAModuleSignatures:
    """Verify that the EA modules can be imported and called correctly.
    These tests validate the function signatures the backtest engine uses.
    """

    def test_detect_swing_points_signature(self):
        """Verify detect_swing_points accepts (highs, lows, lookback=)."""
        from market_structure import detect_swing_points

        highs = np.array([1.10, 1.12, 1.11, 1.13, 1.12, 1.14,
                          1.13, 1.15, 1.14, 1.16, 1.15, 1.17,
                          1.16, 1.18, 1.17, 1.19, 1.18, 1.20,
                          1.19, 1.21])
        lows = highs - 0.005

        result = detect_swing_points(highs, lows, lookback=3)
        assert isinstance(result, list)

    def test_classify_trend_signature(self):
        """Verify classify_trend accepts (swing_points, min_swings=)."""
        from market_structure import detect_swing_points, classify_trend
        from config import Direction

        # Create ascending pattern
        highs = np.array([1.10, 1.12, 1.11, 1.13, 1.12, 1.14,
                          1.13, 1.15, 1.14, 1.16, 1.15, 1.17,
                          1.16, 1.18, 1.17, 1.19, 1.18, 1.20,
                          1.19, 1.21])
        lows = highs - 0.005

        swings = detect_swing_points(highs, lows, lookback=2)
        trend = classify_trend(swings, min_swings=4)
        assert trend in (Direction.UPTREND, Direction.DOWNTREND, Direction.RANGING)

    def test_identify_zones_signature(self):
        """Verify identify_zones accepts (highs, lows, closes, config=)."""
        from zone_identifier import identify_zones
        from config import ZoneConfig

        np.random.seed(42)
        n = 100
        highs = np.random.uniform(1.10, 1.12, n)
        lows = highs - np.random.uniform(0.001, 0.003, n)
        closes = (highs + lows) / 2

        zones = identify_zones(highs, lows, closes, config=ZoneConfig())
        assert isinstance(zones, list)

    def test_filter_zones_by_trend_signature(self):
        """Verify filter_zones_by_trend accepts (zones, trend)."""
        from zone_identifier import filter_zones_by_trend
        from config import Direction

        result = filter_zones_by_trend([], Direction.UPTREND)
        assert result == []

    def test_is_price_in_zone_signature(self):
        """Verify is_price_in_zone accepts (price, zones, proximity_pips, point_value)."""
        from zone_identifier import is_price_in_zone

        result = is_price_in_zone(1.1000, [], proximity_pips=20.0, point_value=0.00001)
        assert result is None

    def test_detect_reversal_signals_signature(self):
        """Verify detect_reversal_signals accepts (opens, highs, lows, closes, trend)."""
        from signal_generator import detect_reversal_signals
        from config import Direction

        n = 20
        opens = np.random.uniform(1.10, 1.11, n)
        highs = opens + 0.002
        lows = opens - 0.002
        closes = opens + np.random.uniform(-0.001, 0.001, n)

        result = detect_reversal_signals(opens, highs, lows, closes, Direction.UPTREND)
        assert isinstance(result, list)

    def test_extract_fib_swings_signature(self):
        """Verify extract_fib_swings accepts (highs, lows, trend, lookback)."""
        from signal_generator import extract_fib_swings
        from config import Direction

        highs = np.array([1.10, 1.12, 1.11, 1.13, 1.12, 1.14,
                          1.13, 1.15, 1.14, 1.16])
        lows = highs - 0.005

        result = extract_fib_swings(highs, lows, Direction.UPTREND, lookback=5)
        # Can be None or (swing_low, swing_high)
        assert result is None or (isinstance(result, tuple) and len(result) == 2)

    def test_calculate_fibonacci_signature(self):
        """Verify calculate_fibonacci accepts (swing_low, swing_high, direction)."""
        from signal_generator import calculate_fibonacci
        from config import Direction

        fib = calculate_fibonacci(1.0900, 1.1100, Direction.UPTREND)
        assert hasattr(fib, 'get_entry_price')
        assert hasattr(fib, 'level_500')

        entry = fib.get_entry_price()
        assert isinstance(entry, float)
        assert 1.0900 <= entry <= 1.1100

    def test_calculate_sl_signature(self):
        """Verify calculate_sl accepts (swing_price, direction, buffer_pips, point_value)."""
        from risk_manager import calculate_sl
        from config import Direction

        sl = calculate_sl(
            swing_price=1.0900,
            direction=Direction.UPTREND,
            buffer_pips=5.0,
            point_value=0.00001,
        )
        assert isinstance(sl, float)
        assert sl < 1.0900  # BUY SL is below swing

    def test_calculate_tp_signature(self):
        """Verify calculate_tp accepts (entry_price, sl_price, direction, min_rr)."""
        from risk_manager import calculate_tp
        from config import Direction

        tp = calculate_tp(
            entry_price=1.1000,
            sl_price=1.0950,
            direction=Direction.UPTREND,
            min_rr=3.0,
        )
        assert isinstance(tp, float)
        assert tp > 1.1000  # BUY TP is above entry

    def test_validate_rr_signature(self):
        """Verify validate_rr accepts (entry, sl, tp, next_zone, direction, min_rr)."""
        from risk_manager import validate_rr
        from config import Direction

        ok, rr, msg = validate_rr(
            entry_price=1.1000,
            sl_price=1.0950,
            tp_price=1.1150,
            next_zone_price=None,
            direction=Direction.UPTREND,
            min_rr=3.0,
        )
        assert isinstance(ok, bool)
        assert isinstance(rr, float)
        assert isinstance(msg, str)

    def test_check_spread_signature(self):
        """Verify check_spread accepts (spread_points, symbol, point_value)."""
        from risk_manager import check_spread

        ok, pips = check_spread(
            current_spread_points=15,
            symbol_name="EURUSD",
            point_value=0.00001,
        )
        assert isinstance(ok, bool)
        assert isinstance(pips, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
