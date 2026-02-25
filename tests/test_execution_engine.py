"""
Tests for Execution Engine — Exponential Backoff, Retry Logic, and Position Modification.
Uses unittest.mock to fully mock MT5 API for offline testing.
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from types import SimpleNamespace

from config import Direction, ExecutionConfig


# ─── Mock MT5 Module ─────────────────────────────────────────────────────────

def _make_order_result(retcode, order=0, comment=""):
    """Create a mock MT5 OrderSendResult."""
    result = SimpleNamespace()
    result.retcode = retcode
    result.order = order
    result.comment = comment
    return result


@pytest.fixture
def mock_mt5():
    """Patch the mt5 module inside execution_engine."""
    with patch("execution_engine.mt5") as mocked:
        # Set standard MT5 constants
        mocked.ORDER_TYPE_BUY_LIMIT = 2
        mocked.ORDER_TYPE_SELL_LIMIT = 3
        mocked.TRADE_ACTION_PENDING = 5
        mocked.TRADE_ACTION_REMOVE = 6
        mocked.TRADE_ACTION_SLTP = 6
        mocked.ORDER_TIME_SPECIFIED = 1
        mocked.ORDER_FILLING_IOC = 2
        mocked.TRADE_RETCODE_DONE = 10009

        yield mocked


@pytest.fixture
def exec_config():
    return ExecutionConfig(max_retries=3, slippage_points=10, magic_number=123456)


# ─── Order Placement with Exponential Backoff ────────────────────────────────

class TestPlaceLimitOrderRetry:
    """Test retry logic with Exponential Backoff."""

    def test_success_on_first_attempt(self, mock_mt5, exec_config):
        """Order succeeds on first try → no backoff needed."""
        from execution_engine import place_limit_order, OrderStatus

        mock_mt5.order_send.return_value = _make_order_result(10009, order=12345)

        result = place_limit_order(
            "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1, exec_config,
        )

        assert result.status == OrderStatus.SUCCESS
        assert result.ticket == 12345
        assert mock_mt5.order_send.call_count == 1

    @patch("execution_engine._time")
    def test_success_on_second_attempt_after_requote(self, mock_time, mock_mt5, exec_config):
        """Requote on 1st attempt → succeeds on 2nd with backoff."""
        from execution_engine import place_limit_order, OrderStatus

        mock_mt5.order_send.side_effect = [
            _make_order_result(10004, comment="Requote"),  # retry
            _make_order_result(10009, order=99999),         # success
        ]

        result = place_limit_order(
            "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1, exec_config,
        )

        assert result.status == OrderStatus.SUCCESS
        assert result.ticket == 99999
        assert mock_mt5.order_send.call_count == 2
        mock_time.sleep.assert_called_once_with(1)  # 2^0 = 1 second

    @patch("execution_engine._time")
    def test_all_retries_exhausted(self, mock_time, mock_mt5, exec_config):
        """All 3 retries fail with retryable errors → FAILED."""
        from execution_engine import place_limit_order, OrderStatus

        mock_mt5.order_send.side_effect = [
            _make_order_result(10031, comment="Connection lost"),
            _make_order_result(10031, comment="Connection lost"),
            _make_order_result(10031, comment="Connection lost"),
        ]

        result = place_limit_order(
            "EURUSD", Direction.DOWNTREND, 1.10000, 1.10500, 1.08500, 0.1, exec_config,
        )

        assert result.status == OrderStatus.FAILED
        assert mock_mt5.order_send.call_count == 3
        assert result.retcode == 10031
        # Backoff: sleep(1), sleep(2)
        assert mock_time.sleep.call_count == 2

    @patch("execution_engine._time")
    def test_exponential_backoff_timing(self, mock_time, mock_mt5, exec_config):
        """Verify backoff waits: 1s, 2s (for 3 retries)."""
        from execution_engine import place_limit_order

        mock_mt5.order_send.side_effect = [
            _make_order_result(10004, comment="Requote"),
            _make_order_result(10024, comment="Too frequent"),
            _make_order_result(10009, order=55555),
        ]

        place_limit_order(
            "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1, exec_config,
        )

        calls = mock_time.sleep.call_args_list
        assert calls[0][0][0] == 1   # 2^0 = 1
        assert calls[1][0][0] == 2   # 2^1 = 2

    def test_non_retryable_error_aborts_immediately(self, mock_mt5, exec_config):
        """Non-retryable error (e.g. invalid volume) → abort without retry."""
        from execution_engine import place_limit_order, OrderStatus

        # 10030 = TRADE_RETCODE_INVALID (not in RETRYABLE_RETCODES)
        mock_mt5.order_send.return_value = _make_order_result(10030, comment="Invalid volume")

        result = place_limit_order(
            "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1, exec_config,
        )

        assert result.status == OrderStatus.FAILED
        assert mock_mt5.order_send.call_count == 1  # no retry!
        assert result.retcode == 10030

    @patch("execution_engine._time")
    def test_order_send_returns_none(self, mock_time, mock_mt5, exec_config):
        """order_send returns None → retry with backoff."""
        from execution_engine import place_limit_order, OrderStatus

        mock_mt5.order_send.side_effect = [None, None, None]

        result = place_limit_order(
            "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1, exec_config,
        )

        assert result.status == OrderStatus.FAILED
        assert mock_mt5.order_send.call_count == 3

    def test_mt5_not_available(self):
        """MT5 module is None → immediate FAILED."""
        with patch("execution_engine.mt5", None):
            from execution_engine import place_limit_order, OrderStatus

            result = place_limit_order(
                "EURUSD", Direction.UPTREND, 1.10000, 1.09500, 1.11500, 0.1,
            )
            assert result.status == OrderStatus.FAILED


# ─── Position Modification (Break Even) ──────────────────────────────────────

class TestModifyPositionSL:
    """Test SL modification for Break Even."""

    @patch("execution_engine._time")
    def test_modify_sl_success(self, mock_time, mock_mt5, exec_config):
        """SL modify succeeds on first try."""
        from execution_engine import modify_position_sl, OrderStatus

        mock_mt5.order_send.return_value = _make_order_result(10009)

        result = modify_position_sl(
            ticket=12345, new_sl=1.10010, symbol="EURUSD",
            current_tp=1.11500, config=exec_config,
        )

        assert result.status == OrderStatus.SUCCESS

    @patch("execution_engine._time")
    def test_modify_sl_retry_on_connection_error(self, mock_time, mock_mt5, exec_config):
        """Connection error → retries → succeeds."""
        from execution_engine import modify_position_sl, OrderStatus

        mock_mt5.order_send.side_effect = [
            _make_order_result(10031, comment="Connection"),
            _make_order_result(10009),
        ]

        result = modify_position_sl(
            ticket=12345, new_sl=1.10010, symbol="EURUSD",
            current_tp=1.11500, config=exec_config,
        )

        assert result.status == OrderStatus.SUCCESS
        assert mock_mt5.order_send.call_count == 2

    @patch("execution_engine._time")
    def test_modify_sl_non_retryable(self, mock_time, mock_mt5, exec_config):
        """Non-retryable error → immediate failure."""
        from execution_engine import modify_position_sl, OrderStatus

        mock_mt5.order_send.return_value = _make_order_result(10016, comment="Invalid stops")

        result = modify_position_sl(
            ticket=12345, new_sl=1.10010, symbol="EURUSD",
            current_tp=1.11500, config=exec_config,
        )

        assert result.status == OrderStatus.FAILED
        assert mock_mt5.order_send.call_count == 1


# ─── Spread Edge Cases ──────────────────────────────────────────────────────

class TestSpreadEdgeCases:
    """Test that spread check rejects abnormally wide spreads."""

    def test_extremely_wide_spread_rejected(self):
        """Spread 10 pips on EURUSD (max 2.0) → rejected."""
        from risk_manager import check_spread

        ok, spread = check_spread(
            current_spread_points=100,   # 100 × 0.00001 = 10 pips
            symbol_name="EURUSD",
            point_value=0.00001,
            max_spread_pips={"EURUSD": 2.0},
        )
        assert ok is False
        assert spread == 10.0

    def test_spread_exactly_at_limit(self):
        """Spread exactly at 2.0 pips → accepted."""
        from risk_manager import check_spread

        ok, spread = check_spread(
            current_spread_points=20,
            symbol_name="EURUSD",
            point_value=0.00001,
            max_spread_pips={"EURUSD": 2.0},
        )
        assert ok is True
        assert abs(spread - 2.0) < 0.001

    def test_normal_spread_accepted(self):
        """Spread 1.2 pips → accepted."""
        from risk_manager import check_spread

        ok, spread = check_spread(
            current_spread_points=12,
            symbol_name="EURUSD",
            point_value=0.00001,
            max_spread_pips={"EURUSD": 2.0},
        )
        assert ok is True

    def test_unknown_symbol_uses_default(self):
        """Unknown symbol uses default max spread of 3.0 pips."""
        from risk_manager import check_spread

        ok, spread = check_spread(
            current_spread_points=25,
            symbol_name="XAUUSD",
            point_value=0.00001,
        )
        assert ok is True  # 2.5 < 3.0 default

    def test_zero_spread(self):
        """Spread = 0 → accepted."""
        from risk_manager import check_spread

        ok, spread = check_spread(
            current_spread_points=0,
            symbol_name="EURUSD",
            point_value=0.00001,
        )
        assert ok is True
        assert spread == 0.0
