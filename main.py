"""
Main Entry Point — Top-Down Pullback & Retest EA Orchestrator.
Initializes MT5, runs the main evaluation loop, and handles graceful shutdown.
"""

import signal
import sys
import time
from datetime import datetime, timezone

from config import TradingConfig, DEFAULT_CONFIG
from logger import log_system, setup_logger, log_account_health, log_portfolio_status
from execution_engine import (
    initialize_mt5, shutdown_mt5, cancel_pending_orders, get_account_equity,
    get_account_info, get_daily_pnl,
)
from state_machine import StateManager


# ─── Globals ─────────────────────────────────────────────────────────────────

_running = True


def _signal_handler(signum, frame):
    """Handle Ctrl+C for graceful shutdown."""
    global _running
    _running = False
    log_system("⚠️  Shutdown signal received, closing gracefully...")


# ─── Main Loop ───────────────────────────────────────────────────────────────

def run_ea(config: TradingConfig = None):
    """
    Main EA function.

    1. Initialize MT5 connection
    2. Set up state manager for all symbols
    3. Run evaluation loop every N seconds
    4. Graceful shutdown on Ctrl+C
    """
    global _running

    if config is None:
        config = DEFAULT_CONFIG

    # Setup
    logger = setup_logger()
    log_system("=" * 60)
    log_system("🚀 Top-Down Pullback & Retest EA Starting")
    log_system(f"   Symbols: {', '.join(config.symbols)}")
    log_system(f"   Risk Mode: {config.risk.mode.value}")
    log_system(f"   Risk Per Trade: {config.risk.risk_percent}% / ${config.risk.fixed_risk_usd}")
    log_system(f"   Min RR: 1:{config.risk.min_rr_ratio}")
    log_system(f"   Max Daily Loss: {config.risk.max_daily_loss_percent}%")
    log_system(f"   Daily Profit Target: +{config.risk.daily_profit_target_pct}%")
    log_system(f"   Max Equity Drawdown: {config.risk.max_equity_drawdown_pct}%")
    log_system(f"   Min Margin Level: {config.account_safety.min_margin_level_pct}%")
    log_system(f"   Max Open Trades: {config.account_safety.max_open_trades_total}")
    log_system(f"   Trading Hours: {config.time_filter.start_hour:02d}:00 - "
               f"{config.time_filter.end_hour:02d}:00 (GMT+{config.time_filter.gmt_offset})")
    log_system(f"   News Filter: {'ON' if config.news.enabled else 'OFF'}")
    log_system(f"   Loop Interval: {config.loop_interval_seconds}s")
    log_system("=" * 60)

    # Initialize MT5
    if not initialize_mt5():
        log_system("❌ Cannot connect to MetaTrader 5. Exiting.", level=50)
        sys.exit(1)

    # Show account info
    equity = get_account_equity()
    log_system(f"💰 Account Equity: ${equity:.2f}")

    # Setup state manager
    state_mgr = StateManager(config)
    state_mgr.initialize()

    # Register shutdown handler
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    log_system("✅ EA initialized and running. Press Ctrl+C to stop.")

    # ── Main Loop ──
    tick_count = 0
    while _running:
        try:
            tick_count += 1
            now = datetime.now(timezone.utc)

            # Evaluate all symbols
            results = state_mgr.evaluate_all()

            # Periodic status log (every 5 ticks)
            if tick_count % 5 == 0:
                _log_status(state_mgr, results, now)

            # Sleep until next tick
            time.sleep(config.loop_interval_seconds)

        except KeyboardInterrupt:
            _running = False
        except Exception as e:
            log_system(f"❌ Unexpected error in main loop: {e}", level=40)
            log_system(f"   Continuing after error...", level=40)
            time.sleep(5)  # brief pause before retry

    # ── Graceful Shutdown ──
    _shutdown(config)


def _log_status(state_mgr: StateManager, results: dict, now: datetime):
    """Log periodic status summary with account health dashboard."""
    log_system("-" * 40)
    log_system(f"📊 Status @ {now.strftime('%Y-%m-%d %H:%M:%S')} UTC")

    # ── Account Health Dashboard ──
    health = get_account_info()
    magic = state_mgr.config.execution.magic_number
    daily_pnl_usd = get_daily_pnl(magic)
    daily_pnl_pct = 0.0
    if state_mgr.starting_equity > 0:
        daily_pnl_pct = (daily_pnl_usd / state_mgr.starting_equity) * 100.0

    log_account_health(
        equity=health.equity,
        margin_level=health.margin_level,
        daily_pnl_pct=daily_pnl_pct,
        daily_pnl_usd=daily_pnl_usd,
        balance=health.balance,
        unrealized_pnl=health.profit,
    )

    open_count = getattr(state_mgr, '_open_count', 0)
    log_portfolio_status(
        active_trades=open_count,
        max_trades=state_mgr.config.account_safety.max_open_trades_total,
        symbols_scanning=len(state_mgr.config.symbols),
        daily_target_hit=state_mgr.daily_target_hit,
        emergency_halted=state_mgr.emergency_triggered,
    )

    # ── Per-Symbol Status ──
    for symbol, sym_state in state_mgr.states.items():
        action = results.get(symbol, "N/A")
        log_system(
            f"   {symbol}: State={sym_state.state.value}, "
            f"Trend={sym_state.trend.value}, Action={action}"
        )
    log_system("-" * 40)


def _shutdown(config: TradingConfig):
    """Graceful shutdown: cancel pending orders and close MT5."""
    log_system("🛑 Shutting down EA...")

    # Cancel all our pending orders
    for symbol in config.symbols:
        cancelled = cancel_pending_orders(symbol, config.execution.magic_number)
        if cancelled > 0:
            log_system(f"   Cancelled {cancelled} pending orders for {symbol}")

    # Close MT5 connection
    shutdown_mt5()
    log_system("👋 EA shutdown complete. Goodbye!")


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_ea()
