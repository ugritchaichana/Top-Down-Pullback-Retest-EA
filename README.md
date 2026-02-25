# ⚡ Top-Down Pullback & Retest EA

> Fully automated multi-symbol Expert Advisor for MetaTrader 5.
> Trades D1→H4→H1 Top-Down analysis with Fibonacci pullback entries,
> equity-based position sizing, and portfolio-level risk management.

**Symbols:** EURUSD · EURGBP · GBPUSD · AUDUSD · USDCHF · USDJPY
**Session:** 14:00–04:00 GMT+7 (London + New York)
**Risk:** 1% equity per trade · 1:3 min RR · 3 max concurrent positions

---

## Table of Contents

- [Quick Start](#-quick-start)
- [Architecture](#-architecture)
- [Trading Rules](#-trading-rules)
- [Risk Management](#-risk-management)
- [Configuration](#-configuration)
- [Dashboard & API](#-dashboard--api)
- [Portfolio Backtest](#-portfolio-backtest)
- [Testing](#-testing)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| **Python** | 3.10+ | [python.org/downloads](https://www.python.org/downloads/) |
| **MetaTrader 5** | Latest | Installed & logged in to a broker account |
| **Node.js** | 18+ | Only for the Astro dashboard (optional) |

> ⚠️ `MetaTrader5` Python package is **Windows-only** and requires a running MT5 terminal.

### Install

```powershell
cd "Top-Down Pullback Retest EA"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure MT5

1. Open MT5 → login to your broker
2. **Tools → Options → Expert Advisors** → ✅ Allow Algo Trading
3. **Market Watch** (Ctrl+M) → right-click → Show All
   - Ensure `EURUSD`, `EURGBP`, `GBPUSD`, `AUDUSD`, `USDCHF`, `USDJPY` are visible
4. Open a chart for each symbol and scroll back to load history (for backtests)

> 💡 Some brokers use suffixed symbols (e.g. `EURUSD.iux`). Update `config.py` → `symbols` list if needed.

### Run

```powershell
python main.py
```

Console output:
```
============================================================
🚀 Top-Down Pullback & Retest EA Starting
   Symbols: EURUSD, EURGBP, GBPUSD, AUDUSD, USDCHF, USDJPY
   Risk Per Trade: 1%  |  Daily Profit Target: +2%
   Max Open Trades: 3  |  Emergency DD: -5%
============================================================
💰 Account Equity: $10,000.00
✅ EA initialized and running. Press Ctrl+C to stop.

[Account Health] Equity: $10,050.00 | Margin: 1200% | Today's PnL: +0.50%
[Signals] Active Trades: 1/3 | Symbols Scanning: 6
```

Press **Ctrl+C** to gracefully shut down (cancels pending orders, closes MT5).

---

## 🏗️ Architecture

```
main.py  ─── StateManager ─── evaluate_all()
                │                    │
                │    ┌───────────────┼───────────────┐
                │    │ Per-symbol    │               │
                │    ▼               ▼               ▼
                │  EURUSD          GBPUSD         USDJPY ...
                │    │               │               │
                │    ▼               ▼               ▼
                │  ┌─────────────────────────────────────┐
                │  │ 1. D1 Trend    (market_structure)   │  only on D1 new bar
                │  │ 2. H4 Zones   (zone_identifier)    │  only on H4 new bar
                │  │ 3. H1 Signal  (signal_generator)   │  tick-by-tick in ZONE_ALERT
                │  │ 4. Fibonacci  (signal_generator)   │
                │  │ 5. SL/TP/RR   (risk_manager)       │
                │  │ 6. Lot Size   (risk_manager)       │  equity-based
                │  │ 7. Execute    (execution_engine)   │  with retry + backoff
                │  └─────────────────────────────────────┘
                │
                ▼
         Portfolio Guards (every tick)
         ├── Emergency DD ≥ 5% → close ALL
         ├── Daily target ≥ +2% → disable new trades
         ├── Daily loss ≥ -3% → disable new trades
         ├── Margin < 500% → block new orders
         └── Open positions ≥ 3 → block new orders
```

### State Machine (per symbol)

```
STANDBY ──→ ZONE_ALERT ──→ CONFIRMATION ──→ PENDING_ORDER ──→ IN_TRADE
   ▲            │                │                │               │
   └────────────┘────────────────┘────────────────┘───────────────┘
                         (reset on rejection / expiry / close)
```

### Module Reference

| Module | Purpose |
|--------|---------|
| `config.py` | All tunable parameters as dataclasses |
| `main.py` | Entry point, multi-symbol loop, graceful shutdown |
| `state_machine.py` | Per-symbol state machine + portfolio guards |
| `market_structure.py` | D1 swing points → trend classification |
| `zone_identifier.py` | H4 supply/demand zone detection |
| `signal_generator.py` | H1 reversal patterns + Fibonacci levels |
| `risk_manager.py` | Lot sizing, SL/TP, RR, spread, daily limits, break-even |
| `execution_engine.py` | MT5 orders, retry with exponential backoff, account health |
| `news_filter.py` | Forex Factory high-impact event blackout |
| `logger.py` | Structured JSON + console logging, health dashboard |
| `trade_logger.py` | Trade journal integration |

---

## 📋 Trading Rules

### Entry: Top-Down Analysis

| Step | Timeframe | Rule |
|------|-----------|------|
| **1. D1 Trend** | Daily | HH+HL → UPTREND (buy only) · LH+LL → DOWNTREND (sell only) · Mixed → RANGING (no trade) |
| **2. H4 Zone** | 4-Hour | Price within 20 pips of support (uptrend) or resistance (downtrend) zone with ≥2 touches |
| **3. H1 Signal** | 1-Hour | Pin Bar (wick ≥ 2× body), Engulfing, or Break of Structure detected |
| **4. Fibonacci** | 1-Hour | Entry at midpoint of 50%–61.8% retracement zone |
| **5. Validation** | — | RR ≥ 1:3, spread within limits, no opposing zone blocking TP |
| **6. Execute** | — | Limit order with 24h expiry, retry up to 3× with exponential backoff |

### Filters (block entry if any fails)

| Filter | Condition |
|--------|-----------|
| Trading hours | Outside 14:00–04:00 GMT+7 |
| Daily loss | ≥ 3% of starting equity |
| Daily profit target | ≥ +2% realized P&L |
| Emergency drawdown | ≥ 5% equity drop → close ALL |
| Margin level | < 500% |
| Max open trades | ≥ 3 positions across all symbols |
| Spread | Above per-symbol max (EURUSD: 2.0, EURGBP: 3.0, GBPUSD: 2.5 pips) |
| News | High-impact event ±60 min blackout (Forex Factory) |

### Exit Rules

| Rule | Action |
|------|--------|
| **Stop Loss** | Swing low/high ± 5 pip buffer, server-side |
| **Take Profit** | SL distance × 3.0 (1:3 RR minimum) |
| **Break Even** | At RR 1:1 or 50% TP distance → SL moved to entry + 1 pip buffer |
| **Never** | No martingale, no grid, no averaging down, max 1 position per symbol |

---

## 🛡️ Risk Management

### Equity-Based Lot Sizing

```
Lot = (Equity × 1%) / (SL_Pips × Pip_Value_Per_Lot)
```

- Uses **real-time equity** (not balance) — automatically scales down on drawdown (compounding protection)
- Clamped to broker's `volume_min` / `volume_max`, rounded to `volume_step`

### Portfolio Safety

| Parameter | Default | Description |
|-----------|---------|-------------|
| `daily_profit_target_pct` | 2.0% | Stop new trades when daily P&L reaches target |
| `daily_loss_limit_pct` | 3.0% | Disable entries when daily loss exceeds limit |
| `max_equity_drawdown_pct` | 5.0% | **Emergency close ALL** positions immediately |
| `min_margin_level_pct` | 500% | Block new orders below this margin level |
| `max_open_trades_total` | 3 | Max simultaneous positions across all symbols |

### Retry Logic

Retryable errors (requote, connection, off-quotes) → **1s → 2s → 4s** exponential backoff, max 3 retries.
Non-retryable errors (invalid volume/stops) → abort immediately.

---

## ⚙️ Configuration

All parameters live in `config.py` as Python dataclasses. Override by editing defaults or passing a custom `TradingConfig`:

| Dataclass | Key Parameters |
|-----------|----------------|
| `TradingConfig` | `symbols`, `loop_interval_seconds` |
| `TimeFilterConfig` | `start_hour=14`, `end_hour=4`, `gmt_offset=7` |
| `RiskConfig` | `risk_percent=1.0`, `min_rr_ratio=3.0`, `max_daily_loss_percent=3.0`, `daily_profit_target_pct=2.0` |
| `AccountSafetyConfig` | `min_margin_level_pct=500.0`, `max_open_trades_total=3` |
| `ZoneConfig` | `proximity_pips=20`, `min_touches=2`, `lookback_bars=100` |
| `FibonacciConfig` | `entry_zone_start=0.500`, `entry_zone_end=0.618` |
| `SignalConfig` | `pin_bar_wick_ratio=2.0`, `bos_lookback=10` |
| `NewsConfig` | `blackout_minutes=60`, `impact_levels=["High"]` |
| `ExecutionConfig` | `pending_order_expiry_hours=24`, `max_retries=3` |
| `BreakEvenConfig` | `trigger_rr=1.0`, `spread_buffer_pips=1.0` |

---

## 🌐 Dashboard & API

### Start the API server

```powershell
uvicorn api.main:app --reload --port 8000
```

| Endpoint | URL |
|---|---|
| Swagger docs | http://localhost:8000/docs |
| WebSocket | ws://localhost:8000/ws |
| Trades | `GET /api/trades` |
| KPIs | `GET /api/kpis` |
| Single backtest | `POST /api/backtest` |
| **Portfolio backtest** | `POST /api/backtest/portfolio` |
| Events | `GET /api/events` |

### Astro Dashboard (optional)

```powershell
cd ea-dashboard
npm install
npm run dev     # → http://localhost:4321
```

---

## 📈 Portfolio Backtest

Multi-symbol backtest with shared equity, daily target stops, and dynamic lot sizing.

### Via API

```bash
curl -X POST http://localhost:8000/api/backtest/portfolio \
  -H "Content-Type: application/json" \
  -d '{
    "symbols": ["EURUSD", "EURGBP", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"],
    "start_date": "2020-01-01",
    "end_date": "2022-12-31",
    "initial_balance": 10000,
    "risk_percent": 1.0,
    "daily_profit_target_pct": 2.0,
    "daily_loss_limit_pct": 3.0,
    "max_equity_drawdown_pct": 5.0,
    "max_open_trades": 3
  }'
```

### Via Python

```python
from api.backtest_engine import run_portfolio_backtest

result = run_portfolio_backtest(
    symbols=["EURUSD", "GBPUSD", "USDJPY"],
    start_date="2020-01-01",
    end_date="2022-12-31",
)

print(f"Net Profit: ${result.net_profit}")
print(f"Win Rate: {result.win_rate}%")
print(f"Max DD: {result.max_drawdown_pct}%")
print(f"Daily Target Stops: {result.daily_target_stops}")
print(f"Lot Reductions: {result.drawdown_lot_reductions}")
```

### What it verifies

- ✅ Multi-symbol trading with shared equity
- ✅ System stops trading when daily profit ≥ +2%
- ✅ Lot size automatically reduces when equity drops (compounding protection)
- ✅ Emergency close at -5% drawdown
- ✅ Max 3 concurrent positions enforced

> ⚠️ MT5 must be open with historical data loaded for the backtest period.

---

## 🧪 Testing

```powershell
# All tests (155 total)
python -m pytest tests/ -v

# Specific module
python -m pytest tests/test_portfolio_features.py -v
python -m pytest tests/test_risk_manager.py -v
python -m pytest tests/test_execution_engine.py -v

# With coverage
pip install pytest-cov
python -m pytest tests/ --cov=. --cov-report=term-missing
```

### Test Suite

| File | Tests | Covers |
|---|---|---|
| `test_portfolio_features.py` | 32 | Daily target, margin level, max trades, equity lot sizing, health logging, state isolation |
| `test_risk_manager.py` | 14 | Lot sizing, SL/TP, RR validation, spread, daily loss, trading hours |
| `test_execution_engine.py` | 14 | Order retry/backoff, SL modification, spread edge cases |
| `test_break_even.py` | 14 | Break-even trigger & SL move logic |
| `test_backtest_engine.py` | 43 | Backtest helpers, trade close, drawdown calc |
| `test_market_structure.py` | 10 | D1 swing detection, trend classification |
| `test_new_bar_detector.py` | 11 | New bar optimization, symbol isolation |
| `test_fibonacci.py` | 9 | Fibonacci levels, entry zone, edge cases |
| `test_zone_identifier.py` | 11 | ATR, zone detection, proximity, trend alignment |

All tests run **offline** (MT5 is fully mocked).

---

## 📁 Project Structure

```
Top-Down Pullback Retest EA/
│
├── main.py                 # 🚀 Entry point — multi-symbol loop
├── config.py               # ⚙️ All tunable parameters
├── state_machine.py        # 🔄 Per-symbol states + portfolio guards
├── market_structure.py     # 📈 D1 trend (swing points)
├── zone_identifier.py      # 🎯 H4 supply/demand zones
├── signal_generator.py     # 🕯️ H1 patterns + Fibonacci
├── risk_manager.py         # 🛡️ Lot sizing, SL/TP, daily limits
├── execution_engine.py     # ⚡ MT5 orders, retry, account health
├── news_filter.py          # 📰 Forex Factory blackout
├── logger.py               # 📊 JSON + console logs, health dashboard
├── trade_logger.py         # 📝 Trade journal integration
├── requirements.txt        # 📦 Dependencies
├── README.md               # 📖 This file
│
├── api/                    # 🌐 FastAPI backend
│   ├── main.py             #     App + WebSocket
│   ├── routes.py           #     REST endpoints
│   ├── backtest_engine.py  #     Single + portfolio backtest
│   ├── database.py         #     SQLite journal
│   ├── kpi_calculator.py   #     Performance metrics
│   └── websocket.py        #     Real-time broadcast
│
├── ea-dashboard/           # 🎨 Astro frontend (optional)
├── tests/                  # 🧪 155 unit tests
├── logs/                   # 📁 Daily rotating log files
└── data/                   # 📁 SQLite database
```

---

## ❓ Troubleshooting

| Issue | Solution |
|---|---|
| `MT5 initialization failed` | Make sure MT5 is open and logged in |
| `Symbol EURUSD not found` | Add symbol to Market Watch in MT5 |
| `No H1 data available` | Open chart in MT5 and scroll back to load history |
| `MetaTrader5 module not available` | `pip install MetaTrader5` (Windows only) |
| Broker uses `EURUSD.iux` | Update `config.py` → `symbols` list |
| Port 8000 in use | `uvicorn api.main:app --port 8001` |
| Tests fail | Tests mock MT5 — no broker needed. Run `python -m pytest tests/ -v` |
