"""
API Routes — REST endpoints for trade journal, KPIs, and events.
"""

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

from api.database import (
    insert_trade, insert_trade_rules, update_trade_close,
    get_trades, get_trade_by_id,
    insert_event, get_events,
    insert_kpi_snapshot, get_latest_kpi, get_kpi_history,
)
from api.kpi_calculator import calculate_kpis, get_equity_curve, get_symbol_stats
from api.websocket import manager

router = APIRouter(prefix="/api")


# ─── Pydantic Models ────────────────────────────────────────────────────────

class RuleMatch(BaseModel):
    rule_id: str
    rule_name: str
    matched: bool = True
    details: Dict[str, Any] = {}


class TradeCreate(BaseModel):
    ticket: int
    symbol: str
    direction: str
    entry_price: float
    sl: float
    tp: float
    lot: float
    open_time: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    status: str = "OPEN"
    d1_trend: Optional[str] = None
    h4_zone_type: Optional[str] = None
    h4_zone_upper: Optional[float] = None
    h4_zone_lower: Optional[float] = None
    h1_pattern: Optional[str] = None
    fib_level: Optional[float] = None
    rules: List[RuleMatch] = []


class TradeClose(BaseModel):
    ticket: int
    close_price: float
    close_time: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    pnl: float
    pnl_pips: float = 0.0
    rr_actual: float = 0.0
    break_even_applied: bool = False


class EventCreate(BaseModel):
    category: str
    symbol: Optional[str] = None
    state: Optional[str] = None
    message: str
    data: Dict[str, Any] = {}
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class KPIUpdate(BaseModel):
    equity: float = 0.0
    balance: float = 0.0


# ─── Trade Routes ────────────────────────────────────────────────────────────

@router.post("/trades", status_code=201)
async def create_trade(trade: TradeCreate):
    """Log a new trade from the EA — includes rule matching context."""
    trade_data = trade.model_dump(exclude={"rules"})
    trade_id = insert_trade(trade_data)

    if trade.rules:
        insert_trade_rules(trade_id, [r.model_dump() for r in trade.rules])

    # Broadcast to dashboard
    full_trade = get_trade_by_id(trade_id)
    await manager.broadcast_trade_update(full_trade, action="opened")

    # Recalculate and broadcast KPIs
    kpis = calculate_kpis()
    await manager.broadcast_kpi_update(kpis)

    return {"id": trade_id, "status": "created"}


@router.post("/trades/close")
async def close_trade(data: TradeClose):
    """Update a trade when it's closed (SL/TP hit or manual close)."""
    update_trade_close(
        ticket=data.ticket,
        close_price=data.close_price,
        close_time=data.close_time,
        pnl=data.pnl,
        pnl_pips=data.pnl_pips,
        rr_actual=data.rr_actual,
        break_even_applied=data.break_even_applied,
    )

    # Broadcast update
    from api.database import get_db
    conn = get_db()
    trade = conn.execute("SELECT * FROM trades WHERE ticket=?", (data.ticket,)).fetchone()
    conn.close()
    if trade:
        await manager.broadcast_trade_update(dict(trade), action="closed")

    # Recalculate KPIs
    kpis = calculate_kpis()
    await manager.broadcast_kpi_update(kpis)
    insert_kpi_snapshot(kpis)

    return {"status": "closed"}


@router.get("/trades")
async def list_trades(
    symbol: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """List trades with optional filters."""
    return get_trades(symbol=symbol, status=status, limit=limit, offset=offset)


@router.get("/trades/{trade_id}")
async def get_trade_detail(trade_id: int):
    """Get single trade with full rule matching details."""
    trade = get_trade_by_id(trade_id)
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found")
    return trade


# ─── KPI Routes ──────────────────────────────────────────────────────────────

@router.get("/kpis")
async def get_kpis():
    """Calculate and return current KPIs."""
    return calculate_kpis()


@router.get("/kpis/history")
async def kpi_history(limit: int = Query(100, ge=1, le=1000)):
    """Get KPI snapshot history for charts."""
    return get_kpi_history(limit=limit)


@router.get("/kpis/equity-curve")
async def equity_curve():
    """Get equity curve data points."""
    return get_equity_curve()


@router.get("/kpis/symbol-stats")
async def symbol_stats():
    """Get per-symbol performance breakdown."""
    return get_symbol_stats()


@router.post("/kpis/update")
async def update_kpis(data: KPIUpdate):
    """Update equity/balance from EA and snapshot KPIs."""
    kpis = calculate_kpis()
    kpis["equity"] = data.equity
    kpis["balance"] = data.balance
    insert_kpi_snapshot(kpis)
    await manager.broadcast_kpi_update(kpis)
    return kpis


# ─── Event Routes ────────────────────────────────────────────────────────────

@router.post("/events", status_code=201)
async def create_event(event: EventCreate):
    """Log an EA event (state change, news block, rejection, etc.)."""
    insert_event(event.model_dump())
    await manager.broadcast_event(event.model_dump())
    return {"status": "logged"}


@router.get("/events")
async def list_events(
    category: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    """List recent events with optional category filter."""
    return get_events(category=category, limit=limit)


# ─── Backtest Routes ─────────────────────────────────────────────────────────

class BacktestRequest(BaseModel):
    symbol: str = "EURUSD"
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD
    initial_balance: float = 10000.0
    risk_percent: float = 1.0
    # Advanced settings
    min_rr: float = 3.0               # Min Risk:Reward ratio
    sl_buffer_pips: float = 5.0       # SL buffer beyond swing
    # Tool toggles
    use_fib: bool = True              # Use Fibonacci retracement
    use_zones: bool = True            # Use H4 S&D zones
    use_break_even: bool = True       # Apply Break-Even logic
    use_news_filter: bool = False     # News blackout filter


class PortfolioBacktestRequest(BaseModel):
    """Request for multi-symbol portfolio backtest."""
    symbols: List[str] = ["EURUSD", "EURGBP", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD
    initial_balance: float = 10000.0
    risk_percent: float = 1.0
    min_rr: float = 3.0
    sl_buffer_pips: float = 5.0
    daily_profit_target_pct: float = 2.0
    daily_loss_limit_pct: float = 3.0
    max_equity_drawdown_pct: float = 5.0
    max_open_trades: int = 3
    use_fib: bool = True
    use_zones: bool = True
    use_break_even: bool = True


@router.post("/backtest")
async def run_backtest_endpoint(req: BacktestRequest):
    """Run a backtest simulation on historical MT5 data."""
    import asyncio
    from api.backtest_engine import run_backtest
    from dataclasses import asdict

    # Run in thread pool to avoid blocking
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_backtest(
            symbol=req.symbol,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_balance=req.initial_balance,
            risk_percent=req.risk_percent,
            min_rr=req.min_rr,
            sl_buffer_pips=req.sl_buffer_pips,
            use_fib=req.use_fib,
            use_zones=req.use_zones,
            use_break_even=req.use_break_even,
        )
    )
    return asdict(result)


@router.post("/backtest/export-csv")
async def export_backtest_csv(req: BacktestRequest):
    """Run backtest and return results as CSV file."""
    import asyncio
    import csv
    import io
    from api.backtest_engine import run_backtest
    from dataclasses import asdict
    from starlette.responses import StreamingResponse

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_backtest(
            symbol=req.symbol,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_balance=req.initial_balance,
            risk_percent=req.risk_percent,
            min_rr=req.min_rr,
            sl_buffer_pips=req.sl_buffer_pips,
            use_fib=req.use_fib,
            use_zones=req.use_zones,
            use_break_even=req.use_break_even,
        )
    )
    result_dict = asdict(result)

    if result_dict.get("status") == "error":
        return {"status": "error", "error": result_dict.get("error", "")}

    # Build CSV from trades
    output = io.StringIO()
    trades = result_dict.get("trades", [])
    if trades:
        headers = list(trades[0].keys())
        writer = csv.DictWriter(output, fieldnames=headers)
        writer.writeheader()
        for t in trades:
            # Convert lists to strings for CSV
            row = {k: (", ".join(map(str, v)) if isinstance(v, list) else v)
                   for k, v in t.items()}
            writer.writerow(row)

    output.seek(0)
    filename = f"backtest_{req.symbol}_{req.start_date}_{req.end_date}.csv"
    return StreamingResponse(
        output,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ─── Portfolio Backtest Routes ────────────────────────────────────────────────

@router.post("/backtest/portfolio")
async def run_portfolio_backtest_endpoint(req: PortfolioBacktestRequest):
    """
    Run a multi-symbol portfolio backtest with shared equity,
    daily profit target stop, and dynamic lot sizing.
    """
    import asyncio
    from api.backtest_engine import run_portfolio_backtest
    from dataclasses import asdict

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_portfolio_backtest(
            symbols=req.symbols,
            start_date=req.start_date,
            end_date=req.end_date,
            initial_balance=req.initial_balance,
            risk_percent=req.risk_percent,
            min_rr=req.min_rr,
            sl_buffer_pips=req.sl_buffer_pips,
            daily_profit_target_pct=req.daily_profit_target_pct,
            daily_loss_limit_pct=req.daily_loss_limit_pct,
            max_equity_drawdown_pct=req.max_equity_drawdown_pct,
            max_open_trades=req.max_open_trades,
            use_fib=req.use_fib,
            use_zones=req.use_zones,
            use_break_even=req.use_break_even,
        )
    )
    return asdict(result)

