"""
KPI Calculator — Computes real-time trading statistics from the trades table.
Win Rate, Profit Factor, Max Drawdown, Consecutive Losses, Avg RR, Net Profit.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
from api.database import get_db


def calculate_kpis() -> Dict[str, Any]:
    """Calculate all KPIs from the trades table."""
    conn = get_db()

    # All closed trades
    closed = conn.execute(
        "SELECT * FROM trades WHERE status='CLOSED' ORDER BY close_time ASC"
    ).fetchall()

    # Open trades count
    open_count = conn.execute(
        "SELECT COUNT(*) as c FROM trades WHERE status='OPEN'"
    ).fetchone()["c"]

    conn.close()

    if not closed:
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "equity": 0.0,
            "balance": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "total_trades": 0,
            "open_trades": open_count,
            "net_profit": 0.0,
            "avg_rr": 0.0,
            "max_consecutive_losses": 0,
        }

    trades = [dict(t) for t in closed]

    # ── Basic stats ──
    total = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    win_rate = (len(wins) / total * 100) if total > 0 else 0.0

    # ── Profit Factor ──
    gross_profit = sum(t["pnl"] for t in wins) if wins else 0.0
    gross_loss = abs(sum(t["pnl"] for t in losses)) if losses else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

    # ── Net Profit ──
    net_profit = sum(t["pnl"] for t in trades)

    # ── Max Drawdown (equity-based) ──
    max_dd = _calculate_max_drawdown(trades)

    # ── Consecutive Losses ──
    max_consec_losses = _calculate_max_consecutive_losses(trades)

    # ── Average RR ──
    rr_values = [t["rr_actual"] for t in trades if t.get("rr_actual")]
    avg_rr = (sum(rr_values) / len(rr_values)) if rr_values else 0.0

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "equity": 0.0,  # Will be set by EA via MT5
        "balance": 0.0,  # Will be set by EA via MT5
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "max_drawdown": round(max_dd, 2),
        "total_trades": total,
        "open_trades": open_count,
        "net_profit": round(net_profit, 2),
        "avg_rr": round(avg_rr, 2),
        "max_consecutive_losses": max_consec_losses,
    }


def _calculate_max_drawdown(trades: List[Dict]) -> float:
    """Calculate maximum drawdown percentage from cumulative PnL."""
    if not trades:
        return 0.0

    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0

    for t in trades:
        cumulative += t["pnl"]
        if cumulative > peak:
            peak = cumulative
        drawdown = peak - cumulative
        if drawdown > max_dd:
            max_dd = drawdown

    # Return as percentage of peak (or absolute if no peak)
    if peak > 0:
        return (max_dd / peak) * 100
    return max_dd


def _calculate_max_consecutive_losses(trades: List[Dict]) -> int:
    """Calculate the longest losing streak."""
    max_streak = 0
    current_streak = 0

    for t in trades:
        if t["pnl"] <= 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak


def get_equity_curve(trades: List[Dict] = None) -> List[Dict]:
    """Generate equity curve data points from trades."""
    if trades is None:
        conn = get_db()
        rows = conn.execute(
            "SELECT * FROM trades WHERE status='CLOSED' ORDER BY close_time ASC"
        ).fetchall()
        conn.close()
        trades = [dict(r) for r in rows]

    curve = []
    cumulative = 0.0

    for t in trades:
        cumulative += t["pnl"]
        curve.append({
            "time": t.get("close_time", ""),
            "equity": round(cumulative, 2),
            "pnl": t["pnl"],
            "symbol": t["symbol"],
        })

    return curve


def get_symbol_stats() -> List[Dict]:
    """Get per-symbol statistics."""
    conn = get_db()
    rows = conn.execute("""
        SELECT symbol,
            COUNT(*) as total,
            SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
            SUM(pnl) as net_pnl,
            AVG(pnl) as avg_pnl,
            MAX(pnl) as best_trade,
            MIN(pnl) as worst_trade
        FROM trades WHERE status='CLOSED'
        GROUP BY symbol
    """).fetchall()
    conn.close()

    return [dict(r) for r in rows]
