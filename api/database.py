"""
Database module — SQLite trade journal for EA dashboard.
Tables: trades, trade_rules, events, kpi_snapshots.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "ea_journal.db")


def get_db() -> sqlite3.Connection:
    """Get a database connection with row factory."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket INTEGER UNIQUE,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            sl REAL NOT NULL,
            tp REAL NOT NULL,
            lot REAL NOT NULL,
            open_time TEXT NOT NULL,
            close_time TEXT,
            close_price REAL,
            pnl REAL DEFAULT 0.0,
            pnl_pips REAL DEFAULT 0.0,
            status TEXT DEFAULT 'OPEN',
            rr_actual REAL,
            break_even_applied INTEGER DEFAULT 0,
            d1_trend TEXT,
            h4_zone_type TEXT,
            h4_zone_upper REAL,
            h4_zone_lower REAL,
            h1_pattern TEXT,
            fib_level REAL,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS trade_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER NOT NULL,
            rule_id TEXT NOT NULL,
            rule_name TEXT NOT NULL,
            matched INTEGER NOT NULL DEFAULT 0,
            details TEXT,
            FOREIGN KEY (trade_id) REFERENCES trades(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            category TEXT NOT NULL,
            symbol TEXT,
            state TEXT,
            message TEXT NOT NULL,
            data TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS kpi_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            equity REAL,
            balance REAL,
            win_rate REAL,
            profit_factor REAL,
            max_drawdown REAL,
            total_trades INTEGER,
            open_trades INTEGER,
            net_profit REAL,
            avg_rr REAL,
            max_consecutive_losses INTEGER,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);
        CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
        CREATE INDEX IF NOT EXISTS idx_trades_open_time ON trades(open_time);
        CREATE INDEX IF NOT EXISTS idx_events_category ON events(category);
        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_trade_rules_trade_id ON trade_rules(trade_id);
    """)
    conn.commit()
    conn.close()


# ─── Trade CRUD ──────────────────────────────────────────────────────────────

def insert_trade(trade: Dict[str, Any]) -> int:
    """Insert a new trade and return its ID."""
    conn = get_db()
    cursor = conn.execute("""
        INSERT INTO trades (ticket, symbol, direction, entry_price, sl, tp, lot,
            open_time, status, d1_trend, h4_zone_type, h4_zone_upper, h4_zone_lower,
            h1_pattern, fib_level)
        VALUES (:ticket, :symbol, :direction, :entry_price, :sl, :tp, :lot,
            :open_time, :status, :d1_trend, :h4_zone_type, :h4_zone_upper,
            :h4_zone_lower, :h1_pattern, :fib_level)
    """, trade)
    trade_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return trade_id


def insert_trade_rules(trade_id: int, rules: List[Dict[str, Any]]):
    """Insert rule matching results for a trade."""
    conn = get_db()
    for rule in rules:
        conn.execute("""
            INSERT INTO trade_rules (trade_id, rule_id, rule_name, matched, details)
            VALUES (?, ?, ?, ?, ?)
        """, (trade_id, rule["rule_id"], rule["rule_name"], rule["matched"],
              json.dumps(rule.get("details", {}))))
    conn.commit()
    conn.close()


def update_trade_close(ticket: int, close_price: float, close_time: str,
                       pnl: float, pnl_pips: float, rr_actual: float,
                       break_even_applied: bool = False):
    """Update trade with close data."""
    conn = get_db()
    conn.execute("""
        UPDATE trades SET close_price=?, close_time=?, pnl=?, pnl_pips=?,
            rr_actual=?, break_even_applied=?, status='CLOSED'
        WHERE ticket=?
    """, (close_price, close_time, pnl, pnl_pips, rr_actual,
          1 if break_even_applied else 0, ticket))
    conn.commit()
    conn.close()


def get_trades(symbol: Optional[str] = None, status: Optional[str] = None,
               limit: int = 100, offset: int = 0) -> List[Dict]:
    """Get trades with optional filters."""
    conn = get_db()
    query = "SELECT * FROM trades WHERE 1=1"
    params = []
    if symbol:
        query += " AND symbol=?"
        params.append(symbol)
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY open_time DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_trade_by_id(trade_id: int) -> Optional[Dict]:
    """Get single trade with its rules."""
    conn = get_db()
    trade = conn.execute("SELECT * FROM trades WHERE id=?", (trade_id,)).fetchone()
    if not trade:
        conn.close()
        return None
    trade_dict = dict(trade)
    rules = conn.execute(
        "SELECT * FROM trade_rules WHERE trade_id=? ORDER BY rule_id", (trade_id,)
    ).fetchall()
    trade_dict["rules"] = [dict(r) for r in rules]
    conn.close()
    return trade_dict


# ─── Events ──────────────────────────────────────────────────────────────────

def insert_event(event: Dict[str, Any]):
    """Insert an EA event."""
    conn = get_db()
    conn.execute("""
        INSERT INTO events (timestamp, category, symbol, state, message, data)
        VALUES (:timestamp, :category, :symbol, :state, :message, :data)
    """, {
        "timestamp": event.get("timestamp", datetime.utcnow().isoformat()),
        "category": event["category"],
        "symbol": event.get("symbol"),
        "state": event.get("state"),
        "message": event["message"],
        "data": json.dumps(event.get("data", {})),
    })
    conn.commit()
    conn.close()


def get_events(category: Optional[str] = None, limit: int = 50) -> List[Dict]:
    """Get recent events."""
    conn = get_db()
    query = "SELECT * FROM events WHERE 1=1"
    params = []
    if category:
        query += " AND category=?"
        params.append(category)
    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── KPI Snapshots ───────────────────────────────────────────────────────────

def insert_kpi_snapshot(kpi: Dict[str, Any]):
    """Insert a KPI snapshot."""
    conn = get_db()
    conn.execute("""
        INSERT INTO kpi_snapshots (timestamp, equity, balance, win_rate,
            profit_factor, max_drawdown, total_trades, open_trades,
            net_profit, avg_rr, max_consecutive_losses)
        VALUES (:timestamp, :equity, :balance, :win_rate, :profit_factor,
            :max_drawdown, :total_trades, :open_trades, :net_profit,
            :avg_rr, :max_consecutive_losses)
    """, kpi)
    conn.commit()
    conn.close()


def get_latest_kpi() -> Optional[Dict]:
    """Get the most recent KPI snapshot."""
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM kpi_snapshots ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_kpi_history(limit: int = 100) -> List[Dict]:
    """Get KPI history for equity curve."""
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM kpi_snapshots ORDER BY timestamp ASC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
