"""
WebSocket manager — Real-time data push to dashboard.
Broadcasts trade updates, KPI changes, and state transitions.
"""

import asyncio
import json
from typing import List, Set
from fastapi import WebSocket
from datetime import datetime


class ConnectionManager:
    """Manages WebSocket connections and broadcasts."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """Send a message to all connected clients."""
        dead = []
        for ws in self.active_connections:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    async def broadcast_trade_update(self, trade: dict, action: str = "new"):
        """Broadcast a trade event."""
        await self.broadcast({
            "type": "trade",
            "action": action,
            "data": trade,
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def broadcast_kpi_update(self, kpis: dict):
        """Broadcast KPI snapshot."""
        await self.broadcast({
            "type": "kpi",
            "data": kpis,
            "timestamp": datetime.utcnow().isoformat(),
        })

    async def broadcast_event(self, event: dict):
        """Broadcast a state change or other event."""
        await self.broadcast({
            "type": "event",
            "data": event,
            "timestamp": datetime.utcnow().isoformat(),
        })


# Singleton manager
manager = ConnectionManager()
