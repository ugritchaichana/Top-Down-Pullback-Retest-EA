"""
FastAPI Main App — EA Trading Dashboard Backend.
Run with: uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.database import init_db
from api.routes import router
from api.websocket import manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup."""
    init_db()
    print("✅ Database initialized")
    print("🚀 EA Dashboard API running at http://localhost:8000")
    print("📡 WebSocket at ws://localhost:8000/ws")
    print("📖 API docs at http://localhost:8000/docs")
    yield
    print("👋 Shutting down EA Dashboard API")


app = FastAPI(
    title="EA Trading Dashboard API",
    description="Real-time trade monitoring and analytics for Top-Down Pullback & Retest EA",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Astro dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REST routes
app.include_router(router)


# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive, receive pings
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# Health check
@app.get("/health")
async def health():
    return {"status": "ok", "service": "ea-dashboard-api"}
