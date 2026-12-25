"""FastAPI Entry Point for TGAM AI Emotion Recognition – Raspberry Pi Edge AI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import (
    prediction_routes,
    recording_routes,
    sensor_routes,
    settings_routes,
    system_routes,
    training_routes,
)
from backend.config import FRONTEND_DIR, load_settings, setup_logging
from backend.state import app_state

logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    app_state.ws_manager.set_event_loop(loop)
    logger.info("TGAM AI Emotion Recognition backend started.")
    yield
    app_state.prediction.stop()
    if app_state.recording.collector.is_recording:
        try:
            app_state.recording.stop_recording()
        except Exception:
            pass
    app_state.sensor.disconnect()
    logger.info("TGAM AI Emotion Recognition backend stopped cleanly.")


app = FastAPI(
    title="TGAM AI Emotion Recognition – Raspberry Pi Edge AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sensor_routes.router)
app.include_router(recording_routes.router)
app.include_router(training_routes.router)
app.include_router(prediction_routes.router)
app.include_router(settings_routes.router)
app.include_router(system_routes.router)


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    await app_state.ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive; handle optional ping from client
            await websocket.receive_text()
    except WebSocketDisconnect:
        app_state.ws_manager.disconnect(websocket)
    except Exception:
        app_state.ws_manager.disconnect(websocket)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_dashboard():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "TGAM AI Emotion Recognition API is running."}


if __name__ == "__main__":
    cfg = load_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
        log_level="info",
    )
