"""API routes for Real-time Emotion Prediction."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.state import app_state

router = APIRouter(prefix="/api/prediction", tags=["prediction"])


class PredictionStartRequest(BaseModel):
    participant_id: str = "NEW001"


@router.post("/start")
def start_prediction(req: PredictionStartRequest):
    try:
        return app_state.prediction.start(participant_id=req.participant_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/stop")
def stop_prediction():
    return app_state.prediction.stop()


@router.post("/reload-model")
def reload_model():
    ok = app_state.prediction.reload_model()
    return {"loaded": ok}


@router.get("/latest")
def latest_prediction():
    return {
        "running": app_state.prediction.is_running,
        "model_loaded": app_state.prediction.model_loader.bundle is not None,
        "latest": app_state.prediction.latest_prediction,
        "history": app_state.prediction.get_history(20),
    }
