"""API routes for ML Model Training and Cross-Subject Evaluation."""

from __future__ import annotations

import json
import threading
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import TRAINED_MODELS_DIR
from backend.state import app_state
from training.train import train_and_export

router = APIRouter(prefix="/api/training", tags=["training"])


class TrainRequest(BaseModel):
    model_names: Optional[List[str]] = None
    scaler_method: str = "standard"


def _run_training_job(model_names: Optional[List[str]], scaler_method: str) -> None:
    def on_progress(msg: str, prog: float) -> None:
        with app_state.training_lock:
            app_state.training_status["message"] = msg
            app_state.training_status["progress"] = prog

    try:
        result = train_and_export(
            model_names=model_names,
            scaler_method=scaler_method,
            settings=app_state.settings,
            progress_cb=on_progress,
        )
        app_state.prediction.reload_model()
        with app_state.training_lock:
            app_state.training_status["status"] = "completed"
            app_state.training_status["progress"] = 1.0
            app_state.training_status["message"] = "Training and export completed."
            app_state.training_status["result"] = result
            app_state.training_status["error"] = None
    except Exception as exc:
        with app_state.training_lock:
            app_state.training_status["status"] = "failed"
            app_state.training_status["message"] = str(exc)
            app_state.training_status["error"] = str(exc)


@router.post("/start")
def start_training(req: TrainRequest):
    with app_state.training_lock:
        if app_state.training_status["status"] == "running":
            raise HTTPException(status_code=400, detail="Training job is already running.")
        app_state.training_status = {
            "status": "running",
            "message": "Starting training...",
            "progress": 0.05,
            "result": None,
            "error": None,
        }

    t = threading.Thread(
        target=_run_training_job,
        args=(req.model_names, req.scaler_method),
        daemon=True,
    )
    t.start()
    return {"started": True}


@router.get("/status")
def training_status():
    with app_state.training_lock:
        return dict(app_state.training_status)


@router.get("/evaluation")
def get_evaluation_report():
    report_path = TRAINED_MODELS_DIR / "evaluation_report.json"
    metadata_path = TRAINED_MODELS_DIR / "model_metadata.json"
    if not report_path.exists():
        return {"available": False, "evaluation_report": None, "model_metadata": None}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    return {
        "available": True,
        "evaluation_report": report,
        "model_metadata": metadata,
    }
