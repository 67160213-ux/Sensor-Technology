"""API routes for System Settings and Model Selection."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from backend.config import TRAINED_MODELS_DIR, update_settings
from backend.state import app_state

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("")
def get_settings():
    models = sorted(p.name for p in TRAINED_MODELS_DIR.glob("*.pkl")) if TRAINED_MODELS_DIR.exists() else []
    return {
        "settings": app_state.settings.model_dump(),
        "available_models": models,
    }


@router.put("")
def put_settings(patch: Dict[str, Any]):
    updated = update_settings(patch)
    app_state.settings = updated
    app_state.sensor.config.port = updated.serial_port
    app_state.sensor.config.baud_rate = updated.baud_rate
    app_state.sensor.config.expected_sampling_rate = updated.expected_sampling_rate
    app_state.sensor.config.poor_signal_threshold = updated.poor_signal_threshold
    app_state.prediction.update_settings(updated)
    return {"settings": updated.model_dump()}
