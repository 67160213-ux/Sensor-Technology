"""API routes for Participants, Trial Recording, and Dataset Building/Export."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.config import DATA_DIR, FEATURES_DATA_DIR
from backend.collection.dataset_manager import DatasetManager
from backend.state import app_state

router = APIRouter(prefix="/api/recording", tags=["recording"])


class ParticipantCreate(BaseModel):
    participant_id: str
    age: Optional[int] = None
    gender: Optional[str] = None
    notes: str = ""
    consent_given: bool = True


class RecordingStartRequest(BaseModel):
    participant_id: str
    label: str | int
    stimulus_type: str = "video"
    duration_sec: Optional[float] = 60.0
    is_baseline: bool = False
    session_id: Optional[str] = None


class RecordingStopRequest(BaseModel):
    confirmed_label: Optional[str | int] = None
    self_report_emotion: Optional[str] = None


@router.get("/participants")
def list_participants():
    return {"participants": app_state.recording.participants.list_participants()}


@router.post("/participants")
def create_participant(req: ParticipantCreate):
    try:
        p = app_state.recording.participants.create_participant(
            participant_id=req.participant_id,
            age=req.age,
            gender=req.gender,
            notes=req.notes,
            consent_given=req.consent_given,
        )
        return {"participant": p}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/start")
def start_recording(req: RecordingStartRequest):
    try:
        info = app_state.recording.start_recording(
            participant_id=req.participant_id,
            label=req.label,
            stimulus_type=req.stimulus_type,
            duration_sec=req.duration_sec,
            is_baseline=req.is_baseline,
            session_id=req.session_id,
        )
        return info
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/stop")
def stop_recording(req: RecordingStopRequest):
    try:
        meta = app_state.recording.stop_recording(
            confirmed_label=req.confirmed_label,
            self_report_emotion=req.self_report_emotion,
        )
        return {"metadata": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/status")
def recording_status():
    return app_state.recording.get_status()


@router.get("/trials")
def list_trials(participant_id: Optional[str] = None):
    return {"trials": app_state.recording.trials.list_trials(participant_id=participant_id)}


@router.post("/dataset/build")
def build_dataset(include_non_binary: bool = False):
    dm = DatasetManager(app_state.settings)
    return dm.build_feature_dataset(include_non_binary=include_non_binary)


@router.get("/dataset/summary")
def dataset_summary():
    dm = DatasetManager(app_state.settings)
    return dm.get_dataset_summary()


@router.get("/dataset/export-csv")
def export_features_csv():
    csv_path = FEATURES_DATA_DIR / "eeg_features.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Feature CSV not found. Build dataset first.")
    return FileResponse(path=csv_path, filename="eeg_features.csv", media_type="text/csv")


@router.get("/dataset/export-zip")
def export_dataset_zip():
    dm = DatasetManager(app_state.settings)
    zip_path = DATA_DIR / "tgam_dataset_export.zip"
    dm.export_dataset_zip(zip_path)
    return FileResponse(path=zip_path, filename="tgam_dataset_export.zip", media_type="application/zip")
