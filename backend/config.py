"""Central configuration management for TGAM AI Emotion Recognition."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_collection"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DATA_DIR = DATA_DIR / "features"
METADATA_DIR = DATA_DIR / "metadata"
TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
LOGS_DIR = BASE_DIR / "logs"
FRONTEND_DIR = BASE_DIR / "frontend"
SETTINGS_FILE = BASE_DIR / "system_settings.json"
DB_PATH = DATA_DIR / "tgam_emotion.db"


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR / "positive",
        PROCESSED_DATA_DIR / "negative",
        FEATURES_DATA_DIR,
        METADATA_DIR,
        TRAINED_MODELS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide rotating file and console logging."""
    ensure_directories()
    logger = logging.getLogger("tgam_ai")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOGS_DIR / "tgam_ai.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class SystemSettings(BaseModel):
    """Persistent runtime configuration for sensor, DSP, windowing, and AI."""

    # Sensor Settings (never assumed blindly; configurable & verifiable)
    serial_port: str = Field(default="AUTO", description="COMx, /dev/ttyUSB0, /dev/rfcomm0, or AUTO")
    baud_rate: int = Field(default=57600, description="Baud rate verified against actual TGAM module")
    sensor_model: str = Field(default="TGAM1/NeuroSky", description="Sensor hardware identifier")
    expected_sampling_rate: float = Field(default=512.0, description="Nominal sampling rate in Hz")
    poor_signal_threshold: int = Field(default=50, description="Max acceptable ThinkGear poor_signal (0=best, 200=no contact)")

    # Signal Processing Settings
    bandpass_low_hz: float = Field(default=1.0, ge=0.1, le=20.0)
    bandpass_high_hz: float = Field(default=40.0, ge=10.0, le=100.0)
    filter_order: int = Field(default=4, ge=2, le=8)
    notch_freq_hz: float = Field(default=50.0, description="Powerline notch frequency (50 Hz in Thailand/EU, 60 Hz US)")
    notch_quality: float = Field(default=30.0, ge=5.0, le=60.0)
    artifact_amplitude_uv: float = Field(default=1500.0, description="Absolute raw/filtered threshold for spike/blink artifact")

    # Segmentation & Inference Settings
    window_seconds: float = Field(default=4.0, ge=1.0, le=10.0)
    window_overlap: float = Field(default=0.5, ge=0.0, le=0.9)
    confidence_threshold: float = Field(default=0.65, ge=0.5, le=0.99)
    smoothing_windows: int = Field(default=3, ge=1, le=10, description="Majority/average smoothing window count")
    active_model_name: str = Field(default="emotion_model.pkl")

    # Server Settings
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)


def load_settings() -> SystemSettings:
    """Load persisted settings from JSON or return defaults."""
    ensure_directories()
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            return SystemSettings(**data)
        except Exception as exc:
            logging.getLogger("tgam_ai").warning("Failed to load settings file, using defaults: %s", exc)
    settings = SystemSettings()
    save_settings(settings)
    return settings


def save_settings(settings: SystemSettings) -> SystemSettings:
    """Persist settings to JSON file."""
    ensure_directories()
    SETTINGS_FILE.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    return settings


def update_settings(patch: Dict[str, Any]) -> SystemSettings:
    """Update specific fields of the persisted settings."""
    current = load_settings().model_dump()
    for key, value in patch.items():
        if value is not None and key in current:
            current[key] = value
    updated = SystemSettings(**current)
    return save_settings(updated)
