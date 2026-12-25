"""Shared application state container initialized at FastAPI startup."""

from __future__ import annotations

import threading
from typing import Any, Dict

from backend.ai.prediction_manager import PredictionManager
from backend.collection.recording_manager import RecordingManager
from backend.config import SystemSettings, load_settings
from backend.database import init_db
from backend.sensor.sensor_config import SensorConfig
from backend.sensor.sensor_connection import SensorConnection
from backend.websocket.manager import WebSocketManager


class AppState:
    """Holds singleton service instances for API routes and WebSocket handlers."""

    def __init__(self) -> None:
        init_db()
        self.settings: SystemSettings = load_settings()
        self.ws_manager = WebSocketManager()
        self.sensor = SensorConnection(
            SensorConfig(
                port=self.settings.serial_port,
                baud_rate=self.settings.baud_rate,
                sensor_model=self.settings.sensor_model,
                expected_sampling_rate=self.settings.expected_sampling_rate,
                poor_signal_threshold=self.settings.poor_signal_threshold,
            )
        )
        self.recording = RecordingManager(self.sensor)
        self.prediction = PredictionManager(self.sensor, self.ws_manager, self.settings)

        self.training_lock = threading.Lock()
        self.training_status: Dict[str, Any] = {
            "status": "idle",
            "message": "Ready",
            "progress": 0.0,
            "result": None,
            "error": None,
        }


app_state = AppState()
