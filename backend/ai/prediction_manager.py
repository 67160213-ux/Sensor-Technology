"""Prediction Manager: coordinates real-time inference, DB logging, and WebSocket events."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from backend.ai.model_loader import ModelLoader
from backend.ai.realtime_predictor import RealtimePredictor
from backend.config import SystemSettings, load_settings
from backend.database import get_connection
from backend.sensor.sensor_connection import SensorConnection
from backend.websocket.manager import WebSocketManager

logger = logging.getLogger("tgam_ai.prediction_manager")


class PredictionManager:
    """Manages live emotion prediction lifecycle and broadcasts updates to WebSocket clients."""

    def __init__(
        self,
        sensor: SensorConnection,
        ws_manager: WebSocketManager,
        settings: Optional[SystemSettings] = None,
    ) -> None:
        self.sensor = sensor
        self.ws_manager = ws_manager
        self.settings = settings or load_settings()
        self.model_loader = ModelLoader()
        self.model_loader.load()

        self.predictor = RealtimePredictor(self.model_loader, self.settings)
        self.predictor.set_callbacks(
            on_prediction=self._handle_prediction,
            on_eeg_sample=self._handle_eeg_sample,
        )

        self._lock = threading.Lock()
        self.is_running: bool = False
        self.latest_prediction: Optional[Dict[str, Any]] = None
        self._history: Deque[Dict[str, Any]] = deque(maxlen=100)
        self._eeg_batch: List[Dict[str, Any]] = []
        self._last_eeg_flush: float = time.monotonic()

    def reload_model(self) -> bool:
        bundle = self.model_loader.load()
        self.predictor.reconfigure(self.settings)
        return bundle is not None

    def update_settings(self, settings: SystemSettings) -> None:
        self.settings = settings
        self.predictor.reconfigure(settings)

    def start(self, participant_id: str = "NEW001") -> Dict[str, Any]:
        if self.model_loader.bundle is None:
            if not self.reload_model():
                raise RuntimeError("No trained model available. Train or export a model first.")
        self.predictor.participant_id = participant_id.strip().upper() or "NEW001"
        if not self.is_running:
            self.sensor.subscribe(self.predictor.on_packet)
            self.is_running = True
            logger.info("Started real-time prediction for %s", self.predictor.participant_id)
        return {"running": True, "participant_id": self.predictor.participant_id}

    def stop(self) -> Dict[str, Any]:
        if self.is_running:
            self.sensor.unsubscribe(self.predictor.on_packet)
            self.is_running = False
            logger.info("Stopped real-time prediction.")
        return {"running": False}

    def _handle_eeg_sample(self, sample: Dict[str, Any]) -> None:
        batch_to_send: Optional[List[Dict[str, Any]]] = None
        with self._lock:
            self._eeg_batch.append(sample)
            now = time.monotonic()
            # Batch ~20 Hz to WebSocket so Raspberry Pi & browser stay smooth
            if len(self._eeg_batch) >= 25 or (now - self._last_eeg_flush) >= 0.05:
                batch_to_send = self._eeg_batch
                self._eeg_batch = []
                self._last_eeg_flush = now

        if batch_to_send:
            self.ws_manager.broadcast_threadsafe(
                {"type": "eeg_stream", "samples": batch_to_send}
            )

    def _handle_prediction(self, result: Dict[str, Any]) -> None:
        with self._lock:
            self.latest_prediction = result
            self._history.appendleft(result)

        try:
            with get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO prediction_logs
                    (participant_id, timestamp, prediction, confidence, signal_quality, poor_signal, model_name)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result["participant_id"],
                        result["timestamp"],
                        result["prediction"],
                        result["confidence"],
                        result["signal_quality"],
                        int(result["poor_signal"]),
                        result["model_name"],
                    ),
                )
        except Exception as exc:
            logger.warning("Failed to log prediction to SQLite: %s", exc)

        self.ws_manager.broadcast_threadsafe({"type": "prediction", "data": result})

    def get_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)[:limit]
