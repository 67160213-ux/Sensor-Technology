"""Real-time streaming predictor processing incoming TGAM packets window-by-window."""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional

import numpy as np

from backend.ai.inference_pipeline import InferencePipeline
from backend.ai.model_loader import ModelLoader
from backend.config import SystemSettings
from backend.features.window_manager import StreamingWindowBuffer
from backend.processing.noise_filter import EEGNoiseFilter, FilterConfig
from backend.sensor.thinkgear_parser import ThinkGearPacket

logger = logging.getLogger("tgam_ai.realtime")


class RealtimePredictor:
    """Consumes ThinkGearPackets, applies causal DSP, and outputs window predictions."""

    def __init__(self, model_loader: ModelLoader, settings: SystemSettings) -> None:
        self.model_loader = model_loader
        self.settings = settings
        self._lock = threading.Lock()

        self.participant_id: str = "NEW001"
        self._latest_poor_signal: int = 200
        self._recent_probs: Deque[float] = deque(maxlen=max(1, settings.smoothing_windows))
        self._on_prediction: Optional[Callable[[Dict[str, Any]], None]] = None
        self._on_eeg_sample: Optional[Callable[[Dict[str, Any]], None]] = None

        self._rebuild_pipeline()

    def _rebuild_pipeline(self) -> None:
        fs = float(self.settings.expected_sampling_rate)
        self.eeg_filter = EEGNoiseFilter(
            FilterConfig(
                sampling_rate=fs,
                bandpass_low_hz=self.settings.bandpass_low_hz,
                bandpass_high_hz=self.settings.bandpass_high_hz,
                filter_order=self.settings.filter_order,
                notch_freq_hz=self.settings.notch_freq_hz,
                notch_quality=self.settings.notch_quality,
            )
        )
        self.window_buffer = StreamingWindowBuffer(
            sampling_rate=fs,
            window_seconds=self.settings.window_seconds,
            overlap=self.settings.window_overlap,
        )
        self._recent_probs = deque(maxlen=max(1, self.settings.smoothing_windows))
        self.pipeline = (
            InferencePipeline(self.model_loader.bundle, self.settings)
            if self.model_loader.bundle is not None
            else None
        )

    def reconfigure(self, settings: SystemSettings) -> None:
        with self._lock:
            self.settings = settings
            self._rebuild_pipeline()

    def set_callbacks(
        self,
        on_prediction: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_eeg_sample: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._on_prediction = on_prediction
        self._on_eeg_sample = on_eeg_sample

    def on_packet(self, pkt: ThinkGearPacket) -> None:
        """Process one incoming ThinkGearPacket from SensorConnection."""
        with self._lock:
            if pkt.poor_signal is not None:
                self._latest_poor_signal = pkt.poor_signal

            if pkt.raw_eeg is None:
                return

            raw_val = float(pkt.raw_eeg)
            filt_arr = self.eeg_filter.filter_causal(np.array([raw_val], dtype=np.float64))
            filt_val = float(filt_arr[0])

            if self._on_eeg_sample is not None:
                self._on_eeg_sample(
                    {
                        "timestamp": pkt.timestamp,
                        "raw_eeg": raw_val,
                        "filtered_eeg": round(filt_val, 3),
                        "poor_signal": self._latest_poor_signal,
                    }
                )

            window = self.window_buffer.push(filt_val, raw_val, self._latest_poor_signal)
            if window is None or self.pipeline is None:
                return

            filt_win, raw_win, poor_win = window
            result = self.pipeline.predict_window(
                filtered_eeg=filt_win,
                raw_eeg=raw_win,
                poor_signal_values=poor_win,
                sampling_rate=self.settings.expected_sampling_rate,
                participant_id=self.participant_id,
            )

            # Optional temporal smoothing across recent valid windows
            if result["prediction"] in ("POSITIVE", "NEGATIVE", "UNCERTAIN"):
                self._recent_probs.append(float(result["prob_positive"]))
                if len(self._recent_probs) > 1:
                    avg_pos = float(np.mean(self._recent_probs))
                    avg_neg = 1.0 - avg_pos
                    conf = max(avg_pos, avg_neg)
                    result["smoothed_confidence"] = round(conf, 4)
                    if conf < self.settings.confidence_threshold:
                        result["prediction"] = "UNCERTAIN"
                    elif avg_pos >= avg_neg:
                        result["prediction"] = "POSITIVE"
                    else:
                        result["prediction"] = "NEGATIVE"
                    result["confidence"] = round(conf, 4)

        if self._on_prediction is not None:
            self._on_prediction(result)
