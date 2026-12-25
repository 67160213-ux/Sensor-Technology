"""Window manager for both offline dataset building and real-time streaming buffers."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np


class StreamingWindowBuffer:
    """Ring buffer accumulating real-time filtered EEG samples and poor_signal values."""

    def __init__(
        self,
        sampling_rate: float = 512.0,
        window_seconds: float = 4.0,
        overlap: float = 0.5,
    ) -> None:
        self.sampling_rate = float(sampling_rate)
        self.window_seconds = float(window_seconds)
        self.overlap = float(overlap)

        self.window_samples = max(32, int(round(self.sampling_rate * self.window_seconds)))
        self.step_samples = max(1, int(round(self.window_samples * (1.0 - self.overlap))))

        self._filtered_buf: Deque[float] = deque(maxlen=self.window_samples)
        self._raw_buf: Deque[float] = deque(maxlen=self.window_samples)
        self._poor_buf: Deque[int] = deque(maxlen=self.window_samples)
        self._samples_since_emit: int = 0

    def reset(self) -> None:
        self._filtered_buf.clear()
        self._raw_buf.clear()
        self._poor_buf.clear()
        self._samples_since_emit = 0

    def push(self, filtered_val: float, raw_val: float, poor_signal: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Append one sample; return (filtered, raw, poor_signal) arrays when step is reached."""
        self._filtered_buf.append(float(filtered_val))
        self._raw_buf.append(float(raw_val))
        self._poor_buf.append(int(poor_signal))
        self._samples_since_emit += 1

        if len(self._filtered_buf) < self.window_samples:
            return None
        if self._samples_since_emit < self.step_samples:
            return None

        self._samples_since_emit = 0
        return (
            np.array(self._filtered_buf, dtype=np.float64),
            np.array(self._raw_buf, dtype=np.float64),
            np.array(self._poor_buf, dtype=np.int32),
        )
