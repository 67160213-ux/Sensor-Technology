"""Signal segmentation utilities (fixed-length sliding windows)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np


@dataclass
class WindowSlice:
    """One segmented window from a continuous EEG array."""

    window_index: int
    start_idx: int
    end_idx: int
    signal: np.ndarray
    raw_signal: Optional[np.ndarray] = None
    poor_signal: Optional[np.ndarray] = None


def segment_signal(
    filtered_signal: np.ndarray,
    sampling_rate: float,
    window_seconds: float = 4.0,
    overlap: float = 0.5,
    raw_signal: Optional[np.ndarray] = None,
    poor_signal: Optional[np.ndarray] = None,
) -> Iterator[WindowSlice]:
    """Yield sliding windows of shape (window_samples,) with configurable overlap."""
    n = len(filtered_signal)
    win_samples = max(16, int(round(window_seconds * sampling_rate)))
    step_samples = max(1, int(round(win_samples * (1.0 - overlap))))

    if n < win_samples:
        return

    win_idx = 0
    for start in range(0, n - win_samples + 1, step_samples):
        end = start + win_samples
        yield WindowSlice(
            window_index=win_idx,
            start_idx=start,
            end_idx=end,
            signal=filtered_signal[start:end],
            raw_signal=raw_signal[start:end] if raw_signal is not None else None,
            poor_signal=poor_signal[start:end] if poor_signal is not None else None,
        )
        win_idx += 1
