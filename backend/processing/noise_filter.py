"""Causal (real-time) and Offline EEG Noise Filtering Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos


@dataclass
class FilterConfig:
    """DSP filter parameters validated against actual sampling rate."""

    sampling_rate: float = 512.0
    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 40.0
    filter_order: int = 4
    notch_freq_hz: float = 50.0
    notch_quality: float = 30.0
    baseline_correction: bool = True


class EEGNoiseFilter:
    """Single-channel EEG filter supporting both Causal (real-time) and Offline modes.

    Note: Zero-phase filtering (sosfiltfilt) uses future samples and is strictly
    restricted to offline analysis. Real-time prediction uses causal IIR (sosfilt)
    with persistent state (zi) to avoid future-data leakage and edge transients.
    """

    def __init__(self, config: Optional[FilterConfig] = None) -> None:
        self.config = config or FilterConfig()
        self._sos_bandpass: Optional[np.ndarray] = None
        self._sos_notch: Optional[np.ndarray] = None
        self._zi_bandpass: Optional[np.ndarray] = None
        self._zi_notch: Optional[np.ndarray] = None
        self._design_filters()

    def _design_filters(self) -> None:
        fs = float(self.config.sampling_rate)
        nyquist = fs / 2.0
        if fs <= 0:
            raise ValueError(f"Sampling rate must be positive, got {fs}")

        low = max(0.05, min(self.config.bandpass_low_hz, nyquist * 0.45))
        high = min(self.config.bandpass_high_hz, nyquist * 0.90)
        if low >= high:
            raise ValueError(
                f"Invalid bandpass range [{low}, {high}] Hz for sampling rate {fs} Hz"
            )

        self._sos_bandpass = butter(
            self.config.filter_order,
            [low, high],
            btype="bandpass",
            fs=fs,
            output="sos",
        )

        # Design 50 Hz (or configured) notch only if below Nyquist
        if 1.0 < self.config.notch_freq_hz < nyquist * 0.95:
            b_notch, a_notch = iirnotch(
                w0=self.config.notch_freq_hz,
                Q=self.config.notch_quality,
                fs=fs,
            )
            self._sos_notch = tf2sos(b_notch, a_notch)
        else:
            self._sos_notch = None

        self.reset_state()

    def reset_state(self) -> None:
        """Reset causal filter states for a new streaming session."""
        if self._sos_bandpass is not None:
            self._zi_bandpass = sosfilt_zi(self._sos_bandpass) * 0.0
        if self._sos_notch is not None:
            self._zi_notch = sosfilt_zi(self._sos_notch) * 0.0

    def filter_causal(self, signal: np.ndarray) -> np.ndarray:
        """Apply causal filtering (safe for real-time streaming without future lookahead)."""
        x = np.asarray(signal, dtype=np.float64)
        if x.size == 0:
            return x

        if self.config.baseline_correction:
            x = x - np.mean(x)

        if self._sos_notch is not None and self._zi_notch is not None:
            x, self._zi_notch = sosfilt(self._sos_notch, x, zi=self._zi_notch)

        if self._sos_bandpass is not None and self._zi_bandpass is not None:
            x, self._zi_bandpass = sosfilt(self._sos_bandpass, x, zi=self._zi_bandpass)

        return x

    def filter_offline(self, signal: np.ndarray, zero_phase: bool = False) -> np.ndarray:
        """Filter a complete offline segment.

        Defaults to causal filtering (zero_phase=False) so offline training matches
        real-time Raspberry Pi inference identically. Set zero_phase=True only for
        visual inspection/offline comparison.
        """
        x = np.asarray(signal, dtype=np.float64)
        if x.size == 0:
            return x

        if self.config.baseline_correction:
            x = x - np.mean(x)

        if not zero_phase:
            zi_n = sosfilt_zi(self._sos_notch) * x[0] if self._sos_notch is not None else None
            if self._sos_notch is not None and zi_n is not None:
                x, _ = sosfilt(self._sos_notch, x, zi=zi_n)
            if self._sos_bandpass is not None:
                zi_bp = sosfilt_zi(self._sos_bandpass) * x[0]
                x, _ = sosfilt(self._sos_bandpass, x, zi=zi_bp)
            return x

        # Zero-phase offline filtering (requires sufficient padding length)
        min_len = 3 * max(
            self._sos_bandpass.shape[0] * 2 if self._sos_bandpass is not None else 6,
            6,
        )
        if x.size <= min_len:
            return self.filter_offline(x, zero_phase=False)

        if self._sos_notch is not None:
            x = sosfiltfilt(self._sos_notch, x)
        if self._sos_bandpass is not None:
            x = sosfiltfilt(self._sos_bandpass, x)
        return x
