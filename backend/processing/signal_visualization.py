"""Headless-safe Signal Visualization for comparing Raw, Filtered, and Artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_signal_comparison(
    raw_eeg: np.ndarray,
    filtered_eeg: np.ndarray,
    sampling_rate: float,
    output_path: Path,
    poor_signal: Optional[np.ndarray] = None,
    title: str = "TGAM EEG Signal Processing Comparison",
) -> Path:
    """Save a 3-panel PNG comparing Raw EEG, Filtered EEG, and Noise/Signal Quality."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(raw_eeg), len(filtered_eeg))
    t = np.arange(n) / max(sampling_rate, 1.0)
    raw = np.asarray(raw_eeg[:n], dtype=np.float64)
    filt = np.asarray(filtered_eeg[:n], dtype=np.float64)
    removed_noise = (raw - np.mean(raw)) - filt

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axes[0].plot(t, raw, color="#94a3b8", linewidth=0.8, label="Raw EEG")
    axes[0].set_ylabel("Raw (ADC)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(t, filt, color="#10b981", linewidth=0.9, label="Filtered EEG (1-40 Hz + 50 Hz Notch)")
    axes[1].set_ylabel("Filtered")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)

    axes[2].plot(t, removed_noise, color="#ef4444", linewidth=0.7, alpha=0.8, label="Removed Noise / Drift")
    if poor_signal is not None and len(poor_signal) >= n:
        ax2_twin = axes[2].twinx()
        ax2_twin.plot(t, poor_signal[:n], color="#f59e0b", linewidth=1.0, linestyle="--", label="Poor Signal")
        ax2_twin.set_ylabel("Poor Signal (0-200)")
        ax2_twin.set_ylim(-5, 210)
    axes[2].set_ylabel("Noise")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].legend(loc="upper left")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
