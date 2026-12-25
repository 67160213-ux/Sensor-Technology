"""Time-domain and Frequency-domain EEG Feature Extraction."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import welch

EEG_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

FEATURE_COLUMNS: List[str] = [
    # Time Domain (11)
    "mean",
    "std",
    "var",
    "rms",
    "min",
    "max",
    "peak_to_peak",
    "zero_crossing_rate",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    # Frequency Domain (14)
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "delta_rel_power",
    "theta_rel_power",
    "alpha_rel_power",
    "beta_rel_power",
    "gamma_rel_power",
    "total_psd_power",
    "spectral_entropy",
    "alpha_beta_ratio",
    "theta_beta_ratio",
]


def _hjorth_parameters(x: np.ndarray) -> Tuple[float, float, float]:
    """Compute Hjorth Activity, Mobility, and Complexity."""
    if x.size < 3:
        return 0.0, 0.0, 0.0
    var_0 = float(np.var(x))
    dx = np.diff(x)
    var_1 = float(np.var(dx))
    ddx = np.diff(dx)
    var_2 = float(np.var(ddx))

    activity = var_0
    mobility = float(np.sqrt(var_1 / var_0)) if var_0 > 1e-12 else 0.0
    if var_1 > 1e-12 and mobility > 1e-12:
        complexity = float(np.sqrt(var_2 / var_1) / mobility)
    else:
        complexity = 0.0
    return activity, mobility, complexity


def extract_features(signal: np.ndarray, sampling_rate: float = 512.0) -> Dict[str, float]:
    """Extract deterministic Time-Domain and Welch PSD Frequency-Domain features."""
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 8:
        return {col: 0.0 for col in FEATURE_COLUMNS}

    # --- Time Domain ---
    mean_val = float(np.mean(x))
    std_val = float(np.std(x))
    var_val = float(np.var(x))
    rms_val = float(np.sqrt(np.mean(x ** 2)))
    min_val = float(np.min(x))
    max_val = float(np.max(x))
    ptp_val = float(max_val - min_val)

    centered = x - mean_val
    zero_crossings = float(np.sum(np.diff(np.signbit(centered)))) / max(1, x.size - 1)
    h_act, h_mob, h_comp = _hjorth_parameters(centered)

    # --- Frequency Domain (Welch PSD) ---
    fs = float(sampling_rate)
    nyquist = fs / 2.0
    nperseg = min(x.size, max(64, int(fs * 2)))
    freqs, psd = welch(centered, fs=fs, nperseg=nperseg)

    # Integrate PSD across valid bands below Nyquist
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_power = float(np.sum(psd) * df)
    eps = 1e-12

    band_powers: Dict[str, float] = {}
    for band_name, (low_hz, high_hz) in EEG_BANDS.items():
        eff_high = min(high_hz, nyquist * 0.98)
        if low_hz >= eff_high:
            band_powers[band_name] = 0.0
            continue
        mask = (freqs >= low_hz) & (freqs < eff_high)
        band_powers[band_name] = float(np.sum(psd[mask]) * df) if np.any(mask) else 0.0

    psd_sum = float(np.sum(psd))
    if psd_sum > eps:
        psd_norm = psd / psd_sum
        psd_norm = psd_norm[psd_norm > 0]
        spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm)) / max(1.0, np.log2(len(psd))))
    else:
        spectral_entropy = 0.0

    denom_total = max(total_power, eps)
    alpha_beta_ratio = float(band_powers["alpha"] / max(band_powers["beta"], eps))
    theta_beta_ratio = float(band_powers["theta"] / max(band_powers["beta"], eps))

    return {
        "mean": mean_val,
        "std": std_val,
        "var": var_val,
        "rms": rms_val,
        "min": min_val,
        "max": max_val,
        "peak_to_peak": ptp_val,
        "zero_crossing_rate": zero_crossings,
        "hjorth_activity": h_act,
        "hjorth_mobility": h_mob,
        "hjorth_complexity": h_comp,
        "delta_power": band_powers["delta"],
        "theta_power": band_powers["theta"],
        "alpha_power": band_powers["alpha"],
        "beta_power": band_powers["beta"],
        "gamma_power": band_powers["gamma"],
        "delta_rel_power": band_powers["delta"] / denom_total,
        "theta_rel_power": band_powers["theta"] / denom_total,
        "alpha_rel_power": band_powers["alpha"] / denom_total,
        "beta_rel_power": band_powers["beta"] / denom_total,
        "gamma_rel_power": band_powers["gamma"] / denom_total,
        "total_psd_power": total_power,
        "spectral_entropy": spectral_entropy,
        "alpha_beta_ratio": alpha_beta_ratio,
        "theta_beta_ratio": theta_beta_ratio,
    }


def features_to_vector(features: Dict[str, float], columns: List[str] | None = None) -> np.ndarray:
    """Convert feature dict into a 1D numpy array in exact column order."""
    cols = columns or FEATURE_COLUMNS
    return np.array([float(features.get(c, 0.0)) for c in cols], dtype=np.float64)
