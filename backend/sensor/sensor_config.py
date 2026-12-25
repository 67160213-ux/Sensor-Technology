"""Sensor configuration and ThinkGear protocol constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ThinkGear Binary Protocol Sync & Data Codes
SYNC_BYTE = 0xAA
EXCODE_BYTE = 0x55

CODE_BATTERY = 0x01
CODE_POOR_SIGNAL = 0x02
CODE_HEART_RATE = 0x03
CODE_ATTENTION = 0x04
CODE_MEDITATION = 0x05
CODE_8BIT_RAW = 0x06
CODE_RAW_MARKER = 0x07

CODE_RAW_WAVE = 0x80       # 2-byte signed big-endian (-32768 to 32767)
CODE_EEG_POWER = 0x81      # Legacy 32-byte float band power
CODE_ASIC_EEG_POWER = 0x83 # 24-byte (8 x 3-byte unsigned big-endian)

EEG_BAND_NAMES = (
    "delta",
    "theta",
    "low_alpha",
    "high_alpha",
    "low_beta",
    "high_beta",
    "low_gamma",
    "mid_gamma",
)

COMMON_TGAM_BAUD_RATES: List[int] = [57600, 115200, 9600, 38400, 19200]


@dataclass
class SensorConfig:
    """Configuration for connecting to a physical TGAM sensor."""

    port: str = "AUTO"
    baud_rate: int = 57600
    sensor_model: str = "TGAM1/NeuroSky"
    expected_sampling_rate: float = 512.0
    read_timeout_sec: float = 0.2
    reconnect_interval_sec: float = 2.0
    poor_signal_threshold: int = 50
    probe_baud_rates: List[int] = field(default_factory=lambda: list(COMMON_TGAM_BAUD_RATES))
