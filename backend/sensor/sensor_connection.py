"""High-level TGAM Sensor Connection with real-time packet streaming and health metrics."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable, Deque, Dict, List, Optional

from backend.sensor.sensor_config import SensorConfig
from backend.sensor.serial_manager import SerialManager, SerialPortInfo
from backend.sensor.thinkgear_parser import ThinkGearPacket, ThinkGearParser

logger = logging.getLogger("tgam_ai.connection")


@dataclass
class SensorStatus:
    """Snapshot of current TGAM sensor connection and signal health."""

    connected: bool
    port: Optional[str]
    baud_rate: Optional[int]
    sensor_model: str
    poor_signal: int
    signal_quality_label: str
    attention: int
    meditation: int
    packets_parsed: int
    checksum_errors: int
    raw_samples_parsed: int
    measured_sampling_rate: float
    last_packet_age_sec: Optional[float]
    last_error: Optional[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def classify_poor_signal(poor_signal: int, threshold: int = 50) -> str:
    """Map ThinkGear poor_signal (0-200) to human-readable quality label."""
    if poor_signal == 0:
        return "GOOD"
    if poor_signal <= threshold:
        return "FAIR"
    if poor_signal < 200:
        return "POOR"
    return "NO_CONTACT"


class SensorConnection:
    """Manages background TGAM acquisition, packet parsing, and subscriber callbacks."""

    def __init__(self, config: Optional[SensorConfig] = None) -> None:
        self.config = config or SensorConfig()
        self.serial_manager = SerialManager()
        self.parser = ThinkGearParser()

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._poor_signal: int = 200
        self._attention: int = 0
        self._meditation: int = 0
        self._eeg_bands: Dict[str, int] = {}
        self._last_packet_ts: Optional[float] = None
        self._last_error: Optional[str] = None

        self._raw_timestamps: Deque[float] = deque(maxlen=2048)
        self._subscribers: List[Callable[[ThinkGearPacket], None]] = []

    def list_ports(self) -> List[SerialPortInfo]:
        return self.serial_manager.list_available_ports()

    def subscribe(self, callback: Callable[[ThinkGearPacket], None]) -> None:
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[ThinkGearPacket], None]) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    @property
    def is_connected(self) -> bool:
        return self.serial_manager.is_open and not self._stop_event.is_set()

    def connect(self, port: Optional[str] = None, baud_rate: Optional[int] = None) -> SensorStatus:
        """Connect to physical TGAM hardware and start acquisition thread."""
        with self._lock:
            target_port = port or self.config.port
            target_baud = baud_rate or self.config.baud_rate
            self.disconnect()

            self.parser.reset()
            self._raw_timestamps.clear()
            self._last_error = None
            self._poor_signal = 200

            try:
                self.serial_manager.connect(
                    port=target_port,
                    baud_rate=target_baud,
                    timeout=self.config.read_timeout_sec,
                )
            except Exception as exc:
                self._last_error = str(exc)
                logger.error("TGAM connection failed: %s", exc)
                raise

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._read_loop,
                name="TGAMReaderThread",
                daemon=True,
            )
            self._thread.start()
            return self.get_status()

    def disconnect(self) -> None:
        """Stop background reader thread and close serial port."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.serial_manager.disconnect()

    def _read_loop(self) -> None:
        logger.info("TGAM reader loop started.")
        while not self._stop_event.is_set():
            try:
                chunk = self.serial_manager.read_bytes(1024)
                if not chunk:
                    continue
                now = time.time()
                packets = self.parser.feed(chunk, arrival_ts=now)
                if packets:
                    self._handle_packets(packets)
            except Exception as exc:
                self._last_error = str(exc)
                logger.error("Error in TGAM read loop: %s", exc)
                break
        logger.info("TGAM reader loop stopped.")

    def _handle_packets(self, packets: List[ThinkGearPacket]) -> None:
        with self._lock:
            callbacks = list(self._subscribers)
            for pkt in packets:
                self._last_packet_ts = pkt.timestamp
                if pkt.poor_signal is not None:
                    self._poor_signal = pkt.poor_signal
                if pkt.attention is not None:
                    self._attention = pkt.attention
                if pkt.meditation is not None:
                    self._meditation = pkt.meditation
                if pkt.eeg_bands is not None:
                    self._eeg_bands = pkt.eeg_bands
                if pkt.raw_eeg is not None:
                    self._raw_timestamps.append(pkt.timestamp)

        for pkt in packets:
            for cb in callbacks:
                try:
                    cb(pkt)
                except Exception as exc:
                    logger.warning("Subscriber callback error: %s", exc)

    def get_measured_sampling_rate(self) -> float:
        """Estimate actual raw EEG sampling rate from recent packet arrival timestamps."""
        with self._lock:
            if len(self._raw_timestamps) < 10:
                return 0.0
            elapsed = self._raw_timestamps[-1] - self._raw_timestamps[0]
            if elapsed <= 0.0:
                return 0.0
            return round((len(self._raw_timestamps) - 1) / elapsed, 2)

    def get_status(self) -> SensorStatus:
        with self._lock:
            age = (
                round(time.time() - self._last_packet_ts, 2)
                if self._last_packet_ts is not None
                else None
            )
            return SensorStatus(
                connected=self.serial_manager.is_open,
                port=self.serial_manager.port,
                baud_rate=self.serial_manager.baud_rate,
                sensor_model=self.config.sensor_model,
                poor_signal=self._poor_signal,
                signal_quality_label=classify_poor_signal(
                    self._poor_signal, self.config.poor_signal_threshold
                ),
                attention=self._attention,
                meditation=self._meditation,
                packets_parsed=self.parser.packets_parsed,
                checksum_errors=self.parser.checksum_errors,
                raw_samples_parsed=self.parser.raw_samples_parsed,
                measured_sampling_rate=self.get_measured_sampling_rate(),
                last_packet_age_sec=age,
                last_error=self._last_error,
            )

    @staticmethod
    def probe_baud_rate(port: str, baud_rates: Optional[List[int]] = None, duration_sec: float = 2.0) -> Dict[str, object]:
        """Probe candidate baud rates on a real TGAM port and report valid packet statistics."""
        candidates = baud_rates or [57600, 115200, 9600, 38400]
        results = []
        sm = SerialManager()

        for baud in candidates:
            parser = ThinkGearParser()
            try:
                sm.connect(port=port, baud_rate=baud, timeout=0.1)
                deadline = time.time() + duration_sec
                while time.time() < deadline:
                    data = sm.read_bytes(1024)
                    if data:
                        parser.feed(data)
                sm.disconnect()
                results.append(
                    {
                        "baud_rate": baud,
                        "packets_parsed": parser.packets_parsed,
                        "raw_samples_parsed": parser.raw_samples_parsed,
                        "checksum_errors": parser.checksum_errors,
                        "has_raw_eeg": parser.raw_samples_parsed > 0,
                    }
                )
            except Exception as exc:
                sm.disconnect()
                results.append({"baud_rate": baud, "error": str(exc)})

        best = max(
            (r for r in results if "packets_parsed" in r),
            key=lambda r: (r["raw_samples_parsed"], r["packets_parsed"]),
            default=None,
        )
        return {"port": port, "results": results, "recommended": best}
