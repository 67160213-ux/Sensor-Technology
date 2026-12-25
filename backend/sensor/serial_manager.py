"""Cross-platform Serial / Bluetooth RFCOMM Port Manager for TGAM."""

from __future__ import annotations

import glob
import logging
import platform
from dataclasses import dataclass
from typing import List, Optional

try:
    import serial
    import serial.tools.list_ports
    PYSERIAL_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully when pyserial not installed
    serial = None  # type: ignore
    PYSERIAL_AVAILABLE = False

logger = logging.getLogger("tgam_ai.serial")


@dataclass
class SerialPortInfo:
    """Metadata describing a discovered serial/Bluetooth port."""

    device: str
    description: str
    hwid: str
    platform: str


class SerialManager:
    """Manages low-level serial port discovery and byte I/O."""

    def __init__(self) -> None:
        self._serial: Optional["serial.Serial"] = None
        self.port: Optional[str] = None
        self.baud_rate: Optional[int] = None

    @staticmethod
    def list_available_ports() -> List[SerialPortInfo]:
        """List serial ports across Windows (COM*) and Linux/RPi (/dev/ttyUSB*, /dev/ttyACM*, /dev/rfcomm*)."""
        sys_name = platform.system()
        discovered: List[SerialPortInfo] = []
        seen = set()

        if PYSERIAL_AVAILABLE:
            for p in serial.tools.list_ports.comports():
                discovered.append(
                    SerialPortInfo(
                        device=p.device,
                        description=p.description or "Serial Device",
                        hwid=p.hwid or "",
                        platform=sys_name,
                    )
                )
                seen.add(p.device)

        # Explicitly check Linux / Raspberry Pi device nodes (including Bluetooth RFCOMM & GPIO UART)
        if sys_name.lower() == "linux":
            patterns = (
                "/dev/ttyUSB*",
                "/dev/ttyACM*",
                "/dev/rfcomm*",
                "/dev/serial0",
                "/dev/ttyAMA*",
            )
            for pattern in patterns:
                for path in sorted(glob.glob(pattern)):
                    if path not in seen:
                        discovered.append(
                            SerialPortInfo(
                                device=path,
                                description="Linux Serial/Bluetooth Device",
                                hwid="",
                                platform=sys_name,
                            )
                        )
                        seen.add(path)

        return discovered

    @property
    def is_open(self) -> bool:
        return bool(self._serial is not None and self._serial.is_open)

    def connect(self, port: str, baud_rate: int, timeout: float = 0.2) -> None:
        """Open a serial connection to the specified port and baud rate."""
        if not PYSERIAL_AVAILABLE:
            raise RuntimeError(
                "pyserial is not installed. Run: pip install pyserial"
            )

        if self.is_open:
            self.disconnect()

        target_port = port
        if port.upper() == "AUTO":
            ports = self.list_available_ports()
            if not ports:
                raise ConnectionError("No serial or Bluetooth COM ports found.")
            target_port = ports[0].device
            logger.info("AUTO selected serial port: %s", target_port)

        self._serial = serial.Serial(
            port=target_port,
            baudrate=baud_rate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=timeout,
        )
        self.port = target_port
        self.baud_rate = baud_rate
        logger.info("Connected to TGAM serial port %s @ %d bps", target_port, baud_rate)

    def disconnect(self) -> None:
        """Close the active serial connection."""
        if self._serial is not None:
            try:
                if self._serial.is_open:
                    self._serial.close()
                    logger.info("Disconnected from serial port %s", self.port)
            finally:
                self._serial = None
                self.port = None
                self.baud_rate = None

    def read_bytes(self, max_bytes: int = 1024) -> bytes:
        """Read available bytes from the serial port without blocking excessively."""
        if not self.is_open or self._serial is None:
            return b""
        waiting = self._serial.in_waiting
        to_read = max(1, min(waiting, max_bytes)) if waiting > 0 else 1
        return self._serial.read(to_read)
