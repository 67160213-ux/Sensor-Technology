"""ThinkGear Binary Protocol Parser for NeuroSky TGAM sensors."""

from __future__ import annotations

import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from backend.sensor.sensor_config import (
    CODE_ASIC_EEG_POWER,
    CODE_ATTENTION,
    CODE_MEDITATION,
    CODE_POOR_SIGNAL,
    CODE_RAW_WAVE,
    EEG_BAND_NAMES,
    EXCODE_BYTE,
    SYNC_BYTE,
)

logger = logging.getLogger("tgam_ai.parser")


@dataclass
class ThinkGearPacket:
    """Decoded ThinkGear packet with real reception timestamp."""

    timestamp: float
    raw_eeg: Optional[int] = None
    poor_signal: Optional[int] = None
    attention: Optional[int] = None
    meditation: Optional[int] = None
    eeg_bands: Optional[Dict[str, int]] = None
    valid_checksum: bool = True


class ThinkGearParser:
    """Streaming state-machine parser for ThinkGear binary frames.

    Frame layout:
        [0xAA] [0xAA] [PLENGTH] [PAYLOAD (PLENGTH bytes)] [CHKSUM]
    Checksum:
        (~sum(PAYLOAD)) & 0xFF
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.packets_parsed: int = 0
        self.checksum_errors: int = 0
        self.raw_samples_parsed: int = 0

    def reset(self) -> None:
        """Clear internal byte buffer and counters."""
        self._buffer.clear()
        self.packets_parsed = 0
        self.checksum_errors = 0
        self.raw_samples_parsed = 0

    def feed(self, data: bytes, arrival_ts: Optional[float] = None) -> List[ThinkGearPacket]:
        """Feed incoming serial bytes and return all complete decoded packets."""
        if not data:
            return []

        base_ts = arrival_ts if arrival_ts is not None else time.time()
        self._buffer.extend(data)
        packets: List[ThinkGearPacket] = []

        while len(self._buffer) >= 4:
            # Find double sync header 0xAA 0xAA
            sync_idx = self._find_sync_index()
            if sync_idx < 0:
                # Keep last byte if it is 0xAA in case next chunk starts with 0xAA
                if self._buffer and self._buffer[-1] == SYNC_BYTE:
                    self._buffer = bytearray([SYNC_BYTE])
                else:
                    self._buffer.clear()
                break

            if sync_idx > 0:
                del self._buffer[:sync_idx]

            if len(self._buffer) < 4:
                break

            plength = self._buffer[2]
            if plength == SYNC_BYTE:
                # Extra sync byte; shift by 1 and re-align
                del self._buffer[0]
                continue
            if plength > 169:
                # Invalid ThinkGear PLENGTH (>169 is reserved/invalid)
                del self._buffer[:2]
                continue

            total_len = 3 + plength + 1
            if len(self._buffer) < total_len:
                break

            payload = bytes(self._buffer[3 : 3 + plength])
            checksum = self._buffer[3 + plength]
            del self._buffer[:total_len]

            expected_checksum = (~sum(payload)) & 0xFF
            if checksum != expected_checksum:
                self.checksum_errors += 1
                logger.debug(
                    "ThinkGear checksum mismatch: got=0x%02X expected=0x%02X",
                    checksum,
                    expected_checksum,
                )
                continue

            pkt = self._parse_payload(payload, base_ts)
            self.packets_parsed += 1
            if pkt.raw_eeg is not None:
                self.raw_samples_parsed += 1
            packets.append(pkt)

        return packets

    def _find_sync_index(self) -> int:
        for i in range(len(self._buffer) - 1):
            if self._buffer[i] == SYNC_BYTE and self._buffer[i + 1] == SYNC_BYTE:
                return i
        return -1

    def _parse_payload(self, payload: bytes, timestamp: float) -> ThinkGearPacket:
        pkt = ThinkGearPacket(timestamp=timestamp)
        idx = 0
        length = len(payload)

        while idx < length:
            # Skip extended code bytes (0x55)
            while idx < length and payload[idx] == EXCODE_BYTE:
                idx += 1
            if idx >= length:
                break

            code = payload[idx]
            idx += 1

            if code >= 0x80:
                if idx >= length:
                    break
                vlength = payload[idx]
                idx += 1
                if idx + vlength > length:
                    break
                value_bytes = payload[idx : idx + vlength]
                idx += vlength

                if code == CODE_RAW_WAVE and vlength == 2:
                    (raw_val,) = struct.unpack(">h", value_bytes)
                    pkt.raw_eeg = int(raw_val)
                elif code == CODE_ASIC_EEG_POWER and vlength == 24:
                    bands: Dict[str, int] = {}
                    for b_idx, name in enumerate(EEG_BAND_NAMES):
                        chunk = value_bytes[b_idx * 3 : (b_idx + 1) * 3]
                        bands[name] = int.from_bytes(chunk, byteorder="big", signed=False)
                    pkt.eeg_bands = bands
            else:
                if idx >= length:
                    break
                val = payload[idx]
                idx += 1

                if code == CODE_POOR_SIGNAL:
                    pkt.poor_signal = int(val)
                elif code == CODE_ATTENTION:
                    pkt.attention = int(val)
                elif code == CODE_MEDITATION:
                    pkt.meditation = int(val)

        return pkt
