"""CLI Tool to inspect Serial/Bluetooth ports and verify physical TGAM packets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.sensor.sensor_connection import SensorConnection
from backend.sensor.serial_manager import SerialManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify TGAM Sensor Connection & Baud Rate")
    parser.add_argument("--port", default=None, help="Specific serial port (e.g. COM3, /dev/ttyUSB0, /dev/rfcomm0)")
    parser.add_argument("--baud", type=int, default=None, help="Fixed baud rate to test (e.g. 57600)")
    parser.add_argument("--probe", action="store_true", help="Probe common baud rates automatically")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds to listen")
    args = parser.parse_args()

    ports = SerialManager.list_available_ports()
    print("=== Discovered Serial / Bluetooth Ports ===")
    if not ports:
        print("No serial ports found.")
        return
    for idx, p in enumerate(ports, start=1):
        print(f"  [{idx}] {p.device} - {p.description} ({p.platform})")

    target_port = args.port or ports[0].device

    if args.probe or args.baud is None:
        print(f"\n=== Probing Baud Rates on {target_port} ===")
        result = SensorConnection.probe_baud_rate(target_port, duration_sec=2.0)
        print(json.dumps(result, indent=2))
        return

    print(f"\n=== Listening on {target_port} @ {args.baud} bps for {args.duration}s ===")
    conn = SensorConnection()
    conn.connect(port=target_port, baud_rate=args.baud)
    time.sleep(args.duration)
    status = conn.get_status()
    conn.disconnect()
    print(json.dumps(status.to_dict(), indent=2))


if __name__ == "__main__":
    main()
