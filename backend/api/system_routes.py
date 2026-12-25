"""API routes for Raspberry Pi / Host System Health (CPU, RAM, Temperature, Disk)."""

from __future__ import annotations

import platform
import time

import psutil
from fastapi import APIRouter

router = APIRouter(prefix="/api/system", tags=["system"])

_BOOT_TIME = psutil.boot_time()


def _read_rpi_temperature_c() -> float | None:
    try:
        temps = psutil.sensors_temperatures()  # type: ignore[attr-defined]
        if temps:
            for entries in temps.values():
                if entries:
                    return round(float(entries[0].current), 1)
    except Exception:
        pass
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as f:
            return round(int(f.read().strip()) / 1000.0, 1)
    except Exception:
        return None


@router.get("/status")
def get_system_status():
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_percent": vm.percent,
        "ram_used_mb": round(vm.used / (1024 * 1024), 1),
        "ram_total_mb": round(vm.total / (1024 * 1024), 1),
        "disk_percent": disk.percent,
        "temperature_c": _read_rpi_temperature_c(),
        "uptime_sec": round(time.time() - _BOOT_TIME, 0),
    }
