"""API routes for TGAM Sensor discovery, baud-rate probing, and connection."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.sensor.sensor_connection import SensorConnection
from backend.state import app_state

router = APIRouter(prefix="/api/sensor", tags=["sensor"])


class ConnectRequest(BaseModel):
    port: Optional[str] = None
    baud_rate: Optional[int] = None


class ProbeRequest(BaseModel):
    port: str
    baud_rates: Optional[List[int]] = None
    duration_sec: float = 2.0


@router.get("/ports")
def list_ports():
    ports = app_state.sensor.list_ports()
    return {
        "ports": [
            {
                "device": p.device,
                "description": p.description,
                "hwid": p.hwid,
                "platform": p.platform,
            }
            for p in ports
        ]
    }


@router.post("/probe")
def probe_baud_rate(req: ProbeRequest):
    if app_state.sensor.is_connected:
        raise HTTPException(status_code=400, detail="Disconnect sensor before probing baud rates.")
    return SensorConnection.probe_baud_rate(
        port=req.port,
        baud_rates=req.baud_rates,
        duration_sec=req.duration_sec,
    )


@router.post("/connect")
def connect_sensor(req: ConnectRequest):
    try:
        status = app_state.sensor.connect(port=req.port, baud_rate=req.baud_rate)
        return {"connected": True, "status": status.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/disconnect")
def disconnect_sensor():
    app_state.sensor.disconnect()
    return {"connected": False, "status": app_state.sensor.get_status().to_dict()}


@router.get("/status")
def sensor_status():
    return app_state.sensor.get_status().to_dict()
