"""
UEAP REST API Server
=====================
FastAPI application providing REST endpoints and Server-Sent Events
for real-time anomaly detection across industrial and traffic domains.

Endpoints:
    GET  /                          Health check
    GET  /api/v1/status             System status for all domains
    POST /api/v1/detect/industrial  Process industrial sensor data
    POST /api/v1/detect/traffic     Process traffic sensor data
    GET  /api/v1/benchmark/{domain} Run benchmark with synthetic data
    GET  /api/v1/stream/{domain}    SSE stream of live simulation
    GET  /api/v1/config/{domain}    Get current configuration
    PUT  /api/v1/config/{domain}    Update configuration

Usage:
    uvicorn ueap.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel, Field

from ueap.core.types import SensorReading, EngineConfig, DomainType
from ueap.core.pipeline import DetectionPipeline
from ueap.adapters.industrial import IndustrialAdapter
from ueap.adapters.traffic import TrafficAdapter
from ueap.simulator.generators import IndustrialSimulator, TrafficSimulator
from ueap.utils.metrics import benchmark_pipeline


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_industrial_adapter: Optional[IndustrialAdapter] = None
_traffic_adapter: Optional[TrafficAdapter] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _industrial_adapter, _traffic_adapter

    # Initialize adapters
    _industrial_adapter = IndustrialAdapter()
    _industrial_adapter.setup(num_channels=8, sample_rate_hz=31250.0)

    _traffic_adapter = TrafficAdapter()
    _traffic_adapter.setup(num_channels=1, sample_rate_hz=10.0)

    yield

    # Cleanup
    _industrial_adapter = None
    _traffic_adapter = None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="UEAP - Unified Edge Anomaly Platform",
    description=(
        "Real-time parametric anomaly detection engine. "
        "One algorithm, two markets: industrial process monitoring (SVEP) "
        "and work-zone traffic safety (NAT/URIF-AFAD)."
    ),
    version="2.0.0",
    contact={
        "name": "Chaos Driven Technologies",
        "email": "info@chaosdriven.tech",
    },
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class IndustrialRequest(BaseModel):
    current: float = Field(0.0, description="Current in Amps")
    voltage: float = Field(0.0, description="Voltage in Volts")
    temperature: float = Field(25.0, description="Temperature in Celsius")
    dphi: float = Field(0.0, description="Pre-computed first derivative")
    d2phi: float = Field(0.0, description="Pre-computed second derivative")
    timestamp: Optional[float] = None

class TrafficRequest(BaseModel):
    vehicles: list[dict] = Field(default_factory=list)
    weather: dict = Field(default_factory=dict)
    timestamp: Optional[float] = None

class ConfigUpdate(BaseModel):
    lambda_: Optional[float] = Field(None, alias="lambda")
    sigma: Optional[float] = None
    tau: Optional[float] = None
    kappa: Optional[float] = None
    threshold: Optional[float] = None
    confidence_min: Optional[float] = None
    ml_enabled: Optional[bool] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <html><head><title>UEAP</title></head><body>
    <h1>Unified Edge Anomaly Platform v2.0</h1>
    <p>Chaos Driven Technologies</p>
    <ul>
        <li><a href="/docs">API Documentation</a></li>
        <li><a href="/api/v1/status">System Status</a></li>
    </ul>
    </body></html>
    """


@app.get("/api/v1/status")
async def system_status():
    return {
        "platform": "UEAP",
        "version": "2.0.0",
        "uptime_s": time.time(),
        "domains": {
            "industrial": _industrial_adapter.pipeline.get_system_status()
            if _industrial_adapter
            else None,
            "traffic": _traffic_adapter.pipeline.get_system_status()
            if _traffic_adapter
            else None,
        },
    }


@app.post("/api/v1/detect/industrial")
async def detect_industrial(req: IndustrialRequest):
    if not _industrial_adapter:
        raise HTTPException(503, "Industrial adapter not initialized")

    raw = req.model_dump()
    if req.timestamp is None:
        raw["timestamp"] = time.time()
    results = _industrial_adapter.process_raw(raw)
    return {"results": results}


@app.post("/api/v1/detect/traffic")
async def detect_traffic(req: TrafficRequest):
    if not _traffic_adapter:
        raise HTTPException(503, "Traffic adapter not initialized")

    raw = req.model_dump()
    if req.timestamp is None:
        raw["timestamp"] = time.time()
    results = _traffic_adapter.process_raw(raw)
    return {"results": results}


@app.get("/api/v1/benchmark/{domain}")
async def run_benchmark(
    domain: str,
    samples: int = Query(10000, ge=100, le=1000000),
    scenario: str = Query("mixed"),
):
    if domain == "industrial":
        adapter = _industrial_adapter
        sim = IndustrialSimulator(seed=42)
        readings = list(sim.generate(scenario=scenario, duration_s=samples / 100.0, sample_rate_hz=100.0))
    elif domain == "traffic":
        adapter = _traffic_adapter
        sim = TrafficSimulator(seed=123)
        raw_data = list(sim.generate(scenario=scenario, duration_s=samples / 10.0, sample_rate_hz=10.0))
        readings = []
        for rd in raw_data:
            translated = adapter.translate_sensor_data(rd)
            readings.extend(translated)
    else:
        raise HTTPException(400, f"Unknown domain: {domain}")

    if not adapter:
        raise HTTPException(503, f"{domain} adapter not initialized")

    result = benchmark_pipeline(
        pipeline=adapter.pipeline,
        readings=readings[:samples],
        domain_name=domain,
    )
    return result.to_dict()


@app.get("/api/v1/stream/{domain}")
async def stream_simulation(
    domain: str,
    scenario: str = Query("mixed"),
    rate_hz: float = Query(10.0, ge=1.0, le=100.0),
):
    """Server-Sent Events stream of live simulation data."""

    async def event_generator():
        if domain == "industrial":
            adapter = _industrial_adapter
            sim = IndustrialSimulator(seed=int(time.time()) % 10000)
            gen = sim.generate(scenario=scenario, duration_s=300, sample_rate_hz=rate_hz)
        elif domain == "traffic":
            adapter = _traffic_adapter
            sim = TrafficSimulator(seed=int(time.time()) % 10000)
            gen = sim.generate(scenario=scenario, duration_s=300, sample_rate_hz=rate_hz)
        else:
            yield f"data: {json.dumps({'error': 'Unknown domain'})}\n\n"
            return

        if not adapter:
            yield f"data: {json.dumps({'error': 'Adapter not initialized'})}\n\n"
            return

        delay = 1.0 / rate_hz

        for item in gen:
            if domain == "industrial":
                result = adapter.pipeline.ingest_reading(item)
                payload = result.to_dict()
            else:
                results = adapter.process_raw(item)
                payload = results[0] if results else {}

            payload["_trend"] = adapter.pipeline.engine.get_trend()
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(delay)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/api/v1/config/{domain}")
async def get_config(domain: str):
    adapter = _get_adapter(domain)
    cfg = adapter.pipeline.engine.config
    return {
        "domain": cfg.domain_name,
        "lambda": cfg.lambda_,
        "sigma": cfg.sigma,
        "tau": cfg.tau,
        "kappa": cfg.kappa,
        "threshold": cfg.threshold,
        "confidence_min": cfg.confidence_min,
        "ml_enabled": cfg.ml_enabled,
        "max_latency_us": cfg.max_latency_us,
        "hysteresis_enabled": cfg.hysteresis_enabled,
        "register_map": {
            hex(k): hex(v) for k, v in cfg.to_register_map().items()
        },
    }


@app.put("/api/v1/config/{domain}")
async def update_config(domain: str, update: ConfigUpdate):
    adapter = _get_adapter(domain)
    cfg = adapter.pipeline.engine.config

    if update.lambda_ is not None:
        cfg.lambda_ = update.lambda_
    if update.sigma is not None:
        cfg.sigma = update.sigma
    if update.tau is not None:
        cfg.tau = update.tau
    if update.kappa is not None:
        cfg.kappa = update.kappa
    if update.threshold is not None:
        cfg.threshold = update.threshold
    if update.confidence_min is not None:
        cfg.confidence_min = update.confidence_min
    if update.ml_enabled is not None:
        cfg.ml_enabled = update.ml_enabled

    adapter.pipeline.engine.reconfigure(cfg)
    return {"status": "updated", "config": await get_config(domain)}


def _get_adapter(domain: str):
    if domain == "industrial":
        if not _industrial_adapter:
            raise HTTPException(503, "Industrial adapter not initialized")
        return _industrial_adapter
    elif domain == "traffic":
        if not _traffic_adapter:
            raise HTTPException(503, "Traffic adapter not initialized")
        return _traffic_adapter
    else:
        raise HTTPException(400, f"Unknown domain: {domain}")
