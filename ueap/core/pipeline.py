"""
Detection Pipeline
==================
Wraps the core AnomalyEngine with automatic derivative computation,
ring-buffered history, and multi-channel support. This is the primary
interface for production deployments where raw sensor values arrive
without pre-computed derivatives.

Usage::

    pipeline = DetectionPipeline.from_config_file("config/industrial.yaml")
    for value, ts in sensor_stream:
        result = pipeline.ingest(channel=0, value=value, timestamp=ts)
        if result and result.alert:
            dispatch_alert(result)
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

from ueap.core.engine import AnomalyEngine
from ueap.core.types import (
    SensorReading,
    AnomalyResult,
    EngineConfig,
    DomainType,
)


class ChannelState:
    """Per-channel ring buffer for derivative computation."""

    __slots__ = ("_values", "_timestamps", "_dt_nominal")

    def __init__(self, depth: int = 16, sample_rate_hz: float = 1000.0) -> None:
        self._values: deque[float] = deque(maxlen=depth)
        self._timestamps: deque[float] = deque(maxlen=depth)
        self._dt_nominal = 1.0 / sample_rate_hz

    def push(self, value: float, timestamp: float) -> Optional[SensorReading]:
        """Add a raw sample and return a SensorReading with derivatives.

        Returns None until at least 3 samples are buffered (needed for
        second derivative computation).
        """
        self._values.append(value)
        self._timestamps.append(timestamp)

        if len(self._values) < 3:
            return None

        # Compute derivatives using central differences
        v = self._values
        t = self._timestamps
        n = len(v)

        # dt (use actual timestamps for accuracy)
        dt1 = t[-1] - t[-2]
        dt2 = t[-2] - t[-3]
        if dt1 <= 0 or dt2 <= 0:
            dt1 = self._dt_nominal
            dt2 = self._dt_nominal

        # First derivative: (v[n-1] - v[n-2]) / dt
        dphi = (v[-1] - v[-2]) / dt1

        # Second derivative: (v[n-1] - 2*v[n-2] + v[n-3]) / (dt_avg^2)
        dt_avg = (dt1 + dt2) / 2.0
        d2phi = (v[-1] - 2.0 * v[-2] + v[-3]) / (dt_avg * dt_avg)

        return SensorReading(
            phi=v[-1],
            dphi=dphi,
            d2phi=d2phi,
            timestamp=timestamp,
        )

    @property
    def sample_count(self) -> int:
        return len(self._values)

    def reset(self) -> None:
        self._values.clear()
        self._timestamps.clear()


class DetectionPipeline:
    """Multi-channel detection pipeline with automatic differentiation.

    This is the production-grade entry point. It handles:
    - Per-channel ring buffers for derivative computation
    - Automatic SensorReading construction from raw values
    - Engine dispatch and result aggregation
    - Latency tracking against budget
    """

    def __init__(
        self,
        config: EngineConfig,
        num_channels: int = 1,
        sample_rate_hz: float = 1000.0,
    ) -> None:
        self._engine = AnomalyEngine(config)
        self._channels: dict[int, ChannelState] = {
            i: ChannelState(depth=config.history_depth, sample_rate_hz=sample_rate_hz)
            for i in range(num_channels)
        }
        self._sample_rate_hz = sample_rate_hz
        self._config = config
        self._latency_violations = 0
        self._total_processed = 0

    @property
    def engine(self) -> AnomalyEngine:
        return self._engine

    @property
    def latency_violation_rate(self) -> float:
        if self._total_processed == 0:
            return 0.0
        return self._latency_violations / self._total_processed

    def ingest(
        self,
        channel: int,
        value: float,
        timestamp: Optional[float] = None,
    ) -> Optional[AnomalyResult]:
        """Ingest a raw sensor value and return detection result.

        Args:
            channel:   Sensor channel index.
            value:     Raw sensor measurement.
            timestamp: Unix epoch; defaults to now.

        Returns:
            AnomalyResult if enough samples buffered, else None.
        """
        if timestamp is None:
            timestamp = time.time()

        if channel not in self._channels:
            self._channels[channel] = ChannelState(
                depth=self._config.history_depth,
                sample_rate_hz=self._sample_rate_hz,
            )

        state = self._channels[channel]
        reading = state.push(value, timestamp)

        if reading is None:
            return None  # Buffering

        reading = SensorReading(
            phi=reading.phi,
            dphi=reading.dphi,
            d2phi=reading.d2phi,
            timestamp=reading.timestamp,
            channel=channel,
            metadata=reading.metadata,
        )

        result = self._engine.process(reading)

        # Track latency compliance
        self._total_processed += 1
        if result.latency_us > self._config.max_latency_us:
            self._latency_violations += 1

        return result

    def ingest_reading(self, reading: SensorReading) -> AnomalyResult:
        """Process a pre-computed SensorReading directly (bypass differentiation)."""
        result = self._engine.process(reading)
        self._total_processed += 1
        if result.latency_us > self._config.max_latency_us:
            self._latency_violations += 1
        return result

    def get_channel_status(self) -> dict:
        """Report per-channel buffer status."""
        return {
            ch: {"samples_buffered": state.sample_count}
            for ch, state in self._channels.items()
        }

    def get_system_status(self) -> dict:
        """Full system health report."""
        return {
            "domain": self._config.domain_name,
            "channels_active": len(self._channels),
            "total_processed": self._total_processed,
            "latency_violations": self._latency_violations,
            "latency_violation_rate": round(self.latency_violation_rate, 6),
            "latency_budget_us": self._config.max_latency_us,
            "engine_stats": self._engine.stats,
            "trend": self._engine.get_trend(),
        }

    def reset(self) -> None:
        """Reset all channels and engine state."""
        for state in self._channels.values():
            state.reset()
        self._engine.reset()
        self._latency_violations = 0
        self._total_processed = 0

    @staticmethod
    def from_yaml(yaml_path: str) -> "DetectionPipeline":
        """Construct pipeline from a YAML config file."""
        import yaml

        with open(yaml_path, "r") as f:
            raw = yaml.safe_load(f)

        params = raw.get("engine", {})
        pipeline_cfg = raw.get("pipeline", {})

        domain_str = params.get("domain", "industrial").lower()
        domain = DomainType.INDUSTRIAL if domain_str == "industrial" else DomainType.TRAFFIC

        config = EngineConfig(
            lambda_=params.get("lambda", 1.0),
            sigma=params.get("sigma", 1.0),
            tau=params.get("tau", 0.01),
            kappa=params.get("kappa", 1.0),
            threshold=params.get("threshold", 2.0),
            confidence_min=params.get("confidence_min", 0.5),
            ml_enabled=params.get("ml_enabled", False),
            max_latency_us=params.get("max_latency_us", 450.0),
            domain=domain,
            domain_name=domain_str,
            history_depth=params.get("history_depth", 16),
            hysteresis_enabled=params.get("hysteresis_enabled", False),
            hysteresis_buffer=params.get("hysteresis_buffer", 4.854),
        )

        return DetectionPipeline(
            config=config,
            num_channels=pipeline_cfg.get("num_channels", 1),
            sample_rate_hz=pipeline_cfg.get("sample_rate_hz", 1000.0),
        )
