"""
Base Domain Adapter
====================
Abstract interface that all domain adapters must implement.
Adapters translate domain-specific sensor data into the unified
SensorReading format and configure the engine with domain-appropriate
parameters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from ueap.core.types import EngineConfig, SensorReading, AnomalyResult
from ueap.core.pipeline import DetectionPipeline


class BaseDomainAdapter(ABC):
    """Abstract base for domain-specific sensor frontends."""

    def __init__(self) -> None:
        self._pipeline: Optional[DetectionPipeline] = None

    @property
    def pipeline(self) -> DetectionPipeline:
        if self._pipeline is None:
            raise RuntimeError("Adapter not initialized. Call setup() first.")
        return self._pipeline

    @abstractmethod
    def get_default_config(self) -> EngineConfig:
        """Return domain-specific default configuration."""
        ...

    @abstractmethod
    def translate_sensor_data(self, raw_data: dict[str, Any]) -> list[SensorReading]:
        """Convert raw sensor payload into SensorReadings."""
        ...

    @abstractmethod
    def format_action(self, result: AnomalyResult) -> dict[str, Any]:
        """Convert engine result into domain-specific action payload."""
        ...

    def setup(
        self,
        config: Optional[EngineConfig] = None,
        num_channels: int = 1,
        sample_rate_hz: float = 1000.0,
    ) -> None:
        """Initialize the detection pipeline."""
        cfg = config or self.get_default_config()
        self._pipeline = DetectionPipeline(
            config=cfg,
            num_channels=num_channels,
            sample_rate_hz=sample_rate_hz,
        )

    def process_raw(self, raw_data: dict[str, Any]) -> list[dict[str, Any]]:
        """End-to-end: raw sensor data -> domain-specific action payloads."""
        readings = self.translate_sensor_data(raw_data)
        results = []
        for reading in readings:
            result = self.pipeline.ingest_reading(reading)
            action_payload = self.format_action(result)
            results.append(action_payload)
        return results
