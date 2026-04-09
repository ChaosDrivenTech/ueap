"""
Industrial Domain Adapter (SVEP Profile)
=========================================
Configures the engine for industrial process monitoring and
predictive maintenance. Translates IEC 61850 / Modbus RTU sensor
payloads into SensorReadings.

Target Hardware:
    - AMD Versal AI Edge XCVE2102 FPGA
    - AD4111 24-bit ADC (31.25 ksps, +/-16.5V CM)
    - IEC 61850-9-2LE GOOSE/SV communication
    - Latency budget: 450 microseconds (ADC -> SVPU -> CAN-FD)

Parameters derived from SVEP v2.0 register defaults:
    lambda = 1.0  (24'h100000 in Q8.16)
    sigma  = 1.0
    tau    = 0.01
    kappa  = 1.0
    threshold = 2.0
"""

from __future__ import annotations

import time
from typing import Any, Optional

from ueap.adapters.base import BaseDomainAdapter
from ueap.core.types import (
    EngineConfig,
    SensorReading,
    AnomalyResult,
    SeverityLevel,
    DomainType,
    PHI,
)


class IndustrialAdapter(BaseDomainAdapter):
    """SVEP-profile adapter for industrial IoT and energy grid monitoring.

    Sensor Input Formats:
        - ``{"current": float, "voltage": float, "temperature": float, "timestamp": float}``
        - ``{"channels": [{"id": int, "value": float}, ...], "timestamp": float}``
        - ``{"modbus_registers": [int, ...], "timestamp": float}``

    Output Actions:
        - MONITOR:             Continue normal operation
        - DISPATCH_MAINTENANCE: Schedule inspection within shift
        - ISOLATE_SUBSYSTEM:   Remove subsystem from service
        - EMERGENCY_SHUTDOWN:  Immediate protective trip
    """

    # IEC 61850 GOOSE alert horizon
    GOOSE_ALERT_HORIZON_S: float = 5.0

    # Industrial operating ranges
    CURRENT_RANGE_A: tuple[float, float] = (-1000.0, 1000.0)
    VOLTAGE_RANGE_V: tuple[float, float] = (-800.0, 800.0)
    TEMP_RANGE_C: tuple[float, float] = (-40.0, 125.0)

    # ADC specifications (AD4111)
    ADC_BITS: int = 24
    ADC_SAMPLE_RATE_HZ: float = 31250.0  # 31.25 ksps
    ADC_SNR_DB: float = 85.0
    ADC_ACCURACY_FS: float = 0.001  # 0.10% FS

    def get_default_config(self) -> EngineConfig:
        """SVEP v2.0 register defaults."""
        return EngineConfig(
            lambda_=1.0,
            sigma=1.0,
            tau=0.01,
            kappa=1.0,
            threshold=2.0,
            confidence_min=0.502,     # 128/255
            sigma_error_boost=1.0,
            ml_enabled=True,          # Hybrid mode (algorithm_sel bit 0)
            ml_weights=(0.25, 0.25, 0.25, 0.25),
            max_latency_us=450.0,     # ADC -> SVPU -> CAN-FD
            domain=DomainType.INDUSTRIAL,
            domain_name="industrial",
            history_depth=16,
            hysteresis_enabled=False,
            severity_multipliers=(1.0, 2.0, 4.0),
        )

    def get_energy_grid_config(self) -> EngineConfig:
        """Configuration for +/-800V energy grid mezzanine.

        Uses tighter thresholds and longer alert horizon for
        IEC 61850 GOOSE multicast (>= 5s ahead).
        """
        cfg = self.get_default_config()
        cfg.threshold = 1.5        # Tighter for grid safety
        cfg.kappa = 1.2            # Higher gain for early warning
        cfg.tau = 0.005            # Faster response
        cfg.max_latency_us = 200.0 # Stricter latency for grid
        return cfg

    def translate_sensor_data(self, raw_data: dict[str, Any]) -> list[SensorReading]:
        """Convert industrial sensor payload to SensorReadings.

        Supports three input formats:
        1. Direct electrical measurements (current/voltage/temperature)
        2. Multi-channel indexed values
        3. Raw Modbus registers (Q8.16 fixed-point)
        """
        timestamp = raw_data.get("timestamp", time.time())
        readings = []

        # Format 1: Direct electrical measurements
        if "current" in raw_data or "voltage" in raw_data:
            current = raw_data.get("current", 0.0)
            voltage = raw_data.get("voltage", 0.0)
            temperature = raw_data.get("temperature", 25.0)

            # Validate ranges
            current = self._clamp(current, *self.CURRENT_RANGE_A)
            voltage = self._clamp(voltage, *self.VOLTAGE_RANGE_V)
            temperature = self._clamp(temperature, *self.TEMP_RANGE_C)

            # Normalize to field strength (power-proportional)
            phi = (current * voltage) / 1000.0  # kW scale
            dphi = raw_data.get("dphi", 0.0)
            d2phi = raw_data.get("d2phi", 0.0)

            readings.append(SensorReading(
                phi=phi,
                dphi=dphi,
                d2phi=d2phi,
                timestamp=timestamp,
                channel=0,
                metadata={
                    "current_a": current,
                    "voltage_v": voltage,
                    "temperature_c": temperature,
                    "format": "electrical",
                },
            ))

        # Format 2: Multi-channel
        elif "channels" in raw_data:
            for ch_data in raw_data["channels"]:
                ch_id = ch_data.get("id", 0)
                value = ch_data.get("value", 0.0)
                readings.append(SensorReading(
                    phi=value,
                    dphi=ch_data.get("dphi", 0.0),
                    d2phi=ch_data.get("d2phi", 0.0),
                    timestamp=timestamp,
                    channel=ch_id,
                    metadata={"format": "multi_channel"},
                ))

        # Format 3: Modbus registers (Q8.16 fixed-point)
        elif "modbus_registers" in raw_data:
            regs = raw_data["modbus_registers"]
            if len(regs) >= 3:
                scale = 1.0 / (1 << 16)
                readings.append(SensorReading(
                    phi=regs[0] * scale,
                    dphi=regs[1] * scale,
                    d2phi=regs[2] * scale,
                    timestamp=timestamp,
                    channel=0,
                    metadata={"format": "modbus_q816"},
                ))

        return readings

    def format_action(self, result: AnomalyResult) -> dict[str, Any]:
        """Format result as industrial control payload.

        Compatible with IEC 61850 GOOSE multicast and Modbus RTU.
        """
        payload = {
            "type": "industrial_alert",
            "action": result.action,
            "severity": result.severity.name,
            "severity_code": int(result.severity),
            "s_final": round(result.s_final, 6),
            "psi": round(result.psi, 6),
            "confidence": round(result.confidence, 4),
            "channel": result.channel,
            "timestamp": result.timestamp,
            "latency_us": round(result.latency_us, 1),
        }

        # IEC 61850 GOOSE fields
        if result.alert:
            payload["goose_priority"] = True
            payload["goose_alert_horizon_s"] = self.GOOSE_ALERT_HORIZON_S
            payload["protective_action"] = self._get_protective_action(result.severity)

        # Modbus holding register values (for RTU output)
        payload["modbus_output"] = {
            "register_40001": int(result.s_final * (1 << 16)) & 0xFFFF,
            "register_40002": int(result.severity),
            "register_40003": 1 if result.alert else 0,
        }

        return payload

    @staticmethod
    def _get_protective_action(severity: SeverityLevel) -> str:
        actions = {
            SeverityLevel.NOMINAL: "none",
            SeverityLevel.WARNING: "log_and_notify",
            SeverityLevel.CRITICAL: "reduce_load_50pct",
            SeverityLevel.EMERGENCY: "trip_circuit_breaker",
        }
        return actions.get(severity, "none")

    @staticmethod
    def _clamp(value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))
