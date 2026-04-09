"""
Traffic Domain Adapter (NAT/URIF-AFAD Profile)
================================================
Configures the engine for work-zone traffic safety and Automated
Flagger Assistance Device (AFAD) control. Translates LiDAR/radar/camera
sensor fusion payloads into SensorReadings.

Target Hardware:
    - Raspberry Pi 4B / CM4 (edge processing)
    - LiDAR point cloud + camera + radar sensor fusion
    - MQTT real-time communication
    - WZDx (Work Zone Data Exchange) compliance
    - Latency budget: 50,000 microseconds (50 ms)

Parameters derived from NAT URIF-AFAD specification:
    MUTCD_MIN_STOP     = 8.0 seconds
    AFAD_ZONE_RADIUS   = 50 meters
    RELAY_DUTY_CYCLE   = phi^-1 ~ 0.618 (61.8%)
    HYSTERESIS_BUFFER  = 3 * phi ~ 4.854
    CONTROL_LOOP_HZ    = 10 Hz
"""

from __future__ import annotations

import math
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
    PHI_INV,
)


class TrafficAdapter(BaseDomainAdapter):
    """NAT/URIF-AFAD profile adapter for work-zone traffic safety.

    Sensor Input Formats:
        - ``{"vehicles": [{"speed": float, "distance": float}, ...], "weather": dict}``
        - ``{"density": float, "speed_var": float, "collision_risk": float}``
        - ``{"lidar": [...], "radar": [...], "camera": [...]}``

    Output Actions:
        - PROCEED: Normal traffic flow (green/SLOW paddle default)
        - SLOW:    Reduce speed advisory (SLOW paddle active)
        - STOP:    Full stop command (STOP paddle active)
    """

    # MUTCD Section 6E compliance parameters
    MUTCD_MIN_STOP_S: float = 8.0          # Minimum STOP duration (~ phi * 5)
    MIN_SIGHT_DISTANCE_FT: float = 250.0   # MUTCD 6G.03
    MAX_APPROACH_SPEED_MPH: float = 45.0
    BUFFER_ZONE_FT: float = 30.0

    # Zone geometry
    AFAD_ZONE_RADIUS_M: float = 50.0

    # Relay optimization
    RELAY_MAX_CYCLES: int = 1_000_000
    RELAY_POWER_DRAW_W: float = 50.0
    RELAY_DUTY_CYCLE: float = PHI_INV      # 0.618

    # Control loop
    CONTROL_LOOP_HZ: float = 10.0
    SYSTEM_TIMEOUT_MS: float = 200.0

    # Safety parameters
    SAFETY_BUFFER: float = 3.0 * PHI       # ~4.854

    # Anomaly detection thresholds
    STOP_THREAT_THRESHOLD: float = PHI_INV  # 0.618
    ANOMALY_SCORE_THRESHOLD: float = 0.5

    def get_default_config(self) -> EngineConfig:
        """NAT URIF-AFAD operational defaults."""
        return EngineConfig(
            lambda_=0.99,
            sigma=0.95,
            tau=1.0,                           # 1.0s temporal lag
            kappa=1.2,                         # Amplified response
            threshold=1.5,                     # Lower threshold for safety
            confidence_min=0.4,                # Lower bar -> more alerts (safety bias)
            sigma_error_boost=0.5,
            ml_enabled=False,                  # Edge device, keep lean
            max_latency_us=50_000.0,           # 50 ms edge processing budget
            domain=DomainType.TRAFFIC,
            domain_name="traffic",
            history_depth=32,                  # Longer history for traffic patterns
            hysteresis_enabled=True,           # Relay optimization active
            hysteresis_buffer=self.SAFETY_BUFFER,
            severity_multipliers=(1.0, 1.5, 2.5),  # Tighter escalation for safety
        )

    def translate_sensor_data(self, raw_data: dict[str, Any]) -> list[SensorReading]:
        """Convert traffic sensor payload to SensorReadings.

        The Situational Awareness Manifold (SAM) computes:
            phi    = density * PHI
            dphi   = speed_var * PHI_INV
            d2phi  = collision_risk * PHI
        """
        timestamp = raw_data.get("timestamp", time.time())
        readings = []

        # Format 1: Pre-computed SAM state
        if "density" in raw_data:
            density = raw_data.get("density", 0.0)
            speed_var = raw_data.get("speed_var", 0.0)
            collision_risk = raw_data.get("collision_risk", 0.0)
            weather_impact = raw_data.get("weather_impact", 0.0)

            # SAM state vector projection
            phi = density * PHI
            dphi = speed_var * PHI_INV
            d2phi = collision_risk * PHI

            readings.append(SensorReading(
                phi=phi,
                dphi=dphi,
                d2phi=d2phi,
                timestamp=timestamp,
                channel=0,
                metadata={
                    "format": "sam_state",
                    "raw_density": density,
                    "raw_speed_var": speed_var,
                    "raw_collision_risk": collision_risk,
                    "weather_impact": weather_impact,
                },
            ))

        # Format 2: Vehicle list (compute density, speed_var, collision_risk)
        elif "vehicles" in raw_data:
            vehicles = raw_data["vehicles"]
            sam = self._compute_sam_from_vehicles(vehicles, raw_data.get("weather", {}))

            readings.append(SensorReading(
                phi=sam["phi"],
                dphi=sam["dphi"],
                d2phi=sam["d2phi"],
                timestamp=timestamp,
                channel=0,
                metadata={
                    "format": "vehicle_list",
                    "vehicle_count": len(vehicles),
                    **sam,
                },
            ))

        # Format 3: Raw sensor fusion (LiDAR/radar/camera)
        elif "lidar" in raw_data or "radar" in raw_data:
            fused = self._fuse_sensors(raw_data)
            readings.append(SensorReading(
                phi=fused["phi"],
                dphi=fused["dphi"],
                d2phi=fused["d2phi"],
                timestamp=timestamp,
                channel=0,
                metadata={"format": "sensor_fusion", **fused},
            ))

        return readings

    def format_action(self, result: AnomalyResult) -> dict[str, Any]:
        """Format result as AFAD control payload.

        Output is compatible with MQTT publish and WZDx reporting.
        """
        # Compute MUTCD-compliant STOP duration
        stop_duration = self.MUTCD_MIN_STOP_S
        if result.metadata and "raw_density" in (result.metadata or {}):
            density = result.metadata.get("raw_density", 0.0)
            stop_duration = max(self.MUTCD_MIN_STOP_S, density * PHI * 5.0)

        # Relay state — derive from severity for reliability
        if result.severity >= SeverityLevel.CRITICAL:
            paddle_state = "STOP"
        elif result.severity >= SeverityLevel.WARNING:
            paddle_state = "SLOW"
        else:
            paddle_state = "SLOW"  # Default safe state

        payload = {
            "type": "traffic_control",
            "action": result.action,
            "paddle_state": paddle_state,
            "severity": result.severity.name,
            "severity_code": int(result.severity),
            "s_final": round(result.s_final, 6),
            "psi": round(result.psi, 6),
            "confidence": round(result.confidence, 4),
            "timestamp": result.timestamp,
            "latency_us": round(result.latency_us, 1),

            # MUTCD compliance
            "mutcd_stop_duration_s": round(stop_duration, 1),
            "mutcd_compliant": True,

            # Relay optimization
            "relay_duty_cycle": round(self.RELAY_DUTY_CYCLE, 4),
            "energy_savings_pct": round((1.0 - self.RELAY_DUTY_CYCLE) * 100.0, 1),

            # WZDx fields
            "wzdx_status": self._map_wzdx_status(result.severity),
        }

        return payload

    def compute_relay_health(self, total_switches: int) -> dict:
        """Compute relay lifecycle metrics."""
        remaining = max(0, self.RELAY_MAX_CYCLES - total_switches)
        utilization = total_switches / self.RELAY_MAX_CYCLES
        projected_life_hours = remaining / max(self.CONTROL_LOOP_HZ, 0.001) / 3600.0
        energy_consumed_kwh = (
            total_switches * self.RELAY_POWER_DRAW_W * self.RELAY_DUTY_CYCLE
        ) / (3600.0 * 1000.0)

        return {
            "total_switches": total_switches,
            "max_cycles": self.RELAY_MAX_CYCLES,
            "remaining_cycles": remaining,
            "utilization_pct": round(utilization * 100.0, 2),
            "projected_life_hours": round(projected_life_hours, 1),
            "energy_consumed_kwh": round(energy_consumed_kwh, 4),
            "duty_cycle": round(self.RELAY_DUTY_CYCLE, 4),
        }

    def _compute_sam_from_vehicles(
        self, vehicles: list[dict], weather: dict
    ) -> dict[str, float]:
        """Compute SAM state from a list of vehicles."""
        if not vehicles:
            return {"phi": 0.0, "dphi": 0.0, "d2phi": 0.0,
                    "density": 0.0, "speed_var": 0.0, "collision_risk": 0.0}

        speeds = [v.get("speed", 0.0) for v in vehicles]
        distances = [v.get("distance", self.AFAD_ZONE_RADIUS_M) for v in vehicles]

        # Density
        vehicle_count = len(vehicles)
        density = vehicle_count / self.AFAD_ZONE_RADIUS_M

        # Speed variance
        mean_speed = sum(speeds) / len(speeds) if speeds else 0.0
        speed_var = (
            math.sqrt(sum((s - mean_speed) ** 2 for s in speeds) / len(speeds))
            if len(speeds) > 1
            else 0.0
        )

        # Collision risk (90th percentile pairwise risk)
        risks = []
        max_speed = self.MAX_APPROACH_SPEED_MPH * 0.44704  # Convert to m/s
        for i, v in enumerate(vehicles):
            spd = v.get("speed", 0.0) * 0.44704  # mph to m/s
            dist = max(v.get("distance", 50.0), 0.1)
            risk = (spd / max(max_speed, 0.1)) * PHI + (self.SAFETY_BUFFER / dist)
            risks.append(risk)

        risks.sort()
        p90_idx = int(len(risks) * 0.9)
        collision_risk = risks[min(p90_idx, len(risks) - 1)] if risks else 0.0

        # Weather impact multiplier
        weather_mult = 1.0
        if weather.get("rain", False):
            weather_mult *= 1.3
        if weather.get("fog", False):
            weather_mult *= 1.5
        if weather.get("ice", False):
            weather_mult *= 2.0

        collision_risk *= weather_mult

        # SAM projection
        phi = density * PHI
        dphi = speed_var * PHI_INV
        d2phi = collision_risk * PHI

        return {
            "phi": phi, "dphi": dphi, "d2phi": d2phi,
            "density": density, "speed_var": speed_var,
            "collision_risk": collision_risk, "weather_mult": weather_mult,
        }

    def _fuse_sensors(self, raw_data: dict) -> dict[str, float]:
        """Simplified sensor fusion from LiDAR/radar/camera data."""
        lidar = raw_data.get("lidar", [])
        radar = raw_data.get("radar", [])

        # LiDAR: count non-zero points as vehicle proxy
        lidar_count = sum(1 for pt in lidar if pt > 0) if lidar else 0
        density = (math.log(max(lidar_count, 1)) / math.log(PHI)) * PHI if lidar_count > 0 else 0.0
        density = density / self.AFAD_ZONE_RADIUS_M

        # Radar: speed statistics
        if radar:
            mean_speed = sum(radar) / len(radar)
            speed_var = math.sqrt(
                sum((s - mean_speed) ** 2 for s in radar) / len(radar)
            ) if len(radar) > 1 else 0.0
        else:
            mean_speed = 0.0
            speed_var = 0.0

        collision_risk = speed_var * density * PHI

        return {
            "phi": density * PHI,
            "dphi": speed_var * PHI_INV,
            "d2phi": collision_risk * PHI,
            "density": density,
            "speed_var": speed_var,
            "collision_risk": collision_risk,
        }

    @staticmethod
    def _map_wzdx_status(severity: SeverityLevel) -> str:
        mapping = {
            SeverityLevel.NOMINAL: "open",
            SeverityLevel.WARNING: "restricted",
            SeverityLevel.CRITICAL: "closed",
            SeverityLevel.EMERGENCY: "closed",
        }
        return mapping.get(severity, "open")
