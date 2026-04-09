"""
Data Simulators
================
Generate realistic synthetic sensor data for both industrial and
traffic domains. Used for demos, testing, and investor presentations.

Scenarios:
    - Industrial: Normal operation -> gradual degradation -> failure
    - Traffic: Free flow -> congestion -> incident -> recovery
"""

from __future__ import annotations

import math
import random
import time
from typing import Generator

from ueap.core.types import SensorReading, PHI


class IndustrialSimulator:
    """Simulates industrial process sensor data with configurable failure modes.

    Scenarios:
        "normal":      Steady-state with minor noise
        "degradation": Gradual increase in vibration / instability
        "failure":     Sudden spike simulating equipment failure
        "recovery":    Post-failure stabilization
        "mixed":       Cycles through all scenarios automatically
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._time = 0.0
        self._dt = 1.0 / 31250.0  # 31.25 kHz ADC sample rate

    def generate(
        self,
        scenario: str = "mixed",
        duration_s: float = 10.0,
        sample_rate_hz: float = 100.0,
    ) -> Generator[SensorReading, None, None]:
        """Yield SensorReadings at the specified rate."""
        dt = 1.0 / sample_rate_hz
        steps = int(duration_s / dt)
        t = time.time()

        for i in range(steps):
            progress = i / max(steps - 1, 1)
            t_now = t + i * dt

            if scenario == "mixed":
                reading = self._mixed_scenario(progress, t_now, i)
            elif scenario == "normal":
                reading = self._normal(t_now, i)
            elif scenario == "degradation":
                reading = self._degradation(progress, t_now, i)
            elif scenario == "failure":
                reading = self._failure(progress, t_now, i)
            else:
                reading = self._normal(t_now, i)

            yield reading

    def _normal(self, t: float, step: int) -> SensorReading:
        noise = self._rng.gauss(0, 0.02)
        phi = 1.0 + 0.05 * math.sin(step * 0.01) + noise
        dphi = 0.05 * 0.01 * math.cos(step * 0.01) + self._rng.gauss(0, 0.005)
        d2phi = -0.05 * 0.0001 * math.sin(step * 0.01) + self._rng.gauss(0, 0.001)
        return SensorReading(phi=phi, dphi=dphi, d2phi=d2phi, timestamp=t, channel=0)

    def _degradation(self, progress: float, t: float, step: int) -> SensorReading:
        # Exponential ramp in vibration amplitude
        amp = 0.05 + 2.0 * (math.exp(3.0 * progress) - 1.0) / (math.e ** 3 - 1)
        freq = 0.01 + 0.05 * progress  # Frequency also increases
        noise = self._rng.gauss(0, 0.02 + 0.1 * progress)

        phi = 1.0 + amp * math.sin(step * freq) + noise
        dphi = amp * freq * math.cos(step * freq) + self._rng.gauss(0, 0.01 * (1 + progress * 5))
        d2phi = -amp * freq * freq * math.sin(step * freq) + self._rng.gauss(0, 0.005 * (1 + progress * 10))
        return SensorReading(phi=phi, dphi=dphi, d2phi=d2phi, timestamp=t, channel=0)

    def _failure(self, progress: float, t: float, step: int) -> SensorReading:
        # Sudden spike at ~70% through
        spike = 0.0
        if 0.65 < progress < 0.75:
            spike_progress = (progress - 0.65) / 0.1
            spike = 8.0 * math.exp(-((spike_progress - 0.5) ** 2) / 0.05)

        noise = self._rng.gauss(0, 0.05)
        phi = 1.0 + spike + noise
        dphi = spike * 10.0 * self._rng.gauss(1, 0.2) + self._rng.gauss(0, 0.01)
        d2phi = spike * 50.0 * self._rng.gauss(1, 0.3) + self._rng.gauss(0, 0.005)
        return SensorReading(phi=phi, dphi=dphi, d2phi=d2phi, timestamp=t, channel=0)

    def _mixed_scenario(self, progress: float, t: float, step: int) -> SensorReading:
        if progress < 0.3:
            return self._normal(t, step)
        elif progress < 0.6:
            sub_progress = (progress - 0.3) / 0.3
            return self._degradation(sub_progress, t, step)
        elif progress < 0.8:
            sub_progress = (progress - 0.6) / 0.2
            return self._failure(sub_progress, t, step)
        else:
            # Recovery
            sub_progress = (progress - 0.8) / 0.2
            decay = math.exp(-3.0 * sub_progress)
            reading = self._normal(t, step)
            return SensorReading(
                phi=reading.phi + 1.5 * decay,
                dphi=reading.dphi + 0.5 * decay * self._rng.gauss(1, 0.3),
                d2phi=reading.d2phi + 0.2 * decay * self._rng.gauss(1, 0.4),
                timestamp=t,
                channel=0,
            )


class TrafficSimulator:
    """Simulates work-zone traffic scenarios.

    Scenarios:
        "free_flow":    Normal traffic, low density
        "congestion":   Building density, speed variance increases
        "incident":     Sudden speed drop, high collision risk
        "recovery":     Post-incident clearing
        "mixed":        Full scenario cycle
    """

    def __init__(self, seed: int = 123) -> None:
        self._rng = random.Random(seed)

    def generate(
        self,
        scenario: str = "mixed",
        duration_s: float = 60.0,
        sample_rate_hz: float = 10.0,  # 10 Hz control loop
    ) -> Generator[dict, None, None]:
        """Yield raw traffic data dicts suitable for TrafficAdapter."""
        dt = 1.0 / sample_rate_hz
        steps = int(duration_s / dt)
        t = time.time()

        for i in range(steps):
            progress = i / max(steps - 1, 1)
            t_now = t + i * dt

            if scenario == "mixed":
                data = self._mixed(progress, t_now)
            elif scenario == "free_flow":
                data = self._free_flow(t_now)
            elif scenario == "congestion":
                data = self._congestion(progress, t_now)
            elif scenario == "incident":
                data = self._incident(progress, t_now)
            else:
                data = self._free_flow(t_now)

            yield data

    def _free_flow(self, t: float) -> dict:
        n_vehicles = self._rng.randint(2, 6)
        vehicles = []
        for _ in range(n_vehicles):
            vehicles.append({
                "speed": 35.0 + self._rng.gauss(0, 3),     # ~35 mph
                "distance": 20.0 + self._rng.random() * 80, # 20-100m
            })
        return {"vehicles": vehicles, "weather": {}, "timestamp": t}

    def _congestion(self, progress: float, t: float) -> dict:
        n_vehicles = int(5 + 15 * progress + self._rng.gauss(0, 2))
        n_vehicles = max(3, min(30, n_vehicles))
        vehicles = []
        for _ in range(n_vehicles):
            base_speed = 35.0 - 25.0 * progress  # Slows to ~10 mph
            vehicles.append({
                "speed": max(2.0, base_speed + self._rng.gauss(0, 5 + 5 * progress)),
                "distance": max(2.0, 15.0 - 10.0 * progress + self._rng.gauss(0, 3)),
            })
        return {"vehicles": vehicles, "weather": {}, "timestamp": t}

    def _incident(self, progress: float, t: float) -> dict:
        n_vehicles = self._rng.randint(8, 20)
        vehicles = []
        for j in range(n_vehicles):
            if j < 2 and 0.3 < progress < 0.7:
                # Stopped / near-stopped incident vehicles
                vehicles.append({"speed": self._rng.uniform(0, 3), "distance": self._rng.uniform(1, 5)})
            else:
                vehicles.append({
                    "speed": max(0, 15.0 + self._rng.gauss(0, 10)),
                    "distance": max(1.0, 10.0 + self._rng.gauss(0, 5)),
                })
        weather = {"rain": progress > 0.5}  # Rain makes it worse
        return {"vehicles": vehicles, "weather": weather, "timestamp": t}

    def _mixed(self, progress: float, t: float) -> dict:
        if progress < 0.25:
            return self._free_flow(t)
        elif progress < 0.5:
            return self._congestion((progress - 0.25) / 0.25, t)
        elif progress < 0.75:
            return self._incident((progress - 0.5) / 0.25, t)
        else:
            # Recovery: gradual return to free flow
            blend = (progress - 0.75) / 0.25
            if blend > 0.5:
                return self._free_flow(t)
            else:
                return self._congestion(1.0 - blend * 2, t)
