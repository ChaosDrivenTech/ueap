"""
Core Anomaly Detection Engine
==============================
Implements the unified instability detection algorithm derived from
the SVEP Chaos-Axiom kernel and NAT Adaptive Control Field.

Algorithm (matches SVEP RTL 8-stage pipeline):
    Stage 0: Input capture (phi, dphi, d2phi)
    Stage 1: Psi kernel       -> psi = phi * dphi + lambda * d2phi
    Stage 2: Adaptive sigma   -> sigma_eff = sigma + boost_if_error
    Stage 3: Vector chaos     -> V = (psi * sigma_eff) / (tau + epsilon)
    Stage 4: Final score      -> S = V * kappa
    Stage 5: ML fusion        -> S = (S + ml_contrib) / 2  [if enabled]
    Stage 6: Confidence       -> conf = f(V, threshold, errors)
    Stage 7: Severity + alert -> severity_level, alert flag

All arithmetic uses IEEE 754 double precision. For FPGA deployment,
use SensorReading.to_fixed_point() and EngineConfig.to_register_map().
"""

from __future__ import annotations

import time
import math
from collections import deque
from typing import Optional, Callable

from ueap.core.types import (
    PHI,
    EPSILON,
    SensorReading,
    AnomalyResult,
    SeverityLevel,
    EngineConfig,
    DomainType,
)


class AnomalyEngine:
    """Parametric real-time anomaly detection engine.

    Instantiate with an EngineConfig (or use a domain adapter to generate
    one), then call ``process()`` for each sensor reading.

    Thread Safety:
        Not thread-safe. Use one engine instance per processing thread
        or protect with external locking.

    Example::

        cfg = EngineConfig(lambda_=0.99, threshold=2.0)
        engine = AnomalyEngine(cfg)
        result = engine.process(SensorReading(phi=1.2, dphi=0.3, d2phi=-0.1))
        if result.alert:
            trigger_response(result)
    """

    __slots__ = (
        "_cfg",
        "_history",
        "_cycle_count",
        "_last_alert_time",
        "_hysteresis_state",
        "_ml_callback",
        "_stats",
    )

    def __init__(self, config: EngineConfig) -> None:
        self._cfg = config
        self._history: deque[AnomalyResult] = deque(maxlen=config.history_depth)
        self._cycle_count: int = 0
        self._last_alert_time: float = 0.0
        self._hysteresis_state: bool = False  # Current relay state for NAT
        self._ml_callback: Optional[Callable] = None
        self._stats = _EngineStats()

    @property
    def config(self) -> EngineConfig:
        return self._cfg

    @property
    def stats(self) -> dict:
        return self._stats.to_dict()

    def reconfigure(self, config: EngineConfig) -> None:
        """Hot-swap configuration without losing history."""
        self._cfg = config

    def register_ml_callback(self, callback: Callable[[SensorReading], float]) -> None:
        """Register an ML inference function for hybrid mode.

        The callback receives a SensorReading and must return a float
        ML contribution score. It must complete within the latency budget.
        """
        self._ml_callback = callback

    def process(self, reading: SensorReading) -> AnomalyResult:
        """Execute one detection cycle.

        This is the hot path. All computation is inlined for minimum
        latency. Mirrors the SVEP RTL 8-stage pipeline.

        Args:
            reading: Current sensor observation.

        Returns:
            AnomalyResult with severity, confidence, and recommended action.
        """
        t_start = time.perf_counter_ns()
        cfg = self._cfg

        # --- Stage 0: Input Capture ---
        phi = reading.phi
        dphi = reading.dphi
        d2phi = reading.d2phi

        # --- Stage 1: Psi Kernel ---
        # psi = phi * grad(phi) + lambda * laplacian(phi)
        psi_term1 = phi * dphi
        psi_term2 = cfg.lambda_ * d2phi
        psi = psi_term1 + psi_term2

        # --- Stage 2: Adaptive Sigma ---
        sigma_eff = cfg.sigma
        if cfg.error_flags != 0:
            sigma_eff += cfg.sigma_error_boost

        # --- Stage 3: Vector Chaos ---
        denominator = cfg.tau + EPSILON
        vector_chaos = (psi * sigma_eff) / denominator

        # --- Stage 4: Final Score (raw) ---
        s_final_raw = vector_chaos * cfg.kappa

        # --- Stage 5: ML Fusion (optional) ---
        ml_contribution = 0.0
        if cfg.ml_enabled and self._ml_callback is not None:
            try:
                ml_contribution = self._ml_callback(reading)
                s_final = (s_final_raw + ml_contribution) / 2.0
            except Exception:
                s_final = s_final_raw
                cfg.error_flags |= 0x02  # Low confidence flag
        else:
            s_final = s_final_raw

        # --- Stage 6: Confidence Scoring ---
        abs_vc = abs(vector_chaos)
        if abs_vc > cfg.threshold:
            raw_conf = 255.0 - (bin(cfg.error_flags).count("1") * 16.0)
            confidence = max(0.0, min(1.0, raw_conf / 255.0))
        else:
            confidence = 128.0 / 255.0  # ~0.502 baseline

        # --- Stage 7: Severity Assessment & Alert ---
        abs_sf = abs(s_final)
        t_lo, t_mid, t_hi = (
            cfg.threshold * cfg.severity_multipliers[0],
            cfg.threshold * cfg.severity_multipliers[1],
            cfg.threshold * cfg.severity_multipliers[2],
        )

        if abs_sf > t_hi:
            severity = SeverityLevel.EMERGENCY
        elif abs_sf > t_mid:
            severity = SeverityLevel.CRITICAL
        elif abs_sf > t_lo:
            severity = SeverityLevel.WARNING
        else:
            severity = SeverityLevel.NOMINAL

        alert = abs_sf > cfg.threshold and confidence >= cfg.confidence_min

        # --- Hysteresis Filter (NAT relay optimization) ---
        if cfg.hysteresis_enabled:
            alert = self._apply_hysteresis(alert, abs_sf, cfg)

        # --- Action Recommendation ---
        action = self._recommend_action(severity, alert, cfg.domain)

        # --- Timing ---
        t_end = time.perf_counter_ns()
        latency_us = (t_end - t_start) / 1000.0

        # --- Build Result ---
        result = AnomalyResult(
            psi=psi,
            vector_chaos=vector_chaos,
            s_final=s_final,
            severity=severity,
            confidence=confidence,
            alert=alert,
            latency_us=latency_us,
            timestamp=reading.timestamp,
            channel=reading.channel,
            metadata=reading.metadata,
            action=action,
        )

        # --- Update State ---
        self._history.append(result)
        self._cycle_count += 1
        if alert:
            self._last_alert_time = reading.timestamp
        self._stats.update(result, latency_us)

        return result

    def process_batch(self, readings: list[SensorReading]) -> list[AnomalyResult]:
        """Process a batch of readings sequentially."""
        return [self.process(r) for r in readings]

    def get_trend(self, window: int = 8) -> dict:
        """Compute trend statistics over the last ``window`` results."""
        if len(self._history) < 2:
            return {"trend": "insufficient_data", "slope": 0.0, "mean_psi": 0.0}

        recent = list(self._history)[-window:]
        psi_vals = [r.psi for r in recent]
        mean_psi = sum(psi_vals) / len(psi_vals)

        # Simple linear slope via least squares
        n = len(psi_vals)
        x_mean = (n - 1) / 2.0
        num = sum((i - x_mean) * (v - mean_psi) for i, v in enumerate(psi_vals))
        den = sum((i - x_mean) ** 2 for i in range(n))
        slope = num / den if den > 0 else 0.0

        if slope > 0.1:
            trend = "escalating"
        elif slope < -0.1:
            trend = "de-escalating"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "slope": round(slope, 6),
            "mean_psi": round(mean_psi, 6),
            "samples": n,
        }

    def reset(self) -> None:
        """Clear all state. Use when switching operational context."""
        self._history.clear()
        self._cycle_count = 0
        self._last_alert_time = 0.0
        self._hysteresis_state = False
        self._stats = _EngineStats()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _apply_hysteresis(
        self, raw_alert: bool, abs_sf: float, cfg: EngineConfig
    ) -> bool:
        """NAT relay hysteresis to reduce switching cycles.

        Switch cost = (threat * phi) + (energy_penalty / cycles_remaining)
        Only switch if cost exceeds hysteresis buffer (3 * phi ~ 4.854).
        """
        if raw_alert == self._hysteresis_state:
            return raw_alert  # No state change, no cost

        threat_level = abs_sf / cfg.threshold if cfg.threshold > 0 else 0.0
        energy_penalty = 50.0 * PHI ** -1  # 30.9 W nominal
        cycles_remaining = max(1e6 - self._cycle_count, 1.0)
        switch_cost = (threat_level * PHI) + (energy_penalty / cycles_remaining)

        if switch_cost > cfg.hysteresis_buffer:
            self._hysteresis_state = raw_alert
            return raw_alert
        else:
            return self._hysteresis_state  # Suppress transition

    @staticmethod
    def _recommend_action(
        severity: SeverityLevel, alert: bool, domain: DomainType
    ) -> str:
        """Map severity to domain-specific action string."""
        if domain == DomainType.INDUSTRIAL:
            if severity == SeverityLevel.EMERGENCY:
                return "EMERGENCY_SHUTDOWN"
            elif severity == SeverityLevel.CRITICAL:
                return "ISOLATE_SUBSYSTEM"
            elif severity == SeverityLevel.WARNING:
                return "DISPATCH_MAINTENANCE"
            else:
                return "MONITOR"
        else:  # TRAFFIC
            if severity == SeverityLevel.EMERGENCY:
                return "STOP"
            elif severity == SeverityLevel.CRITICAL:
                return "STOP"
            elif severity == SeverityLevel.WARNING:
                return "SLOW"
            else:
                return "PROCEED"


class _EngineStats:
    """Lightweight running statistics for engine telemetry."""

    __slots__ = (
        "total_cycles",
        "alert_count",
        "max_latency_us",
        "min_latency_us",
        "sum_latency_us",
        "max_psi",
        "max_s_final",
        "severity_counts",
    )

    def __init__(self) -> None:
        self.total_cycles = 0
        self.alert_count = 0
        self.max_latency_us = 0.0
        self.min_latency_us = float("inf")
        self.sum_latency_us = 0.0
        self.max_psi = 0.0
        self.max_s_final = 0.0
        self.severity_counts = {s.name: 0 for s in SeverityLevel}

    def update(self, result: AnomalyResult, latency_us: float) -> None:
        self.total_cycles += 1
        if result.alert:
            self.alert_count += 1
        self.max_latency_us = max(self.max_latency_us, latency_us)
        self.min_latency_us = min(self.min_latency_us, latency_us)
        self.sum_latency_us += latency_us
        self.max_psi = max(self.max_psi, abs(result.psi))
        self.max_s_final = max(self.max_s_final, abs(result.s_final))
        self.severity_counts[result.severity.name] += 1

    def to_dict(self) -> dict:
        avg = (
            self.sum_latency_us / self.total_cycles
            if self.total_cycles > 0
            else 0.0
        )
        return {
            "total_cycles": self.total_cycles,
            "alert_count": self.alert_count,
            "alert_rate": (
                round(self.alert_count / self.total_cycles, 4)
                if self.total_cycles > 0
                else 0.0
            ),
            "latency_us_avg": round(avg, 1),
            "latency_us_max": round(self.max_latency_us, 1),
            "latency_us_min": round(
                self.min_latency_us if self.min_latency_us != float("inf") else 0.0, 1
            ),
            "max_psi_observed": round(self.max_psi, 6),
            "max_s_final_observed": round(self.max_s_final, 6),
            "severity_distribution": dict(self.severity_counts),
        }
