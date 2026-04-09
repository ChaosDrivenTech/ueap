"""
Core data types for the Unified Edge Anomaly Platform.

All numeric representations use Python float (IEEE 754 double) for the
software implementation. The FPGA RTL targets Q8.16 fixed-point; this
module includes conversion utilities for hardware-in-the-loop testing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PHI: float = (1.0 + 5.0 ** 0.5) / 2.0          # 1.6180339887...
PHI_INV: float = 1.0 / PHI                       # 0.6180339887...
EPSILON: float = 1.0 / 256.0                     # ~0.00390625 (matches 24'h000100)
Q816_SCALE: int = 1 << 16                         # 65536 for Q8.16 fixed-point


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SeverityLevel(IntEnum):
    """Alert severity levels matching SVEP RTL severity_level encoding."""
    NOMINAL = 1
    WARNING = 3
    CRITICAL = 5
    EMERGENCY = 7


class DomainType(IntEnum):
    """Supported operational domains."""
    INDUSTRIAL = 0
    TRAFFIC = 1


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SensorReading:
    """A single time-stamped sensor observation.

    Attributes:
        phi:       Process field strength (state variable).
        dphi:      First derivative of field (rate of change).
        d2phi:     Second derivative of field (acceleration / Laplacian).
        timestamp: Unix epoch seconds (float for sub-ms precision).
        channel:   Sensor channel index (0-based).
        metadata:  Optional domain-specific payload.
    """
    phi: float
    dphi: float
    d2phi: float
    timestamp: float = field(default_factory=time.time)
    channel: int = 0
    metadata: Optional[dict] = None

    def to_fixed_point(self) -> tuple[int, int, int]:
        """Convert to Q8.16 integers for FPGA register writes."""
        return (
            int(self.phi * Q816_SCALE) & 0xFFFFFF,
            int(self.dphi * Q816_SCALE) & 0xFFFFFF,
            int(self.d2phi * Q816_SCALE) & 0xFFFFFF,
        )


@dataclass(frozen=True)
class AnomalyResult:
    """Output of a single detection cycle.

    Attributes:
        psi:              Raw instability metric (Psi kernel output).
        vector_chaos:     Scaled chaos vector V.
        s_final:          Final anomaly score after gain application.
        severity:         Discrete severity level.
        confidence:       Detection confidence [0.0, 1.0].
        alert:            True if s_final exceeds active threshold.
        latency_us:       Processing latency in microseconds.
        timestamp:        Result timestamp (Unix epoch).
        channel:          Originating sensor channel.
        action:           Recommended action string (domain-dependent).
    """
    psi: float
    vector_chaos: float
    s_final: float
    severity: SeverityLevel
    confidence: float
    alert: bool
    latency_us: float
    timestamp: float = field(default_factory=time.time)
    channel: int = 0
    action: str = "MONITOR"
    metadata: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "psi": round(self.psi, 6),
            "vector_chaos": round(self.vector_chaos, 6),
            "s_final": round(self.s_final, 6),
            "severity": self.severity.name,
            "severity_code": int(self.severity),
            "confidence": round(self.confidence, 4),
            "alert": self.alert,
            "latency_us": round(self.latency_us, 1),
            "timestamp": self.timestamp,
            "channel": self.channel,
            "action": self.action,
        }


@dataclass
class EngineConfig:
    """Parametric configuration for the anomaly detection engine.

    Default values match SVEP v2.0 register defaults.
    Domain adapters override these with domain-specific profiles.
    """
    # Core algorithm parameters (match SVEP register map)
    lambda_: float = 1.0          # REG_LAMBDA  0x0C  External influence scaling
    sigma: float = 1.0            # REG_SIGMA   0x10  Systemic pressure
    tau: float = 0.01             # REG_TAU     0x14  Time delay / lead time
    kappa: float = 1.0            # REG_KAPPA   0x18  Impulse gain coefficient (IGC)
    threshold: float = 2.0        # REG_THRESHOLD 0x20 Alert threshold
    confidence_min: float = 0.5   # REG_CONFIDENCE_MIN (128/255)

    # Adaptive sigma parameters
    sigma_error_boost: float = 1.0  # Added to sigma when error flags set
    error_flags: int = 0x00         # 8-bit error flag register

    # ML fusion (hybrid mode)
    ml_enabled: bool = False      # REG_ALGORITHM_SEL bit 0
    ml_weights: tuple = (0.25, 0.25, 0.25, 0.25)  # REG_ML_WEIGHT_0..3

    # Severity thresholds (derived from threshold register)
    # severity = 7 if s_final > threshold * 4
    # severity = 5 if s_final > threshold * 2
    # severity = 3 if s_final > threshold
    # severity = 1 otherwise
    severity_multipliers: tuple = (1.0, 2.0, 4.0)

    # Timing constraints
    max_latency_us: float = 450.0  # SVEP: 450us; NAT: 50000us

    # Domain identification
    domain: DomainType = DomainType.INDUSTRIAL
    domain_name: str = "industrial"

    # Ring buffer size for derivative computation
    history_depth: int = 16

    # Hysteresis (NAT relay optimization)
    hysteresis_enabled: bool = False
    hysteresis_buffer: float = 3.0 * PHI  # ~4.854

    def to_register_map(self) -> dict[int, int]:
        """Export as SVEP-compatible register map (address -> Q8.16 value)."""
        return {
            0x00: 0,  # PHI set per-sample
            0x04: 0,  # DPHI set per-sample
            0x08: 0,  # D2PHI set per-sample
            0x0C: int(self.lambda_ * Q816_SCALE) & 0xFFFFFF,
            0x10: int(self.sigma * Q816_SCALE) & 0xFFFFFF,
            0x14: int(self.tau * Q816_SCALE) & 0xFFFFFF,
            0x18: int(self.kappa * Q816_SCALE) & 0xFFFFFF,
            0x20: int(self.threshold * Q816_SCALE) & 0xFFFFFF,
            0x40: int(self.confidence_min * 255) & 0xFF,
            0x44: (0x01 if self.ml_enabled else 0x00) & 0x0F,
        }
