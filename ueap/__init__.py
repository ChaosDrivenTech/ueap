"""
UEAP - Unified Edge Anomaly Platform
=====================================
Chaos Driven Technologies (CDT)

A parametric, real-time anomaly detection engine that unifies industrial
process monitoring (SVEP) and traffic safety systems (NAT/URIF-AFAD)
into a single product with domain-specific sensor frontends.

Core Algorithm:
    Psi = phi * grad_phi + lambda_ * laplacian_phi
    V   = (Psi * sigma) / (tau + epsilon)
    S   = V * kappa

One algorithm. Two markets. Shared firmware.
"""

__version__ = "2.0.0"
__author__ = "A.A. Stevens / Chaos Driven Technologies"
__license__ = "Proprietary"

from ueap.core.engine import AnomalyEngine
from ueap.core.types import (
    SensorReading,
    AnomalyResult,
    SeverityLevel,
    EngineConfig,
)
from ueap.adapters.industrial import IndustrialAdapter
from ueap.adapters.traffic import TrafficAdapter

__all__ = [
    "AnomalyEngine",
    "SensorReading",
    "AnomalyResult",
    "SeverityLevel",
    "EngineConfig",
    "IndustrialAdapter",
    "TrafficAdapter",
]
