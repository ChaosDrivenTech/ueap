"""
Performance Metrics & Benchmarking
====================================
Utilities for measuring engine performance, latency compliance,
and generating investor-ready benchmark reports.
"""

from __future__ import annotations

import time
import statistics
from dataclasses import dataclass, field
from typing import Optional

from ueap.core.types import AnomalyResult, SeverityLevel


@dataclass
class BenchmarkResult:
    """Results from a performance benchmark run."""
    domain: str
    total_samples: int
    duration_s: float
    throughput_hz: float
    latency_us_mean: float
    latency_us_median: float
    latency_us_p95: float
    latency_us_p99: float
    latency_us_max: float
    latency_budget_us: float
    latency_compliance_pct: float
    alert_count: int
    alert_rate: float
    severity_distribution: dict[str, int]

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "total_samples": self.total_samples,
            "duration_s": round(self.duration_s, 3),
            "throughput_hz": round(self.throughput_hz, 1),
            "latency": {
                "mean_us": round(self.latency_us_mean, 2),
                "median_us": round(self.latency_us_median, 2),
                "p95_us": round(self.latency_us_p95, 2),
                "p99_us": round(self.latency_us_p99, 2),
                "max_us": round(self.latency_us_max, 2),
                "budget_us": self.latency_budget_us,
                "compliance_pct": round(self.latency_compliance_pct, 2),
            },
            "detection": {
                "alert_count": self.alert_count,
                "alert_rate": round(self.alert_rate, 4),
                "severity_distribution": self.severity_distribution,
            },
        }

    def summary(self) -> str:
        lines = [
            f"  Domain:         {self.domain}",
            f"  Samples:        {self.total_samples:,}",
            f"  Duration:       {self.duration_s:.3f}s",
            f"  Throughput:     {self.throughput_hz:,.1f} Hz",
            f"  Latency mean:   {self.latency_us_mean:.2f} us",
            f"  Latency p99:    {self.latency_us_p99:.2f} us",
            f"  Latency max:    {self.latency_us_max:.2f} us",
            f"  Budget:         {self.latency_budget_us:.0f} us",
            f"  Compliance:     {self.latency_compliance_pct:.2f}%",
            f"  Alerts:         {self.alert_count} ({self.alert_rate:.2%})",
        ]
        return "\n".join(lines)


def benchmark_pipeline(
    pipeline,
    readings: list,
    domain_name: str = "unknown",
) -> BenchmarkResult:
    """Run a full benchmark on a DetectionPipeline.

    Args:
        pipeline:    Initialized DetectionPipeline instance.
        readings:    List of SensorReading objects.
        domain_name: Label for the benchmark.

    Returns:
        BenchmarkResult with latency and detection statistics.
    """
    latencies = []
    alerts = 0
    severities = {s.name: 0 for s in SeverityLevel}

    t_start = time.perf_counter()

    for reading in readings:
        result = pipeline.ingest_reading(reading)
        latencies.append(result.latency_us)
        if result.alert:
            alerts += 1
        severities[result.severity.name] += 1

    t_end = time.perf_counter()
    duration = t_end - t_start
    n = len(latencies)

    if n == 0:
        raise ValueError("No samples processed")

    latencies.sort()
    budget = pipeline.engine.config.max_latency_us
    compliant = sum(1 for l in latencies if l <= budget)

    return BenchmarkResult(
        domain=domain_name,
        total_samples=n,
        duration_s=duration,
        throughput_hz=n / duration if duration > 0 else 0,
        latency_us_mean=statistics.mean(latencies),
        latency_us_median=statistics.median(latencies),
        latency_us_p95=latencies[int(n * 0.95)],
        latency_us_p99=latencies[int(n * 0.99)],
        latency_us_max=latencies[-1],
        latency_budget_us=budget,
        latency_compliance_pct=(compliant / n) * 100.0,
        alert_count=alerts,
        alert_rate=alerts / n,
        severity_distribution=severities,
    )
