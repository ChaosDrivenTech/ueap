#!/usr/bin/env python3
"""
UEAP Standalone Test Runner
============================
Runs the full test suite without external dependencies (no pytest needed).
"""

import sys
import os
import time
import math
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ueap.core.types import (
    SensorReading, AnomalyResult, EngineConfig, SeverityLevel, DomainType,
    PHI, PHI_INV, EPSILON, Q816_SCALE,
)
from ueap.core.engine import AnomalyEngine
from ueap.core.pipeline import DetectionPipeline
from ueap.adapters.industrial import IndustrialAdapter
from ueap.adapters.traffic import TrafficAdapter
from ueap.simulator.generators import IndustrialSimulator, TrafficSimulator
from ueap.utils.metrics import benchmark_pipeline


# ===================================================================
# Test Framework
# ===================================================================

_passed = 0
_failed = 0
_errors = []

def test(name):
    def decorator(fn):
        global _passed, _failed
        try:
            fn()
            _passed += 1
            print(f"  \033[32mPASS\033[0m  {name}")
        except AssertionError as e:
            _failed += 1
            _errors.append((name, str(e), traceback.format_exc()))
            print(f"  \033[31mFAIL\033[0m  {name}: {e}")
        except Exception as e:
            _failed += 1
            _errors.append((name, str(e), traceback.format_exc()))
            print(f"  \033[31mERROR\033[0m {name}: {type(e).__name__}: {e}")
        return fn
    return decorator


def section(title):
    print(f"\n\033[1;36m{'='*60}\033[0m")
    print(f"\033[1;36m  {title}\033[0m")
    print(f"\033[1;36m{'='*60}\033[0m")


# ===================================================================
# Constants
# ===================================================================
section("Constants")

@test("PHI value correct")
def _():
    assert abs(PHI - 1.6180339887498949) < 1e-12

@test("PHI inverse correct")
def _():
    assert abs(PHI_INV - 0.6180339887498949) < 1e-12

@test("PHI * PHI_INV = 1.0")
def _():
    assert abs(PHI * PHI_INV - 1.0) < 1e-15

@test("PHI^2 = PHI + 1 (golden ratio identity)")
def _():
    assert abs(PHI ** 2 - PHI - 1.0) < 1e-14

@test("EPSILON = 1/256")
def _():
    assert abs(EPSILON - 1.0 / 256.0) < 1e-15

@test("Q816_SCALE = 65536")
def _():
    assert Q816_SCALE == 65536


# ===================================================================
# SensorReading
# ===================================================================
section("SensorReading")

@test("Creation with defaults")
def _():
    r = SensorReading(phi=1.0, dphi=0.5, d2phi=-0.1)
    assert r.phi == 1.0
    assert r.dphi == 0.5
    assert r.d2phi == -0.1
    assert r.channel == 0

@test("Fixed-point conversion Q8.16")
def _():
    r = SensorReading(phi=1.0, dphi=0.5, d2phi=0.25)
    fp = r.to_fixed_point()
    assert fp[0] == 65536       # 1.0 * 2^16
    assert fp[1] == 32768       # 0.5 * 2^16
    assert fp[2] == 16384       # 0.25 * 2^16

@test("Immutability")
def _():
    r = SensorReading(phi=1.0, dphi=0.5, d2phi=-0.1)
    try:
        r.phi = 2.0
        assert False, "Should have raised"
    except (AttributeError, TypeError):
        pass  # Expected


# ===================================================================
# EngineConfig
# ===================================================================
section("EngineConfig")

@test("Default values match SVEP v2.0")
def _():
    cfg = EngineConfig()
    assert cfg.lambda_ == 1.0
    assert cfg.sigma == 1.0
    assert cfg.tau == 0.01
    assert cfg.kappa == 1.0
    assert cfg.threshold == 2.0

@test("Register map export")
def _():
    cfg = EngineConfig()
    regs = cfg.to_register_map()
    assert regs[0x0C] == int(1.0 * Q816_SCALE) & 0xFFFFFF  # lambda
    assert regs[0x10] == int(1.0 * Q816_SCALE) & 0xFFFFFF  # sigma
    assert 0x20 in regs  # threshold
    assert 0x40 in regs  # confidence_min


# ===================================================================
# Core Engine - Psi Kernel
# ===================================================================
section("Core Engine - Psi Kernel")

@test("Psi = phi * dphi + lambda * d2phi")
def _():
    cfg = EngineConfig(lambda_=1.0)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
    result = eng.process(r)
    expected = 2.0 * 3.0 + 1.0 * 1.0  # 7.0
    assert abs(result.psi - expected) < 1e-10, f"Got {result.psi}, expected {expected}"

@test("Psi with lambda=0.5")
def _():
    cfg = EngineConfig(lambda_=0.5)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=4.0, dphi=2.0, d2phi=6.0)
    result = eng.process(r)
    expected = 4.0 * 2.0 + 0.5 * 6.0  # 11.0
    assert abs(result.psi - expected) < 1e-10

@test("Vector chaos = (Psi * sigma) / (tau + epsilon)")
def _():
    cfg = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
    result = eng.process(r)
    psi = 7.0
    expected_v = (psi * 1.0) / (0.01 + EPSILON)
    assert abs(result.vector_chaos - expected_v) < 1e-6

@test("S_final = V * kappa")
def _():
    cfg = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01, kappa=2.0)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
    result = eng.process(r)
    psi = 7.0
    v = (psi * 1.0) / (0.01 + EPSILON)
    expected_sf = v * 2.0
    assert abs(result.s_final - expected_sf) < 1e-6


# ===================================================================
# Severity & Alert
# ===================================================================
section("Severity & Alerting")

@test("NOMINAL for low instability")
def _():
    cfg = EngineConfig(threshold=2.0)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=0.001, dphi=0.001, d2phi=0.001)
    result = eng.process(r)
    assert result.severity == SeverityLevel.NOMINAL
    assert not result.alert
    assert result.action == "MONITOR"

@test("Alert triggered on high instability")
def _():
    cfg = EngineConfig(threshold=0.1)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=5.0, dphi=10.0, d2phi=5.0)
    result = eng.process(r)
    assert result.alert
    assert result.severity >= SeverityLevel.WARNING

@test("Severity escalation is monotonic")
def _():
    cfg = EngineConfig(threshold=1.0)
    eng = AnomalyEngine(cfg)
    results = []
    for scale in [0.0001, 0.001, 0.01, 0.1, 1.0, 5.0]:
        r = SensorReading(phi=scale, dphi=scale * 2, d2phi=scale)
        results.append(eng.process(r))
    for i in range(1, len(results)):
        assert results[i].severity >= results[i-1].severity, \
            f"Severity decreased at index {i}: {results[i].severity} < {results[i-1].severity}"

@test("EMERGENCY for very high instability")
def _():
    cfg = EngineConfig(threshold=1.0, kappa=1.0)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=100.0, dphi=100.0, d2phi=100.0)
    result = eng.process(r)
    assert result.severity == SeverityLevel.EMERGENCY

@test("Industrial EMERGENCY action = EMERGENCY_SHUTDOWN")
def _():
    cfg = EngineConfig(threshold=0.001, domain=DomainType.INDUSTRIAL)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=10.0, dphi=10.0, d2phi=10.0)
    result = eng.process(r)
    assert result.action == "EMERGENCY_SHUTDOWN"

@test("Traffic EMERGENCY action = STOP")
def _():
    cfg = EngineConfig(threshold=0.001, domain=DomainType.TRAFFIC)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=10.0, dphi=10.0, d2phi=10.0)
    result = eng.process(r)
    assert result.action == "STOP"


# ===================================================================
# Edge Cases
# ===================================================================
section("Edge Cases & Robustness")

@test("Zero inputs: no crash, finite output")
def _():
    eng = AnomalyEngine(EngineConfig())
    r = SensorReading(phi=0.0, dphi=0.0, d2phi=0.0)
    result = eng.process(r)
    assert math.isfinite(result.psi)
    assert math.isfinite(result.vector_chaos)
    assert math.isfinite(result.s_final)

@test("Large inputs: no overflow")
def _():
    eng = AnomalyEngine(EngineConfig())
    r = SensorReading(phi=1e6, dphi=1e6, d2phi=1e6)
    result = eng.process(r)
    assert math.isfinite(result.psi)
    assert math.isfinite(result.s_final)

@test("Negative inputs: correct Psi sign")
def _():
    eng = AnomalyEngine(EngineConfig(lambda_=1.0))
    r = SensorReading(phi=-5.0, dphi=-3.0, d2phi=-1.0)
    result = eng.process(r)
    expected = (-5.0) * (-3.0) + 1.0 * (-1.0)  # 14.0
    assert abs(result.psi - expected) < 1e-10

@test("Very small tau: EPSILON prevents division by zero")
def _():
    cfg = EngineConfig(tau=0.0)
    eng = AnomalyEngine(cfg)
    r = SensorReading(phi=1.0, dphi=1.0, d2phi=1.0)
    result = eng.process(r)
    assert math.isfinite(result.vector_chaos)
    # V = (2.0 * 1.0) / EPSILON
    expected_v = 2.0 / EPSILON
    assert abs(result.vector_chaos - expected_v) < 1e-6


# ===================================================================
# Engine Statistics & Trend
# ===================================================================
section("Statistics & Trend Detection")

@test("Stats accumulate correctly")
def _():
    eng = AnomalyEngine(EngineConfig())
    for i in range(100):
        r = SensorReading(phi=1.0 + i * 0.01, dphi=0.1, d2phi=0.01)
        eng.process(r)
    stats = eng.stats
    assert stats["total_cycles"] == 100
    assert stats["latency_us_avg"] > 0
    assert stats["latency_us_max"] >= stats["latency_us_avg"]

@test("Trend detects escalation")
def _():
    eng = AnomalyEngine(EngineConfig())
    for i in range(20):
        r = SensorReading(phi=1.0 + i * 0.5, dphi=0.5 + i * 0.3, d2phi=0.1 + i * 0.1)
        eng.process(r)
    trend = eng.get_trend()
    assert trend["trend"] == "escalating"
    assert trend["slope"] > 0

@test("Reset clears all state")
def _():
    eng = AnomalyEngine(EngineConfig())
    for i in range(10):
        eng.process(SensorReading(phi=float(i), dphi=0.1, d2phi=0.01))
    eng.reset()
    assert eng.stats["total_cycles"] == 0

@test("Batch processing")
def _():
    eng = AnomalyEngine(EngineConfig())
    readings = [SensorReading(phi=i * 0.5, dphi=0.1, d2phi=0.01) for i in range(50)]
    results = eng.process_batch(readings)
    assert len(results) == 50
    assert all(isinstance(r, AnomalyResult) for r in results)

@test("Result serialization (to_dict)")
def _():
    eng = AnomalyEngine(EngineConfig())
    r = SensorReading(phi=1.0, dphi=0.5, d2phi=0.1)
    result = eng.process(r)
    d = result.to_dict()
    assert "psi" in d
    assert "severity" in d
    assert "latency_us" in d
    assert isinstance(d["severity"], str)


# ===================================================================
# Detection Pipeline
# ===================================================================
section("Detection Pipeline")

@test("Auto-derivative computation (3 samples needed)")
def _():
    cfg = EngineConfig()
    pipe = DetectionPipeline(cfg, num_channels=1, sample_rate_hz=100.0)
    t = time.time()
    assert pipe.ingest(0, 1.0, t) is None
    assert pipe.ingest(0, 1.1, t + 0.01) is None
    result = pipe.ingest(0, 1.3, t + 0.02)
    assert result is not None
    assert isinstance(result, AnomalyResult)

@test("Multi-channel independence")
def _():
    cfg = EngineConfig()
    pipe = DetectionPipeline(cfg, num_channels=4, sample_rate_hz=100.0)
    t = time.time()
    for ch in range(4):
        for i in range(5):
            pipe.ingest(ch, 1.0 + i * 0.1 + ch * 0.5, t + i * 0.01)
    status = pipe.get_channel_status()
    assert len(status) == 4
    for ch in range(4):
        assert status[ch]["samples_buffered"] == 5

@test("System status report")
def _():
    cfg = EngineConfig(domain_name="test_domain")
    pipe = DetectionPipeline(cfg, num_channels=1, sample_rate_hz=100.0)
    t = time.time()
    for i in range(10):
        pipe.ingest(0, 1.0 + i * 0.1, t + i * 0.01)
    status = pipe.get_system_status()
    assert status["domain"] == "test_domain"
    assert status["total_processed"] > 0


# ===================================================================
# Industrial Adapter
# ===================================================================
section("Industrial Adapter (SVEP Profile)")

@test("Default config matches SVEP v2.0")
def _():
    adapter = IndustrialAdapter()
    cfg = adapter.get_default_config()
    assert cfg.domain == DomainType.INDUSTRIAL
    assert cfg.max_latency_us == 450.0
    assert cfg.lambda_ == 1.0
    assert cfg.ml_enabled is True

@test("Electrical input translation")
def _():
    adapter = IndustrialAdapter()
    raw = {"current": 100.0, "voltage": 240.0, "temperature": 65.0}
    readings = adapter.translate_sensor_data(raw)
    assert len(readings) == 1
    assert abs(readings[0].phi - 24.0) < 1e-10  # 100 * 240 / 1000

@test("Modbus Q8.16 input translation")
def _():
    adapter = IndustrialAdapter()
    raw = {"modbus_registers": [65536, 32768, 16384]}
    readings = adapter.translate_sensor_data(raw)
    assert len(readings) == 1
    assert abs(readings[0].phi - 1.0) < 1e-6

@test("Multi-channel input")
def _():
    adapter = IndustrialAdapter()
    raw = {"channels": [
        {"id": 0, "value": 1.0, "dphi": 0.1, "d2phi": 0.01},
        {"id": 1, "value": 2.0, "dphi": 0.2, "d2phi": 0.02},
        {"id": 5, "value": 3.0, "dphi": 0.3, "d2phi": 0.03},
    ]}
    readings = adapter.translate_sensor_data(raw)
    assert len(readings) == 3

@test("GOOSE alert payload on emergency")
def _():
    adapter = IndustrialAdapter()
    result = AnomalyResult(
        psi=10.0, vector_chaos=50.0, s_final=50.0,
        severity=SeverityLevel.EMERGENCY, confidence=0.95,
        alert=True, latency_us=200.0,
    )
    payload = adapter.format_action(result)
    assert payload["goose_priority"] is True
    assert payload["protective_action"] == "trip_circuit_breaker"
    assert "modbus_output" in payload

@test("End-to-end industrial processing")
def _():
    adapter = IndustrialAdapter()
    adapter.setup(num_channels=1, sample_rate_hz=1000.0)
    raw = {"current": 500.0, "voltage": 400.0, "temperature": 80.0,
           "dphi": 5.0, "d2phi": 2.0}
    results = adapter.process_raw(raw)
    assert len(results) == 1
    assert results[0]["type"] == "industrial_alert"


# ===================================================================
# Traffic Adapter
# ===================================================================
section("Traffic Adapter (NAT/URIF-AFAD Profile)")

@test("Default config matches NAT spec")
def _():
    adapter = TrafficAdapter()
    cfg = adapter.get_default_config()
    assert cfg.domain == DomainType.TRAFFIC
    assert cfg.max_latency_us == 50000.0
    assert cfg.hysteresis_enabled is True
    assert abs(cfg.hysteresis_buffer - 3.0 * PHI) < 1e-10

@test("SAM state input translation (phi = density * PHI)")
def _():
    adapter = TrafficAdapter()
    raw = {"density": 0.5, "speed_var": 10.0, "collision_risk": 0.8}
    readings = adapter.translate_sensor_data(raw)
    assert len(readings) == 1
    assert abs(readings[0].phi - 0.5 * PHI) < 1e-10

@test("Vehicle list input")
def _():
    adapter = TrafficAdapter()
    raw = {
        "vehicles": [
            {"speed": 35, "distance": 50},
            {"speed": 40, "distance": 30},
            {"speed": 25, "distance": 15},
        ],
        "weather": {},
    }
    readings = adapter.translate_sensor_data(raw)
    assert len(readings) == 1
    assert readings[0].phi > 0

@test("Weather amplifies collision risk")
def _():
    adapter = TrafficAdapter()
    vehicles = [{"speed": 40, "distance": 20} for _ in range(5)]
    r_clear = adapter.translate_sensor_data({"vehicles": vehicles, "weather": {}})
    r_rain = adapter.translate_sensor_data({"vehicles": vehicles, "weather": {"rain": True, "ice": True}})
    assert abs(r_rain[0].d2phi) > abs(r_clear[0].d2phi)

@test("MUTCD-compliant STOP output")
def _():
    adapter = TrafficAdapter()
    result = AnomalyResult(
        psi=5.0, vector_chaos=10.0, s_final=12.0,
        severity=SeverityLevel.EMERGENCY, confidence=0.9,
        alert=True, latency_us=30000.0,
    )
    payload = adapter.format_action(result)
    assert payload["paddle_state"] == "STOP"
    assert payload["mutcd_compliant"] is True
    assert payload["wzdx_status"] == "closed"

@test("Relay health computation")
def _():
    adapter = TrafficAdapter()
    health = adapter.compute_relay_health(500_000)
    assert health["remaining_cycles"] == 500_000
    assert health["utilization_pct"] == 50.0
    assert health["duty_cycle"] == round(PHI_INV, 4)

@test("End-to-end traffic processing")
def _():
    adapter = TrafficAdapter()
    adapter.setup(num_channels=1, sample_rate_hz=10.0)
    raw = {
        "vehicles": [{"speed": 45, "distance": 5}, {"speed": 50, "distance": 3}],
        "weather": {"rain": True},
    }
    results = adapter.process_raw(raw)
    assert len(results) == 1
    assert results[0]["type"] == "traffic_control"


# ===================================================================
# Simulators
# ===================================================================
section("Data Simulators")

@test("Industrial simulator generates correct count")
def _():
    sim = IndustrialSimulator(seed=42)
    readings = list(sim.generate("mixed", duration_s=5.0, sample_rate_hz=100.0))
    assert len(readings) == 500
    assert all(isinstance(r, SensorReading) for r in readings)

@test("Traffic simulator generates correct count")
def _():
    sim = TrafficSimulator(seed=123)
    data = list(sim.generate("mixed", duration_s=10.0, sample_rate_hz=10.0))
    assert len(data) == 100
    assert all("vehicles" in d for d in data)

@test("Industrial failure scenario triggers alerts")
def _():
    sim = IndustrialSimulator(seed=42)
    cfg = EngineConfig(threshold=2.0)
    eng = AnomalyEngine(cfg)
    alerts = []
    for reading in sim.generate("failure", duration_s=5.0, sample_rate_hz=100.0):
        result = eng.process(reading)
        if result.alert:
            alerts.append(result)
    assert len(alerts) > 0, "No alerts detected during failure scenario"
    assert any(a.severity >= SeverityLevel.CRITICAL for a in alerts)


# ===================================================================
# Benchmark
# ===================================================================
section("Benchmark & Performance")

@test("Industrial benchmark completes")
def _():
    adapter = IndustrialAdapter()
    adapter.setup(num_channels=1, sample_rate_hz=1000.0)
    sim = IndustrialSimulator(seed=42)
    readings = list(sim.generate("mixed", duration_s=10.0, sample_rate_hz=100.0))
    result = benchmark_pipeline(adapter.pipeline, readings, "industrial")
    assert result.total_samples == 1000
    assert result.throughput_hz > 1000  # Should be MUCH faster than real-time
    assert result.latency_compliance_pct > 0

@test("Traffic benchmark completes")
def _():
    adapter = TrafficAdapter()
    adapter.setup(num_channels=1, sample_rate_hz=10.0)
    sim = TrafficSimulator(seed=123)
    raw_data = list(sim.generate("mixed", duration_s=10.0, sample_rate_hz=10.0))
    readings = []
    for rd in raw_data:
        translated = adapter.translate_sensor_data(rd)
        readings.extend(translated)
    result = benchmark_pipeline(adapter.pipeline, readings, "traffic")
    assert result.total_samples > 0
    assert result.latency_compliance_pct > 0

@test("Benchmark report serialization")
def _():
    adapter = IndustrialAdapter()
    adapter.setup(num_channels=1, sample_rate_hz=1000.0)
    sim = IndustrialSimulator(seed=42)
    readings = list(sim.generate("normal", duration_s=1.0, sample_rate_hz=100.0))
    result = benchmark_pipeline(adapter.pipeline, readings, "industrial")
    d = result.to_dict()
    assert "latency" in d
    assert "detection" in d
    assert d["latency"]["budget_us"] == 450.0


# ===================================================================
# Cross-Domain Unification Proof
# ===================================================================
section("Cross-Domain Unification Proof")

@test("Same engine class serves both domains")
def _():
    ind = IndustrialAdapter()
    trf = TrafficAdapter()
    eng_ind = AnomalyEngine(ind.get_default_config())
    eng_trf = AnomalyEngine(trf.get_default_config())
    assert type(eng_ind) is type(eng_trf)

@test("Identical input + identical params = identical Psi")
def _():
    r = SensorReading(phi=2.0, dphi=1.0, d2phi=0.5)
    cfg1 = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01, kappa=1.0, domain=DomainType.INDUSTRIAL)
    cfg2 = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01, kappa=1.0, domain=DomainType.TRAFFIC)
    res1 = AnomalyEngine(cfg1).process(r)
    res2 = AnomalyEngine(cfg2).process(r)
    assert abs(res1.psi - res2.psi) < 1e-15, f"Psi mismatch: {res1.psi} vs {res2.psi}"
    assert abs(res1.vector_chaos - res2.vector_chaos) < 1e-15
    assert abs(res1.s_final - res2.s_final) < 1e-15

@test("Same severity maps to different domain actions")
def _():
    r = SensorReading(phi=10.0, dphi=20.0, d2phi=10.0)
    cfg_ind = EngineConfig(threshold=0.1, domain=DomainType.INDUSTRIAL)
    cfg_trf = EngineConfig(threshold=0.1, domain=DomainType.TRAFFIC)
    res_ind = AnomalyEngine(cfg_ind).process(r)
    res_trf = AnomalyEngine(cfg_trf).process(r)
    assert res_ind.severity == res_trf.severity
    assert res_ind.action != res_trf.action  # Different domain actions

@test("Parameter variation changes detection sensitivity")
def _():
    r = SensorReading(phi=1.5, dphi=0.5, d2phi=0.3)
    cfg_sensitive = EngineConfig(threshold=0.5, kappa=2.0)
    cfg_relaxed = EngineConfig(threshold=5.0, kappa=0.5)
    res_s = AnomalyEngine(cfg_sensitive).process(r)
    res_r = AnomalyEngine(cfg_relaxed).process(r)
    assert res_s.severity >= res_r.severity


# ===================================================================
# Report
# ===================================================================

print(f"\n{'='*60}")
print(f"  UEAP TEST RESULTS")
print(f"{'='*60}")
print(f"  \033[32mPassed: {_passed}\033[0m")
print(f"  \033[31mFailed: {_failed}\033[0m")
print(f"  Total:  {_passed + _failed}")
print(f"{'='*60}")

if _errors:
    print(f"\n\033[31mFailed Tests:\033[0m")
    for name, msg, tb in _errors:
        print(f"\n  --- {name} ---")
        print(f"  {msg}")
        for line in tb.strip().split('\n')[-3:]:
            print(f"    {line}")

if _failed > 0:
    sys.exit(1)
else:
    print(f"\n\033[32;1m  ALL {_passed} TESTS PASSED\033[0m\n")
    sys.exit(0)
