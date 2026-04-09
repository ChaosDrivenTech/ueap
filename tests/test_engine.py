"""
Comprehensive test suite for the UEAP core engine.
Run: python -m pytest tests/ -v
"""

import math
import time
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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
# Core Constants
# ===================================================================

class TestConstants:
    def test_phi_value(self):
        assert abs(PHI - 1.6180339887498949) < 1e-12

    def test_phi_inverse(self):
        assert abs(PHI_INV - 0.6180339887498949) < 1e-12

    def test_phi_identity(self):
        """phi * phi_inv = 1.0"""
        assert abs(PHI * PHI_INV - 1.0) < 1e-15

    def test_phi_quadratic(self):
        """phi^2 = phi + 1"""
        assert abs(PHI ** 2 - PHI - 1.0) < 1e-14

    def test_epsilon(self):
        assert abs(EPSILON - 1.0 / 256.0) < 1e-15


# ===================================================================
# SensorReading
# ===================================================================

class TestSensorReading:
    def test_creation(self):
        r = SensorReading(phi=1.0, dphi=0.5, d2phi=-0.1)
        assert r.phi == 1.0
        assert r.dphi == 0.5
        assert r.d2phi == -0.1
        assert r.channel == 0

    def test_immutable(self):
        r = SensorReading(phi=1.0, dphi=0.5, d2phi=-0.1)
        with pytest.raises(AttributeError):
            r.phi = 2.0

    def test_fixed_point_conversion(self):
        r = SensorReading(phi=1.0, dphi=0.5, d2phi=-0.25)
        fp = r.to_fixed_point()
        assert fp[0] == 65536       # 1.0 * 2^16
        assert fp[1] == 32768       # 0.5 * 2^16
        # Negative values: masked to 24-bit
        assert fp[2] == (int(-0.25 * Q816_SCALE) & 0xFFFFFF)


# ===================================================================
# Engine Config
# ===================================================================

class TestEngineConfig:
    def test_defaults(self):
        cfg = EngineConfig()
        assert cfg.lambda_ == 1.0
        assert cfg.sigma == 1.0
        assert cfg.tau == 0.01
        assert cfg.kappa == 1.0
        assert cfg.threshold == 2.0

    def test_register_map(self):
        cfg = EngineConfig()
        regs = cfg.to_register_map()
        assert regs[0x0C] == int(1.0 * Q816_SCALE) & 0xFFFFFF  # lambda
        assert regs[0x10] == int(1.0 * Q816_SCALE) & 0xFFFFFF  # sigma
        assert regs[0x44] == 0x00  # ml not enabled by default in base config
        # Confidence min: 0.5 * 255 = 127
        assert regs[0x40] == 127


# ===================================================================
# Core Engine Algorithm
# ===================================================================

class TestAnomalyEngine:
    def setup_method(self):
        self.cfg = EngineConfig(
            lambda_=1.0, sigma=1.0, tau=0.01, kappa=1.0,
            threshold=2.0, confidence_min=0.5,
        )
        self.engine = AnomalyEngine(self.cfg)

    def test_nominal_reading(self):
        """Low phi, low derivatives -> NOMINAL, no alert."""
        r = SensorReading(phi=0.5, dphi=0.01, d2phi=0.001)
        result = self.engine.process(r)
        assert result.severity == SeverityLevel.NOMINAL
        assert not result.alert
        assert result.action == "MONITOR"

    def test_psi_calculation(self):
        """Verify Psi = phi * dphi + lambda * d2phi."""
        r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
        result = self.engine.process(r)
        expected_psi = 2.0 * 3.0 + 1.0 * 1.0  # 7.0
        assert abs(result.psi - expected_psi) < 1e-10

    def test_vector_chaos_calculation(self):
        """Verify V = (Psi * sigma) / (tau + epsilon)."""
        r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
        result = self.engine.process(r)
        psi = 7.0
        expected_v = (psi * 1.0) / (0.01 + EPSILON)
        assert abs(result.vector_chaos - expected_v) < 1e-6

    def test_sfinal_calculation(self):
        """Verify S_final = V * kappa."""
        r = SensorReading(phi=2.0, dphi=3.0, d2phi=1.0)
        result = self.engine.process(r)
        psi = 7.0
        v = (psi * 1.0) / (0.01 + EPSILON)
        expected_sf = v * 1.0
        assert abs(result.s_final - expected_sf) < 1e-6

    def test_alert_triggered(self):
        """High instability should trigger alert."""
        r = SensorReading(phi=5.0, dphi=10.0, d2phi=5.0)
        result = self.engine.process(r)
        assert result.alert
        assert result.severity in (SeverityLevel.WARNING, SeverityLevel.CRITICAL, SeverityLevel.EMERGENCY)

    def test_severity_escalation(self):
        """Severity increases with s_final magnitude."""
        results = []
        for scale in [0.001, 0.01, 0.1, 1.0, 5.0]:
            r = SensorReading(phi=scale, dphi=scale * 2, d2phi=scale)
            results.append(self.engine.process(r))

        severities = [r.severity for r in results]
        # Should be non-decreasing (higher input -> higher severity)
        for i in range(1, len(severities)):
            assert severities[i] >= severities[i - 1]

    def test_confidence_with_errors(self):
        """Error flags should reduce confidence."""
        cfg_clean = EngineConfig(threshold=0.001)
        cfg_error = EngineConfig(threshold=0.001, error_flags=0x0F)

        eng_clean = AnomalyEngine(cfg_clean)
        eng_error = AnomalyEngine(cfg_error)

        r = SensorReading(phi=5.0, dphi=10.0, d2phi=5.0)
        res_clean = eng_clean.process(r)
        res_error = eng_error.process(r)

        assert res_clean.confidence >= res_error.confidence

    def test_latency_tracking(self):
        """Latency should be measured and positive."""
        r = SensorReading(phi=1.0, dphi=0.1, d2phi=0.01)
        result = self.engine.process(r)
        assert result.latency_us >= 0
        assert result.latency_us < 10000  # Should be well under 10ms on any hardware

    def test_stats_accumulation(self):
        """Engine stats should accumulate over multiple cycles."""
        for i in range(100):
            r = SensorReading(phi=1.0 + i * 0.01, dphi=0.1, d2phi=0.01)
            self.engine.process(r)

        stats = self.engine.stats
        assert stats["total_cycles"] == 100
        assert stats["latency_us_avg"] > 0

    def test_trend_computation(self):
        """Trend should detect escalating instability."""
        for i in range(20):
            r = SensorReading(phi=1.0 + i * 0.5, dphi=0.5 + i * 0.3, d2phi=0.1 + i * 0.1)
            self.engine.process(r)

        trend = self.engine.get_trend()
        assert trend["trend"] == "escalating"
        assert trend["slope"] > 0

    def test_reset(self):
        """Reset should clear all state."""
        for i in range(10):
            r = SensorReading(phi=float(i), dphi=0.1, d2phi=0.01)
            self.engine.process(r)

        self.engine.reset()
        stats = self.engine.stats
        assert stats["total_cycles"] == 0

    def test_batch_processing(self):
        readings = [SensorReading(phi=i * 0.5, dphi=0.1, d2phi=0.01) for i in range(50)]
        results = self.engine.process_batch(readings)
        assert len(results) == 50
        assert all(isinstance(r, AnomalyResult) for r in results)

    def test_zero_inputs(self):
        """Engine should handle zero inputs gracefully (no division by zero)."""
        r = SensorReading(phi=0.0, dphi=0.0, d2phi=0.0)
        result = self.engine.process(r)
        assert math.isfinite(result.psi)
        assert math.isfinite(result.vector_chaos)
        assert math.isfinite(result.s_final)

    def test_large_inputs(self):
        """Engine should handle very large inputs without overflow."""
        r = SensorReading(phi=1e6, dphi=1e6, d2phi=1e6)
        result = self.engine.process(r)
        assert math.isfinite(result.psi)
        assert math.isfinite(result.s_final)

    def test_negative_inputs(self):
        """Engine should handle negative values correctly."""
        r = SensorReading(phi=-5.0, dphi=-3.0, d2phi=-1.0)
        result = self.engine.process(r)
        expected_psi = (-5.0) * (-3.0) + 1.0 * (-1.0)  # 15.0 - 1.0 = 14.0
        assert abs(result.psi - expected_psi) < 1e-10


# ===================================================================
# Detection Pipeline
# ===================================================================

class TestDetectionPipeline:
    def test_derivative_computation(self):
        """Pipeline should auto-compute derivatives from raw values."""
        cfg = EngineConfig()
        pipe = DetectionPipeline(cfg, num_channels=1, sample_rate_hz=100.0)

        t = time.time()
        # Need 3 samples before output
        assert pipe.ingest(0, 1.0, t) is None
        assert pipe.ingest(0, 1.1, t + 0.01) is None
        result = pipe.ingest(0, 1.3, t + 0.02)
        assert result is not None
        assert isinstance(result, AnomalyResult)

    def test_multi_channel(self):
        """Each channel should have independent state."""
        cfg = EngineConfig()
        pipe = DetectionPipeline(cfg, num_channels=4, sample_rate_hz=100.0)

        t = time.time()
        for ch in range(4):
            for i in range(5):
                pipe.ingest(ch, 1.0 + i * 0.1, t + i * 0.01)

        status = pipe.get_channel_status()
        assert len(status) == 4
        for ch in range(4):
            assert status[ch]["samples_buffered"] == 5

    def test_system_status(self):
        cfg = EngineConfig(domain_name="test")
        pipe = DetectionPipeline(cfg, num_channels=1, sample_rate_hz=100.0)

        t = time.time()
        for i in range(10):
            pipe.ingest(0, 1.0 + i * 0.1, t + i * 0.01)

        status = pipe.get_system_status()
        assert status["domain"] == "test"
        assert status["total_processed"] > 0


# ===================================================================
# Industrial Adapter
# ===================================================================

class TestIndustrialAdapter:
    def setup_method(self):
        self.adapter = IndustrialAdapter()
        self.adapter.setup(num_channels=1, sample_rate_hz=1000.0)

    def test_default_config(self):
        cfg = self.adapter.get_default_config()
        assert cfg.domain == DomainType.INDUSTRIAL
        assert cfg.max_latency_us == 450.0
        assert cfg.lambda_ == 1.0
        assert cfg.ml_enabled is True

    def test_electrical_input(self):
        raw = {"current": 100.0, "voltage": 240.0, "temperature": 65.0}
        readings = self.adapter.translate_sensor_data(raw)
        assert len(readings) == 1
        assert readings[0].phi == 100.0 * 240.0 / 1000.0  # 24.0 kW

    def test_modbus_input(self):
        raw = {"modbus_registers": [65536, 32768, 16384]}  # 1.0, 0.5, 0.25 in Q8.16
        readings = self.adapter.translate_sensor_data(raw)
        assert len(readings) == 1
        assert abs(readings[0].phi - 1.0) < 1e-6

    def test_multichannel_input(self):
        raw = {"channels": [
            {"id": 0, "value": 1.0, "dphi": 0.1, "d2phi": 0.01},
            {"id": 1, "value": 2.0, "dphi": 0.2, "d2phi": 0.02},
        ]}
        readings = self.adapter.translate_sensor_data(raw)
        assert len(readings) == 2

    def test_action_format_nominal(self):
        result = AnomalyResult(
            psi=0.1, vector_chaos=0.5, s_final=0.3,
            severity=SeverityLevel.NOMINAL, confidence=0.5,
            alert=False, latency_us=100.0,
        )
        payload = self.adapter.format_action(result)
        assert payload["type"] == "industrial_alert"
        assert payload["action"] == "MONITOR"
        assert "goose_priority" not in payload

    def test_action_format_emergency(self):
        result = AnomalyResult(
            psi=10.0, vector_chaos=50.0, s_final=50.0,
            severity=SeverityLevel.EMERGENCY, confidence=0.95,
            alert=True, latency_us=200.0,
        )
        payload = self.adapter.format_action(result)
        assert payload["action"] == "EMERGENCY_SHUTDOWN"
        assert payload["goose_priority"] is True
        assert payload["protective_action"] == "trip_circuit_breaker"

    def test_end_to_end(self):
        raw = {"current": 500.0, "voltage": 400.0, "temperature": 80.0,
               "dphi": 5.0, "d2phi": 2.0}
        results = self.adapter.process_raw(raw)
        assert len(results) == 1
        assert "modbus_output" in results[0]


# ===================================================================
# Traffic Adapter
# ===================================================================

class TestTrafficAdapter:
    def setup_method(self):
        self.adapter = TrafficAdapter()
        self.adapter.setup(num_channels=1, sample_rate_hz=10.0)

    def test_default_config(self):
        cfg = self.adapter.get_default_config()
        assert cfg.domain == DomainType.TRAFFIC
        assert cfg.max_latency_us == 50000.0
        assert cfg.hysteresis_enabled is True
        assert abs(cfg.hysteresis_buffer - 3.0 * PHI) < 1e-10

    def test_sam_state_input(self):
        raw = {"density": 0.5, "speed_var": 10.0, "collision_risk": 0.8}
        readings = self.adapter.translate_sensor_data(raw)
        assert len(readings) == 1
        assert abs(readings[0].phi - 0.5 * PHI) < 1e-10

    def test_vehicle_list_input(self):
        raw = {
            "vehicles": [
                {"speed": 35, "distance": 50},
                {"speed": 40, "distance": 30},
                {"speed": 25, "distance": 15},
            ],
            "weather": {},
        }
        readings = self.adapter.translate_sensor_data(raw)
        assert len(readings) == 1
        assert readings[0].phi > 0

    def test_weather_impact(self):
        """Bad weather should amplify collision risk."""
        vehicles = [{"speed": 40, "distance": 20} for _ in range(5)]
        raw_clear = {"vehicles": vehicles, "weather": {}}
        raw_rain = {"vehicles": vehicles, "weather": {"rain": True, "ice": True}}

        r_clear = self.adapter.translate_sensor_data(raw_clear)
        r_rain = self.adapter.translate_sensor_data(raw_rain)

        # Rain+ice should produce higher d2phi (collision risk)
        assert abs(r_rain[0].d2phi) > abs(r_clear[0].d2phi)

    def test_action_format_stop(self):
        result = AnomalyResult(
            psi=5.0, vector_chaos=10.0, s_final=12.0,
            severity=SeverityLevel.EMERGENCY, confidence=0.9,
            alert=True, latency_us=30000.0,
        )
        payload = self.adapter.format_action(result)
        assert payload["paddle_state"] == "STOP"
        assert payload["mutcd_compliant"] is True
        assert payload["wzdx_status"] == "closed"
        assert payload["relay_duty_cycle"] == round(PHI_INV, 4)

    def test_relay_health(self):
        health = self.adapter.compute_relay_health(500_000)
        assert health["remaining_cycles"] == 500_000
        assert health["utilization_pct"] == 50.0

    def test_end_to_end(self):
        raw = {
            "vehicles": [{"speed": 45, "distance": 5}, {"speed": 50, "distance": 3}],
            "weather": {"rain": True},
        }
        results = self.adapter.process_raw(raw)
        assert len(results) == 1
        assert results[0]["type"] == "traffic_control"


# ===================================================================
# Simulators
# ===================================================================

class TestSimulators:
    def test_industrial_mixed(self):
        sim = IndustrialSimulator(seed=42)
        readings = list(sim.generate("mixed", duration_s=5.0, sample_rate_hz=100.0))
        assert len(readings) == 500
        assert all(isinstance(r, SensorReading) for r in readings)

    def test_traffic_mixed(self):
        sim = TrafficSimulator(seed=123)
        data = list(sim.generate("mixed", duration_s=10.0, sample_rate_hz=10.0))
        assert len(data) == 100
        assert all("vehicles" in d or "density" in d for d in data)

    def test_industrial_failure_detection(self):
        """Engine should detect the simulated failure spike."""
        sim = IndustrialSimulator(seed=42)
        cfg = EngineConfig(threshold=2.0)
        engine = AnomalyEngine(cfg)

        alerts = []
        for reading in sim.generate("failure", duration_s=5.0, sample_rate_hz=100.0):
            result = engine.process(reading)
            if result.alert:
                alerts.append(result)

        # Should detect the failure spike
        assert len(alerts) > 0
        # At least one emergency
        assert any(a.severity >= SeverityLevel.CRITICAL for a in alerts)


# ===================================================================
# Benchmark
# ===================================================================

class TestBenchmark:
    def test_industrial_benchmark(self):
        adapter = IndustrialAdapter()
        adapter.setup(num_channels=1, sample_rate_hz=1000.0)

        sim = IndustrialSimulator(seed=42)
        readings = list(sim.generate("mixed", duration_s=10.0, sample_rate_hz=100.0))

        result = benchmark_pipeline(adapter.pipeline, readings, "industrial")
        assert result.total_samples == 1000
        assert result.throughput_hz > 0
        assert result.latency_compliance_pct > 0

    def test_traffic_benchmark(self):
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


# ===================================================================
# Cross-Domain Unification Proof
# ===================================================================

class TestUnification:
    """Prove that the same core engine serves both domains correctly
    with only parameter changes."""

    def test_same_engine_different_configs(self):
        """Both domains use identical AnomalyEngine class."""
        ind = IndustrialAdapter()
        trf = TrafficAdapter()

        ind_cfg = ind.get_default_config()
        trf_cfg = trf.get_default_config()

        eng_ind = AnomalyEngine(ind_cfg)
        eng_trf = AnomalyEngine(trf_cfg)

        # Same engine class
        assert type(eng_ind) is type(eng_trf)

        # Different parameters
        assert ind_cfg.max_latency_us != trf_cfg.max_latency_us
        assert ind_cfg.hysteresis_enabled != trf_cfg.hysteresis_enabled
        assert ind_cfg.domain != trf_cfg.domain

    def test_identical_algorithm(self):
        """Same input -> same psi, regardless of domain config (before scaling)."""
        r = SensorReading(phi=2.0, dphi=1.0, d2phi=0.5)

        # With identical parameters
        cfg1 = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01, kappa=1.0)
        cfg2 = EngineConfig(lambda_=1.0, sigma=1.0, tau=0.01, kappa=1.0)
        cfg2.domain = DomainType.TRAFFIC

        eng1 = AnomalyEngine(cfg1)
        eng2 = AnomalyEngine(cfg2)

        res1 = eng1.process(r)
        res2 = eng2.process(r)

        # Core computation identical
        assert abs(res1.psi - res2.psi) < 1e-15
        assert abs(res1.vector_chaos - res2.vector_chaos) < 1e-15
        assert abs(res1.s_final - res2.s_final) < 1e-15

    def test_domain_specific_actions(self):
        """Same severity maps to different actions per domain."""
        r = SensorReading(phi=10.0, dphi=20.0, d2phi=10.0)

        ind_cfg = EngineConfig(threshold=0.1, domain=DomainType.INDUSTRIAL)
        trf_cfg = EngineConfig(threshold=0.1, domain=DomainType.TRAFFIC)

        eng_ind = AnomalyEngine(ind_cfg)
        eng_trf = AnomalyEngine(trf_cfg)

        res_ind = eng_ind.process(r)
        res_trf = eng_trf.process(r)

        # Same severity
        assert res_ind.severity == res_trf.severity

        # Different domain-specific actions
        ind_actions = {"MONITOR", "DISPATCH_MAINTENANCE", "ISOLATE_SUBSYSTEM", "EMERGENCY_SHUTDOWN"}
        trf_actions = {"PROCEED", "SLOW", "STOP"}

        assert res_ind.action in ind_actions
        assert res_trf.action in trf_actions


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
