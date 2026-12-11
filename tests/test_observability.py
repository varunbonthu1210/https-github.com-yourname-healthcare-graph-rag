"""Tests for the observability agent."""
import time

import pytest

from src.agents.observability import ObservabilityAgent, RequestMetric


@pytest.fixture
def obs():
    return ObservabilityAgent(
        window_size=100,
        p99_alert_threshold_ms=500.0,
        error_rate_alert_threshold=0.05,
    )


def test_initial_health_is_healthy(obs):
    health = obs.get_system_health()
    assert health.status == "healthy"
    assert health.p50_latency_ms == 0
    assert health.error_rate == 0


def test_record_request_lifecycle(obs):
    metric = obs.record_request_start("req-1", "/api/v1/clinical/query", "drug_interaction")
    assert metric.request_id == "req-1"
    assert metric.endpoint == "/api/v1/clinical/query"

    # Simulate work
    time.sleep(0.01)

    obs.record_request_end(metric, status="success", graph_hops=3, cache_hit=False)
    assert metric.latency_ms is not None
    assert metric.latency_ms > 0


def test_cache_hit_rate_calculation(obs):
    for i in range(10):
        m = obs.record_request_start(f"req-{i}", "/clinical/query")
        obs.record_request_end(m, status="success", cache_hit=(i % 2 == 0))

    health = obs.get_system_health()
    assert 0.4 <= health.cache_hit_rate <= 0.6  # ~50% cache hits


def test_error_rate_detection(obs):
    # Create 10% error rate
    for i in range(10):
        m = obs.record_request_start(f"req-{i}", "/clinical")
        status = "error" if i < 1 else "success"
        obs.record_request_end(m, status=status)

    health = obs.get_system_health()
    assert health.error_rate == pytest.approx(0.1, abs=0.05)


def test_high_error_rate_flags_unhealthy(obs):
    # Create 25% error rate
    for i in range(20):
        m = obs.record_request_start(f"req-{i}", "/clinical")
        status = "error" if i < 5 else "success"
        obs.record_request_end(m, status=status)

    health = obs.get_system_health()
    assert health.status in ("degraded", "unhealthy")
    assert len(health.alerts) > 0


def test_phi_violation_recording(obs):
    # Should not raise
    obs.record_phi_violation("ssn")
    obs.record_phi_violation("email")


def test_drug_interaction_alert_recording(obs):
    # Should not raise
    obs.record_drug_interaction_alert("contraindicated")
    obs.record_drug_interaction_alert("major")
