"""Tests for SRE agent — circuit breaker and retry logic."""
import asyncio
import pytest

from src.agents.sre import CircuitBreaker, CircuitState, SREAgent


@pytest.fixture
def circuit():
    return CircuitBreaker(name="test", failure_threshold=3, recovery_timeout_seconds=1)


@pytest.fixture
def sre():
    return SREAgent()


def test_circuit_starts_closed(circuit):
    assert circuit.state == CircuitState.CLOSED
    assert circuit.call_allowed() is True


def test_circuit_opens_after_threshold(circuit):
    for _ in range(3):
        circuit.record_failure(Exception("fail"))
    assert circuit.state == CircuitState.OPEN
    assert circuit.call_allowed() is False


def test_circuit_half_opens_after_timeout(circuit):
    for _ in range(3):
        circuit.record_failure(Exception("fail"))
    assert circuit.state == CircuitState.OPEN

    # Simulate timeout passing
    import time
    circuit.last_failure_time = time.monotonic() - 2  # 2 seconds ago
    assert circuit.call_allowed() is True
    assert circuit.state == CircuitState.HALF_OPEN


def test_circuit_closes_on_recovery(circuit):
    for _ in range(3):
        circuit.record_failure(Exception("fail"))

    import time
    circuit.last_failure_time = time.monotonic() - 2
    circuit.call_allowed()  # Triggers HALF_OPEN

    # Need 2 successes to close (success_threshold=2)
    circuit.record_success()
    assert circuit.state == CircuitState.HALF_OPEN
    circuit.record_success()
    assert circuit.state == CircuitState.CLOSED


def test_circuit_reopens_on_half_open_failure(circuit):
    for _ in range(3):
        circuit.record_failure(Exception("fail"))

    import time
    circuit.last_failure_time = time.monotonic() - 2
    circuit.call_allowed()  # Triggers HALF_OPEN

    circuit.record_failure(Exception("fail again"))
    assert circuit.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_sre_call_with_resilience_success():
    sre = SREAgent()

    async def mock_success():
        return {"data": "ok"}

    result = await sre.call_with_resilience("neo4j", mock_success)
    assert result == {"data": "ok"}


@pytest.mark.asyncio
async def test_sre_fallback_on_failure():
    sre = SREAgent()
    fallback = {"error": "fallback response"}

    async def mock_fail():
        raise ConnectionError("DB down")

    result = await sre.call_with_resilience(
        "neo4j", mock_fail, max_retries=1, fallback=fallback
    )
    assert result == fallback


def test_sre_get_overall_health():
    sre = SREAgent()
    health = sre.get_overall_health()
    assert health["status"] == "healthy"
    assert len(health["services"]) > 0
    assert health["open_circuits"] == []
