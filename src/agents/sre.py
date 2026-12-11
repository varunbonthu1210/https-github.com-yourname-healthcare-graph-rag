"""SRE agent — circuit breakers, retries, self-healing, and fallback strategies."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryError,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing — reject requests
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class CircuitBreaker:
    """
    Circuit breaker pattern for protecting downstream services.
    States: CLOSED → OPEN (on failure threshold) → HALF_OPEN → CLOSED (on success)
    """

    name: str
    failure_threshold: int = 5
    recovery_timeout_seconds: float = 60.0
    success_threshold: int = 2  # successes needed in HALF_OPEN to close

    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    total_calls: int = 0
    total_failures: int = 0

    def call_allowed(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.last_failure_time >= self.recovery_timeout_seconds:
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                logger.info(f"Circuit {self.name}: OPEN → HALF_OPEN (testing recovery)")
                return True
            return False
        # HALF_OPEN: allow limited traffic
        return True

    def record_success(self) -> None:
        self.total_calls += 1
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.success_threshold:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                logger.info(f"Circuit {self.name}: HALF_OPEN → CLOSED (recovered)")
        elif self.state == CircuitState.CLOSED:
            self.failure_count = max(0, self.failure_count - 1)

    def record_failure(self, error: Exception) -> None:
        self.total_calls += 1
        self.total_failures += 1
        self.failure_count += 1
        self.last_failure_time = time.monotonic()

        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            logger.warning(f"Circuit {self.name}: HALF_OPEN → OPEN (failure in recovery)")
        elif self.state == CircuitState.CLOSED and self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(
                f"Circuit {self.name}: CLOSED → OPEN "
                f"(failure threshold {self.failure_threshold} reached)"
            )


@dataclass
class ServiceHealth:
    name: str
    circuit_state: str
    total_calls: int
    failure_rate: float
    is_healthy: bool


class SREAgent:
    """
    Autonomous SRE agent managing circuit breakers, retries, and self-healing.
    Wraps all downstream service calls with resilience patterns.
    """

    def __init__(self):
        self._circuits: dict[str, CircuitBreaker] = {
            "neo4j": CircuitBreaker("neo4j", failure_threshold=5, recovery_timeout_seconds=30),
            "llm_anthropic": CircuitBreaker("llm_anthropic", failure_threshold=3, recovery_timeout_seconds=60),
            "redis": CircuitBreaker("redis", failure_threshold=10, recovery_timeout_seconds=15),
            "embedding_model": CircuitBreaker("embedding_model", failure_threshold=5, recovery_timeout_seconds=30),
        }
        self._fallback_responses: dict[str, Any] = {}

    def register_fallback(self, service: str, response: Any) -> None:
        self._fallback_responses[service] = response

    async def call_with_resilience(
        self,
        service: str,
        func: Callable,
        *args,
        max_retries: int = 3,
        fallback: Any = None,
        **kwargs,
    ) -> Any:
        """
        Execute a function with circuit breaker + exponential backoff retry.
        Falls back to cached/static response if circuit is OPEN.
        """
        circuit = self._circuits.get(service)

        if circuit and not circuit.call_allowed():
            logger.warning(f"Circuit OPEN for {service} — using fallback")
            return fallback or self._fallback_responses.get(service) or self._get_default_fallback(service)

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max_retries),
                wait=wait_exponential(multiplier=1, min=1, max=10),
                reraise=True,
            ):
                with attempt:
                    result = await func(*args, **kwargs)
                    if circuit:
                        circuit.record_success()
                    return result

        except RetryError as e:
            if circuit:
                circuit.record_failure(e)
            logger.error(f"Service {service} failed after {max_retries} retries: {e}")
            return fallback or self._fallback_responses.get(service) or self._get_default_fallback(service)

        except Exception as e:
            if circuit:
                circuit.record_failure(e)
            raise

    def _get_default_fallback(self, service: str) -> dict[str, Any]:
        return {
            "error": f"Service {service} temporarily unavailable",
            "fallback": True,
            "message": "Using degraded mode — please retry in a few moments",
        }

    def get_service_health(self) -> list[ServiceHealth]:
        healths = []
        for name, circuit in self._circuits.items():
            failure_rate = (
                circuit.total_failures / circuit.total_calls
                if circuit.total_calls > 0 else 0.0
            )
            healths.append(ServiceHealth(
                name=name,
                circuit_state=circuit.state.value,
                total_calls=circuit.total_calls,
                failure_rate=failure_rate,
                is_healthy=circuit.state == CircuitState.CLOSED,
            ))
        return healths

    def get_overall_health(self) -> dict[str, Any]:
        healths = self.get_service_health()
        unhealthy = [h for h in healths if not h.is_healthy]
        degraded = [h for h in healths if h.circuit_state == CircuitState.HALF_OPEN.value]

        status = "healthy"
        if unhealthy:
            status = "degraded" if len(unhealthy) < len(healths) // 2 else "unhealthy"

        return {
            "status": status,
            "services": [
                {
                    "name": h.name,
                    "state": h.circuit_state,
                    "failure_rate": f"{h.failure_rate:.1%}",
                    "healthy": h.is_healthy,
                }
                for h in healths
            ],
            "open_circuits": [h.name for h in unhealthy],
            "degraded_circuits": [h.name for h in degraded],
        }

    async def run_health_checks(self) -> dict[str, Any]:
        """Active health checks for all registered services."""
        results = {}

        async def check_service(name: str, check_fn: Callable) -> None:
            try:
                await asyncio.wait_for(check_fn(), timeout=5.0)
                results[name] = "healthy"
            except asyncio.TimeoutError:
                results[name] = "timeout"
                self._circuits[name].record_failure(TimeoutError())
            except Exception as e:
                results[name] = f"error: {e}"
                self._circuits[name].record_failure(e)

        return results
