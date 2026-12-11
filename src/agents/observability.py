"""Observability agent — monitors latency, error rates, token usage, and graph health."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "healthcare_rag_requests_total",
    "Total requests",
    ["endpoint", "intent", "status"],
)
REQUEST_LATENCY = Histogram(
    "healthcare_rag_request_duration_seconds",
    "Request latency",
    ["endpoint", "intent"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
TOKEN_USAGE = Counter(
    "healthcare_rag_tokens_total",
    "LLM token usage",
    ["model", "type"],  # type: input|output
)
GRAPH_HOP_COUNT = Histogram(
    "healthcare_rag_graph_hops",
    "Graph traversal hop count",
    buckets=[1, 2, 3, 4, 5, 6],
)
CACHE_HIT_RATE = Gauge("healthcare_rag_cache_hit_rate", "Semantic cache hit rate")
ACTIVE_REQUESTS = Gauge("healthcare_rag_active_requests", "Active in-flight requests")
DRUG_INTERACTION_ALERTS = Counter(
    "healthcare_rag_drug_interaction_alerts_total",
    "Drug interaction alerts",
    ["severity"],
)
PHI_VIOLATIONS = Counter(
    "healthcare_rag_phi_violations_total",
    "PHI detected in responses",
    ["phi_type"],
)


@dataclass
class RequestMetric:
    request_id: str
    endpoint: str
    intent: str
    start_time: float
    end_time: float | None = None
    status: str = "pending"
    token_input: int = 0
    token_output: int = 0
    graph_hops: int = 0
    cache_hit: bool = False
    error: str | None = None

    @property
    def latency_ms(self) -> float | None:
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return None


@dataclass
class SystemHealth:
    status: str  # healthy | degraded | unhealthy
    p50_latency_ms: float
    p99_latency_ms: float
    error_rate: float
    cache_hit_rate: float
    active_requests: int
    alerts: list[str] = field(default_factory=list)


class ObservabilityAgent:
    """
    Autonomous observability agent that tracks system health and fires alerts.
    Runs as a background task alongside the main application.
    """

    def __init__(
        self,
        window_size: int = 1000,
        p99_alert_threshold_ms: float = 5000.0,
        error_rate_alert_threshold: float = 0.05,
    ):
        self._window_size = window_size
        self._p99_threshold = p99_alert_threshold_ms
        self._error_threshold = error_rate_alert_threshold
        self._recent_requests: deque[RequestMetric] = deque(maxlen=window_size)
        self._alerts: list[dict[str, Any]] = []
        self._running = False

    def record_request_start(self, request_id: str, endpoint: str, intent: str = "") -> RequestMetric:
        metric = RequestMetric(
            request_id=request_id,
            endpoint=endpoint,
            intent=intent,
            start_time=time.monotonic(),
        )
        ACTIVE_REQUESTS.inc()
        return metric

    def record_request_end(
        self,
        metric: RequestMetric,
        status: str = "success",
        token_input: int = 0,
        token_output: int = 0,
        graph_hops: int = 0,
        cache_hit: bool = False,
        error: str | None = None,
    ) -> None:
        metric.end_time = time.monotonic()
        metric.status = status
        metric.token_input = token_input
        metric.token_output = token_output
        metric.graph_hops = graph_hops
        metric.cache_hit = cache_hit
        metric.error = error

        self._recent_requests.append(metric)
        ACTIVE_REQUESTS.dec()

        # Update Prometheus metrics
        REQUEST_COUNT.labels(
            endpoint=metric.endpoint, intent=metric.intent, status=status
        ).inc()
        if metric.latency_ms:
            REQUEST_LATENCY.labels(
                endpoint=metric.endpoint, intent=metric.intent
            ).observe(metric.latency_ms / 1000)
        if token_input:
            TOKEN_USAGE.labels(model="claude-sonnet-4-6", type="input").inc(token_input)
        if token_output:
            TOKEN_USAGE.labels(model="claude-sonnet-4-6", type="output").inc(token_output)
        if graph_hops:
            GRAPH_HOP_COUNT.observe(graph_hops)

        self._check_alerts(metric)

    def record_drug_interaction_alert(self, severity: str) -> None:
        DRUG_INTERACTION_ALERTS.labels(severity=severity).inc()

    def record_phi_violation(self, phi_type: str) -> None:
        PHI_VIOLATIONS.labels(phi_type=phi_type).inc()

    def get_system_health(self) -> SystemHealth:
        if not self._recent_requests:
            return SystemHealth(
                status="healthy",
                p50_latency_ms=0,
                p99_latency_ms=0,
                error_rate=0,
                cache_hit_rate=0,
                active_requests=0,
            )

        latencies = [
            m.latency_ms for m in self._recent_requests if m.latency_ms is not None
        ]
        latencies.sort()

        errors = sum(1 for m in self._recent_requests if m.status == "error")
        cache_hits = sum(1 for m in self._recent_requests if m.cache_hit)
        total = len(self._recent_requests)

        p50 = latencies[len(latencies) // 2] if latencies else 0
        p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0
        error_rate = errors / total if total > 0 else 0
        cache_hit_rate = cache_hits / total if total > 0 else 0

        CACHE_HIT_RATE.set(cache_hit_rate)

        alerts = []
        status = "healthy"

        if p99 > self._p99_threshold:
            alerts.append(f"P99 latency {p99:.0f}ms exceeds threshold {self._p99_threshold:.0f}ms")
            status = "degraded"

        if error_rate > self._error_threshold:
            alerts.append(f"Error rate {error_rate:.1%} exceeds threshold {self._error_threshold:.1%}")
            status = "unhealthy" if error_rate > 0.20 else "degraded"

        return SystemHealth(
            status=status,
            p50_latency_ms=p50,
            p99_latency_ms=p99,
            error_rate=error_rate,
            cache_hit_rate=cache_hit_rate,
            active_requests=int(ACTIVE_REQUESTS._value.get()),
            alerts=alerts,
        )

    def _check_alerts(self, metric: RequestMetric) -> None:
        if metric.latency_ms and metric.latency_ms > self._p99_threshold:
            self._alerts.append({
                "type": "latency",
                "request_id": metric.request_id,
                "latency_ms": metric.latency_ms,
            })
            logger.warning(
                f"High latency alert: {metric.latency_ms:.0f}ms "
                f"for {metric.endpoint} (request {metric.request_id})"
            )

    async def start_background_monitoring(self, interval_seconds: int = 30) -> None:
        """Run continuous health monitoring as a background task."""
        self._running = True
        while self._running:
            health = self.get_system_health()
            if health.status != "healthy":
                logger.warning(
                    f"System health: {health.status} | "
                    f"P99={health.p99_latency_ms:.0f}ms | "
                    f"ErrorRate={health.error_rate:.1%} | "
                    f"Alerts: {health.alerts}"
                )
            await asyncio.sleep(interval_seconds)

    def stop(self) -> None:
        self._running = False
