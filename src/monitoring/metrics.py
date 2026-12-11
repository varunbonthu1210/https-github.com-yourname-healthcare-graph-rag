"""Prometheus metrics collector and OpenTelemetry tracing setup."""
from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CollectorRegistry, Gauge, Info

REGISTRY = CollectorRegistry(auto_describe=True)

BUILD_INFO = Info(
    "healthcare_rag_build",
    "Build information for Healthcare Graph RAG",
)

GRAPH_NODES_TOTAL = Gauge(
    "healthcare_rag_graph_nodes_total",
    "Total number of nodes in the knowledge graph",
    ["node_type"],
)

GRAPH_RELATIONSHIPS_TOTAL = Gauge(
    "healthcare_rag_graph_relationships_total",
    "Total number of relationships in the knowledge graph",
    ["rel_type"],
)

MODEL_CONTEXT_LENGTH = Gauge(
    "healthcare_rag_model_context_tokens",
    "Current model context window token usage",
    ["model"],
)


class MetricsCollector:
    """Initializes Prometheus + OpenTelemetry for the platform."""

    def __init__(self, service_name: str = "healthcare-graph-rag"):
        self._service_name = service_name
        self._tracer: trace.Tracer | None = None

    def initialize(self) -> None:
        """Set up metrics and distributed tracing."""
        BUILD_INFO.info({
            "version": "1.0.0",
            "service": self._service_name,
        })
        self._setup_tracing()

    def _setup_tracing(self) -> None:
        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        if not otlp_endpoint:
            return

        resource = Resource.create({"service.name": self._service_name})
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        self._tracer = trace.get_tracer(self._service_name)

    def instrument_fastapi(self, app) -> None:
        FastAPIInstrumentor.instrument_app(app)

    def update_graph_stats(
        self,
        node_counts: dict[str, int],
        rel_counts: dict[str, int],
    ) -> None:
        for node_type, count in node_counts.items():
            GRAPH_NODES_TOTAL.labels(node_type=node_type).set(count)
        for rel_type, count in rel_counts.items():
            GRAPH_RELATIONSHIPS_TOTAL.labels(rel_type=rel_type).set(count)
