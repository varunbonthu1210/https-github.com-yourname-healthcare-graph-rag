"""FastAPI application — Healthcare Graph RAG Platform."""
from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from ..agents import ClinicalAgentOrchestrator, ObservabilityAgent, SREAgent
from ..core import EmbeddingPipeline, HealthcareGraphRAG, KnowledgeGraphManager
from ..healthcare import (
    BillingPolicyEngine,
    DrugInteractionChecker,
    HIPAAComplianceEngine,
    PriorAuthorizationEngine,
)
from ..monitoring.metrics import MetricsCollector
from ..optimization.token_optimizer import TokenOptimizer
from .middleware.audit import HIPAAAuditMiddleware
from .routes import clinical, compliance, health

logger = structlog.get_logger(__name__)


def create_app() -> FastAPI:
    """Application factory."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator:
        # Startup
        await _startup(app)
        yield
        # Shutdown
        await _shutdown(app)

    app = FastAPI(
        title="Healthcare Graph RAG Platform",
        description=(
            "Enterprise-grade Graph RAG for clinical decision support. "
            "Multi-hop reasoning across drug interactions, ICD-10/CPT billing, "
            "prior authorization policies, and HIPAA compliance."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # HIPAA audit middleware
    app.add_middleware(HIPAAAuditMiddleware)

    # Routers
    app.include_router(clinical.router, prefix="/api/v1/clinical", tags=["Clinical"])
    app.include_router(compliance.router, prefix="/api/v1/compliance", tags=["Compliance"])
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])

    # Prometheus metrics endpoint
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error("unhandled_exception", request_id=request_id, error=str(exc))
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": request_id,
            },
        )

    return app


async def _startup(app: FastAPI) -> None:
    """Initialize all services and attach to app state."""
    logger.info("Starting Healthcare Graph RAG Platform")

    # Neo4j Knowledge Graph
    graph = KnowledgeGraphManager(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "password"),
    )
    try:
        await graph.connect()
    except Exception as e:
        logger.warning(f"Neo4j connection failed (will use degraded mode): {e}")

    # Embedding pipeline
    embeddings = EmbeddingPipeline(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
        similarity_threshold=float(os.getenv("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", "0.92")),
    )
    await embeddings.initialize()

    # Healthcare modules
    drug_checker = DrugInteractionChecker(graph)
    billing_engine = BillingPolicyEngine(graph)
    prior_auth_engine = PriorAuthorizationEngine(graph)
    hipaa_engine = HIPAAComplianceEngine(
        audit_log_path=os.getenv("HIPAA_AUDIT_LOG_PATH", "/tmp/hipaa_audit.jsonl")
    )

    # Core RAG
    graph_rag = HealthcareGraphRAG(
        graph=graph,
        embeddings=embeddings,
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-4-6"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
    )

    # Multi-agent orchestrator
    orchestrator = ClinicalAgentOrchestrator(
        graph_rag=graph_rag,
        drug_checker=drug_checker,
        billing_engine=billing_engine,
        prior_auth_engine=prior_auth_engine,
        hipaa_engine=hipaa_engine,
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-4-6"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
    )

    # Observability + SRE
    observability = ObservabilityAgent()
    sre = SREAgent()
    token_optimizer = TokenOptimizer()

    # Attach to app state
    app.state.graph = graph
    app.state.embeddings = embeddings
    app.state.orchestrator = orchestrator
    app.state.drug_checker = drug_checker
    app.state.billing_engine = billing_engine
    app.state.prior_auth_engine = prior_auth_engine
    app.state.hipaa_engine = hipaa_engine
    app.state.observability = observability
    app.state.sre = sre
    app.state.token_optimizer = token_optimizer

    logger.info("Healthcare Graph RAG Platform started successfully")


async def _shutdown(app: FastAPI) -> None:
    logger.info("Shutting down Healthcare Graph RAG Platform")
    if hasattr(app.state, "graph"):
        await app.state.graph.close()
    if hasattr(app.state, "embeddings"):
        await app.state.embeddings.close()
    if hasattr(app.state, "observability"):
        app.state.observability.stop()


app = create_app()
