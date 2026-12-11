"""Health check and system status endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
async def health_check(request: Request):
    """Basic liveness probe."""
    return {"status": "healthy", "service": "healthcare-graph-rag"}


@router.get("/health/detailed")
async def detailed_health(request: Request):
    """Detailed health check including all subsystem states."""
    obs = request.app.state.observability
    sre = request.app.state.sre

    system_health = obs.get_system_health()
    sre_health = sre.get_overall_health()

    return {
        "status": system_health.status,
        "observability": {
            "p50_latency_ms": round(system_health.p50_latency_ms, 2),
            "p99_latency_ms": round(system_health.p99_latency_ms, 2),
            "error_rate": round(system_health.error_rate, 4),
            "cache_hit_rate": round(system_health.cache_hit_rate, 4),
            "active_requests": system_health.active_requests,
            "alerts": system_health.alerts,
        },
        "services": sre_health,
    }


@router.get("/health/ready")
async def readiness_probe(request: Request):
    """Kubernetes readiness probe — checks if app can serve traffic."""
    try:
        # Quick Neo4j ping
        graph = request.app.state.graph
        await graph.cypher_query("RETURN 1 AS ping")
        return {"status": "ready"}
    except Exception as e:
        return {"status": "not_ready", "reason": str(e)}, 503
