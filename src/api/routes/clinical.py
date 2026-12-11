"""Clinical API routes — multi-hop queries and drug interactions."""
from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class ClinicalQueryRequest(BaseModel):
    query: str = Field(..., min_length=10, max_length=2000)
    patient_context: dict[str, Any] | None = None
    max_hops: int = Field(default=4, ge=1, le=6)
    user_id: str = Field(default="anonymous")


class DrugInteractionRequest(BaseModel):
    medications: list[str] = Field(..., min_length=2)
    patient_age: int | None = Field(default=None, ge=0, le=120)
    comorbidities: list[str] = Field(default_factory=list)
    patient_id: str = Field(default="ANONYMOUS")


class ClinicalQueryResponse(BaseModel):
    request_id: str
    response: str
    intent: str
    reasoning_hops: int
    cache_hit: bool
    compliance_flags: list[str]
    processing_time_ms: float


@router.post("/query", response_model=ClinicalQueryResponse)
async def clinical_query(request: Request, body: ClinicalQueryRequest):
    """
    Execute a multi-hop clinical reasoning query.
    Routes to the appropriate specialist agent based on query intent.
    """
    import time

    orchestrator = request.app.state.orchestrator
    obs = request.app.state.observability
    request_id = str(uuid.uuid4())
    metric = obs.record_request_start(request_id, "/api/v1/clinical/query")

    try:
        start = time.monotonic()
        result = await orchestrator.run(
            query=body.query,
            metadata={"user_id": body.user_id, "request_id": request_id},
        )
        duration_ms = (time.monotonic() - start) * 1000

        obs.record_request_end(
            metric,
            status="success",
            graph_hops=result.get("rag_evidence", [{}]).__len__(),
        )

        return ClinicalQueryResponse(
            request_id=request_id,
            response=result["response"],
            intent=result.get("intent", "general"),
            reasoning_hops=len(result.get("rag_evidence", [])),
            cache_hit=result.get("rag_evidence") == [],
            compliance_flags=result.get("compliance_flags", []),
            processing_time_ms=round(duration_ms, 2),
        )

    except Exception as e:
        obs.record_request_end(metric, status="error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/drug-interaction")
async def drug_interaction_check(request: Request, body: DrugInteractionRequest):
    """Check drug-drug interactions for a medication list."""
    drug_checker = request.app.state.drug_checker
    obs = request.app.state.observability

    patient_ctx = {}
    if body.patient_age is not None:
        patient_ctx["age"] = body.patient_age
    if body.comorbidities:
        patient_ctx["comorbidities"] = body.comorbidities

    report = await drug_checker.check_interactions(
        drug_names=body.medications,
        patient_id=body.patient_id,
        patient_context=patient_ctx or None,
    )

    # Record interaction alerts
    for interaction in report.contraindications:
        obs.record_drug_interaction_alert(interaction.severity.value)

    return {
        "patient_id": body.patient_id,
        "medications": report.medications,
        "risk_score": report.risk_score,
        "interactions": [
            {
                "drug1": i.drug1,
                "drug2": i.drug2,
                "severity": i.severity.value,
                "mechanism": i.mechanism,
                "clinical_effect": i.clinical_effect,
                "management": i.management,
                "evidence_level": i.evidence_level,
            }
            for i in report.interactions
        ],
        "contraindications": [
            {"drug1": c.drug1, "drug2": c.drug2, "clinical_effect": c.clinical_effect}
            for c in report.contraindications
        ],
        "recommendations": report.recommendations,
    }


@router.get("/graph/node/{node_id}")
async def get_graph_node(request: Request, node_id: str, depth: int = 2):
    """Get a knowledge graph node and its neighborhood context."""
    graph = request.app.state.graph
    context = await graph.get_node_context(node_id, depth)
    if not context:
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    return context
