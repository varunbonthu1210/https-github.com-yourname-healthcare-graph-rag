"""Integration tests for FastAPI endpoints using TestClient."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


@pytest.fixture
def mock_app():
    """Create app with mocked state for testing without real Neo4j/Redis."""
    app = create_app()

    # Mock all services on app state
    mock_orchestrator = AsyncMock()
    mock_orchestrator.run.return_value = {
        "response": "Warfarin and aspirin have additive bleeding risk.",
        "intent": "drug_interaction",
        "compliance_flags": [],
        "rag_evidence": [{"hops": 2}],
    }

    mock_drug_checker = AsyncMock()
    mock_drug_checker.check_interactions.return_value = MagicMock(
        medications=["warfarin", "aspirin"],
        risk_score=0.7,
        interactions=[
            MagicMock(
                drug1="warfarin",
                drug2="aspirin",
                severity=MagicMock(value="major"),
                mechanism="Additive anticoagulant effect",
                clinical_effect="Increased bleeding risk",
                management="Monitor INR closely",
                evidence_level="Level A",
            )
        ],
        contraindications=[],
        recommendations=["Monitor INR weekly"],
    )

    mock_hipaa = MagicMock()
    mock_hipaa.detect_phi.return_value = {}
    mock_hipaa.redact_phi.return_value = ("Clean text", {})
    mock_hipaa.check_disha_compliance.return_value = {
        "compliant": True, "violations": [], "data_category": "medical_history",
        "is_sensitive": True, "purpose": "treatment", "consent_required": False,
    }
    mock_hipaa.validate_minimum_necessary.return_value = {
        "compliant": True, "excessive_fields": [], "purpose": "treatment",
        "requested_fields": ["name"], "allowed_fields": ["name", "dob"],
        "recommendation": "Compliant",
    }

    mock_billing = AsyncMock()
    mock_billing.validate_claim.return_value = [
        MagicMock(
            cpt_code="27447", icd10_code="M17.11", valid=True,
            errors=[], warnings=["Prior auth required"],
            bundling_rules=[], modifier_requirements=[],
            coverage_details={"payer": "CMS"},
        )
    ]

    mock_prior_auth = AsyncMock()
    mock_prior_auth.check_authorization.return_value = MagicMock(
        required=True, auto_approved=False,
        approval_criteria=["Failed conservative therapy"],
        documentation_required=["Clinical notes", "X-ray"],
        turnaround_days=3,
        appeal_process="Submit via CMS portal",
        payer="CMS", policy_id="cms_knee_tka",
        denial_reasons=[], alternatives=["Physical therapy"],
    )

    mock_obs = MagicMock()
    mock_obs.record_request_start.return_value = MagicMock(latency_ms=None)
    mock_obs.record_request_end.return_value = None
    mock_obs.record_drug_interaction_alert.return_value = None
    mock_obs.record_phi_violation.return_value = None
    mock_obs.get_system_health.return_value = MagicMock(
        status="healthy", p50_latency_ms=120.0, p99_latency_ms=450.0,
        error_rate=0.01, cache_hit_rate=0.35, active_requests=5, alerts=[],
    )

    mock_sre = MagicMock()
    mock_sre.get_overall_health.return_value = {
        "status": "healthy", "services": [], "open_circuits": [], "degraded_circuits": [],
    }

    app.state.orchestrator = mock_orchestrator
    app.state.drug_checker = mock_drug_checker
    app.state.hipaa_engine = mock_hipaa
    app.state.billing_engine = mock_billing
    app.state.prior_auth_engine = mock_prior_auth
    app.state.observability = mock_obs
    app.state.sre = mock_sre
    app.state.graph = AsyncMock()

    return app


@pytest.fixture
def client(mock_app):
    return TestClient(mock_app, raise_server_exceptions=True)


def test_health_check(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_detailed_health(client):
    response = client.get("/api/v1/health/detailed")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "observability" in data


def test_clinical_query(client):
    response = client.post(
        "/api/v1/clinical/query",
        json={
            "query": "What are the interactions between warfarin and aspirin?",
            "max_hops": 4,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "intent" in data
    assert "request_id" in data


def test_drug_interaction_check(client):
    response = client.post(
        "/api/v1/clinical/drug-interaction",
        json={"medications": ["warfarin", "aspirin"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert "interactions" in data
    assert "risk_score" in data
    assert isinstance(data["interactions"], list)


def test_billing_validate(client):
    response = client.post(
        "/api/v1/compliance/billing/validate",
        json={"icd10_code": "M17.11", "cpt_codes": ["27447"], "payer": "CMS"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "validations" in data
    assert "overall_valid" in data


def test_prior_auth_check(client):
    response = client.post(
        "/api/v1/compliance/prior-auth",
        json={"procedure_cpt": "27447", "diagnosis_icd10": "M17.11", "payer": "CMS"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "required" in data
    assert "turnaround_days" in data


def test_phi_detection_redact(client):
    response = client.post(
        "/api/v1/compliance/hipaa/phi-check",
        json={"text": "Clinical notes for drug interaction analysis", "redact": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert "phi_detected" in data
    assert "redacted_text" in data


def test_disha_compliance_check(client):
    response = client.post(
        "/api/v1/compliance/disha/check",
        json={"data_category": "medical_history", "purpose": "treatment", "consent_given": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert "compliant" in data


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"healthcare_rag" in response.content or response.content != b""
