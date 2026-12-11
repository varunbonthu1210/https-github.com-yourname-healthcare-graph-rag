"""Compliance API routes — HIPAA, billing, prior authorization."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class BillingValidationRequest(BaseModel):
    icd10_code: str = Field(..., min_length=3)
    cpt_codes: list[str] = Field(..., min_length=1)
    payer: str = Field(default="CMS")
    rendering_provider_npi: str | None = None


class PriorAuthRequest(BaseModel):
    procedure_cpt: str
    diagnosis_icd10: str
    payer: str
    patient_context: dict[str, Any] | None = None


class PHICheckRequest(BaseModel):
    text: str = Field(..., max_length=10000)
    redact: bool = True


class DISHACheckRequest(BaseModel):
    data_category: str
    purpose: str
    consent_given: bool = False


@router.post("/billing/validate")
async def validate_billing(request: Request, body: BillingValidationRequest):
    """Validate ICD-10/CPT billing code pairs against payer policies."""
    billing = request.app.state.billing_engine
    results = await billing.validate_claim(
        icd10_code=body.icd10_code,
        cpt_codes=body.cpt_codes,
        payer=body.payer,
        rendering_provider_npi=body.rendering_provider_npi,
    )
    overall_valid = all(r.valid for r in results)
    return {
        "overall_valid": overall_valid,
        "payer": body.payer,
        "validations": [
            {
                "cpt_code": r.cpt_code,
                "icd10_code": r.icd10_code,
                "valid": r.valid,
                "errors": r.errors,
                "warnings": r.warnings,
                "bundling_rules": r.bundling_rules,
                "modifier_requirements": r.modifier_requirements,
                "coverage_details": r.coverage_details,
            }
            for r in results
        ],
    }


@router.post("/prior-auth")
async def prior_authorization_check(request: Request, body: PriorAuthRequest):
    """Check prior authorization requirements for a procedure."""
    prior_auth = request.app.state.prior_auth_engine
    decision = await prior_auth.check_authorization(
        procedure_cpt=body.procedure_cpt,
        diagnosis_icd10=body.diagnosis_icd10,
        payer=body.payer,
        patient_context=body.patient_context,
    )
    return {
        "required": decision.required,
        "auto_approved": decision.auto_approved,
        "approval_criteria": decision.approval_criteria,
        "documentation_required": decision.documentation_required,
        "turnaround_days": decision.turnaround_days,
        "appeal_process": decision.appeal_process,
        "payer": decision.payer,
        "policy_id": decision.policy_id,
        "alternatives": decision.alternatives,
        "denial_reasons": decision.denial_reasons,
    }


@router.post("/hipaa/phi-check")
async def phi_detection(request: Request, body: PHICheckRequest):
    """Detect and optionally redact PHI from text."""
    hipaa = request.app.state.hipaa_engine
    obs = request.app.state.observability

    if body.redact:
        redacted, redaction_map = hipaa.redact_phi(body.text)
        for phi_type in redaction_map:
            obs.record_phi_violation(phi_type)
        return {
            "phi_detected": bool(redaction_map),
            "phi_types": list(redaction_map.keys()),
            "redacted_text": redacted,
            "redaction_count": sum(len(v) for v in redaction_map.values()),
        }
    else:
        phi = hipaa.detect_phi(body.text)
        return {
            "phi_detected": bool(phi),
            "phi_types": list(phi.keys()),
            "findings": {k: len(v) for k, v in phi.items()},
        }


@router.post("/disha/check")
async def disha_compliance_check(request: Request, body: DISHACheckRequest):
    """Check DISHA (India Digital Health Security Act) compliance."""
    hipaa = request.app.state.hipaa_engine
    result = hipaa.check_disha_compliance(
        data_category=body.data_category,
        purpose=body.purpose,
        consent_given=body.consent_given,
    )
    return result


@router.post("/hipaa/minimum-necessary")
async def minimum_necessary_check(
    request: Request,
    requested_fields: list[str],
    purpose: str,
):
    """Check HIPAA Minimum Necessary standard compliance."""
    hipaa = request.app.state.hipaa_engine
    return hipaa.validate_minimum_necessary(requested_fields, purpose)
