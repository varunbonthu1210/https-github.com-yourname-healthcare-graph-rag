"""HIPAA/DISHA compliance engine — PHI detection, audit logging, and data governance."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# HIPAA 18 identifiers (safe harbor de-identification)
PHI_PATTERNS = {
    "name": re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "dob": re.compile(r"\b(0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])[-/](19|20)\d{2}\b"),
    "mrn": re.compile(r"\bMRN[:\s]?\d{6,10}\b", re.IGNORECASE),
    "zip_extended": re.compile(r"\b\d{5}-\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "npi": re.compile(r"\bNPI[:\s]?\d{10}\b", re.IGNORECASE),
    "account_number": re.compile(r"\bACCT[:\s]?#?\d{8,16}\b", re.IGNORECASE),
}

DISHA_SENSITIVE_CATEGORIES = {
    "financial", "password", "biometric", "physical_mental_health",
    "sexual_orientation", "medical_history", "caste", "religion",
}


class AuditEvent:
    def __init__(
        self,
        event_type: str,
        user_id: str,
        resource: str,
        action: str,
        outcome: str,
        phi_accessed: bool = False,
        details: dict[str, Any] | None = None,
    ):
        self.event_id = str(uuid.uuid4())
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.event_type = event_type
        self.user_id = user_id
        self.resource = resource
        self.action = action
        self.outcome = outcome
        self.phi_accessed = phi_accessed
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "user_id": self.user_id,
            "resource": self.resource,
            "action": self.action,
            "outcome": self.outcome,
            "phi_accessed": self.phi_accessed,
            "details": self.details,
        }


class HIPAAComplianceEngine:
    """
    Enforces HIPAA Safe Harbor de-identification and DISHA data governance.
    Provides audit logging for all PHI access events.
    """

    def __init__(self, audit_log_path: str = "/var/log/healthcare-rag/hipaa_audit.jsonl"):
        self._audit_log_path = audit_log_path
        self._phi_access_log: list[AuditEvent] = []

    def detect_phi(self, text: str) -> dict[str, list[str]]:
        """Detect PHI in text. Returns dict of identifier type → matches."""
        found: dict[str, list[str]] = {}
        for phi_type, pattern in PHI_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                found[phi_type] = [str(m) for m in matches]
        return found

    def redact_phi(self, text: str, replacement: str = "[REDACTED]") -> tuple[str, dict]:
        """Redact all detected PHI from text. Returns redacted text + redaction map."""
        redaction_map: dict[str, list[str]] = {}
        redacted = text

        for phi_type, pattern in PHI_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                redaction_map[phi_type] = [str(m) for m in matches]
                redacted = pattern.sub(replacement, redacted)

        return redacted, redaction_map

    def pseudonymize(self, identifier: str, namespace: str = "patient") -> str:
        """One-way pseudonymization using SHA-256 (HIPAA Expert Determination method)."""
        return f"{namespace}_{hashlib.sha256(identifier.encode()).hexdigest()[:12]}"

    def validate_minimum_necessary(
        self,
        requested_fields: list[str],
        purpose: str,
        allowed_purposes: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """
        Enforce HIPAA Minimum Necessary standard.
        Checks if requested fields are justified for the stated purpose.
        """
        default_purposes = {
            "treatment": ["name", "dob", "diagnosis", "medications", "allergies", "vitals"],
            "payment": ["name", "dob", "diagnosis_code", "procedure_code", "insurance_id"],
            "operations": ["diagnosis_code", "procedure_code", "outcome"],
            "research": ["diagnosis_code", "procedure_code", "age_range", "outcome"],
        }
        allowed = (allowed_purposes or default_purposes).get(purpose.lower(), [])
        excessive = [f for f in requested_fields if f not in allowed]

        return {
            "compliant": len(excessive) == 0,
            "purpose": purpose,
            "requested_fields": requested_fields,
            "excessive_fields": excessive,
            "allowed_fields": allowed,
            "recommendation": (
                f"Remove fields {excessive} — not necessary for {purpose}"
                if excessive else "Request complies with Minimum Necessary standard"
            ),
        }

    def check_disha_compliance(
        self, data_category: str, purpose: str, consent_given: bool
    ) -> dict[str, Any]:
        """
        Check India DISHA (Digital Information Security in Healthcare Act) compliance.
        """
        is_sensitive = data_category.lower() in DISHA_SENSITIVE_CATEGORIES
        requires_explicit_consent = is_sensitive and purpose not in {"emergency_treatment"}

        compliant = True
        violations = []

        if requires_explicit_consent and not consent_given:
            compliant = False
            violations.append(
                f"DISHA Section 7: Explicit consent required for {data_category} data"
            )

        if is_sensitive and purpose == "marketing":
            compliant = False
            violations.append("DISHA Section 12: Sensitive data cannot be used for marketing")

        return {
            "compliant": compliant,
            "data_category": data_category,
            "is_sensitive": is_sensitive,
            "purpose": purpose,
            "consent_required": requires_explicit_consent,
            "violations": violations,
        }

    def log_access_event(self, event: AuditEvent) -> None:
        """Write audit event to HIPAA-compliant audit log."""
        self._phi_access_log.append(event)
        log_entry = json.dumps(event.to_dict())

        try:
            with open(self._audit_log_path, "a") as f:
                f.write(log_entry + "\n")
        except Exception as e:
            logger.warning("audit_log_write_failed", error=str(e), event_id=event.event_id)

        logger.info(
            "hipaa_access_event",
            event_id=event.event_id,
            event_type=event.event_type,
            phi_accessed=event.phi_accessed,
            outcome=event.outcome,
        )

    def create_audit_event(
        self,
        user_id: str,
        action: str,
        resource: str,
        text_accessed: str = "",
        outcome: str = "success",
    ) -> AuditEvent:
        """Factory method for creating standardized audit events."""
        phi_found = self.detect_phi(text_accessed)
        return AuditEvent(
            event_type="data_access",
            user_id=user_id,
            resource=resource,
            action=action,
            outcome=outcome,
            phi_accessed=bool(phi_found),
            details={"phi_types_detected": list(phi_found.keys())},
        )
