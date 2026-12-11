"""Tests for HIPAA compliance engine."""
import pytest

from src.healthcare.hipaa import HIPAAComplianceEngine


@pytest.fixture
def hipaa():
    return HIPAAComplianceEngine(audit_log_path="/tmp/test_hipaa_audit.jsonl")


def test_detect_ssn(hipaa):
    text = "Patient SSN is 123-45-6789 for billing."
    found = hipaa.detect_phi(text)
    assert "ssn" in found
    assert "123-45-6789" in found["ssn"]


def test_detect_email(hipaa):
    text = "Contact patient at john.doe@hospital.org"
    found = hipaa.detect_phi(text)
    assert "email" in found


def test_detect_phone(hipaa):
    text = "Call patient at (555) 867-5309"
    found = hipaa.detect_phi(text)
    assert "phone" in found


def test_detect_mrn(hipaa):
    text = "MRN: 1234567 admitted for surgery"
    found = hipaa.detect_phi(text)
    assert "mrn" in found


def test_no_phi_detected(hipaa):
    text = "Warfarin interacts with aspirin through additive anticoagulant mechanisms."
    found = hipaa.detect_phi(text)
    assert len(found) == 0


def test_redact_phi(hipaa):
    text = "Patient John Smith, SSN 123-45-6789, email john@test.com"
    redacted, redaction_map = hipaa.redact_phi(text)
    assert "123-45-6789" not in redacted
    assert "john@test.com" not in redacted
    assert "[REDACTED]" in redacted
    assert "ssn" in redaction_map
    assert "email" in redaction_map


def test_pseudonymize(hipaa):
    result = hipaa.pseudonymize("patient_123")
    assert result.startswith("patient_")
    assert len(result) > 10
    # Deterministic
    assert hipaa.pseudonymize("patient_123") == result


def test_minimum_necessary_compliant(hipaa):
    result = hipaa.validate_minimum_necessary(
        requested_fields=["name", "dob", "diagnosis"],
        purpose="treatment",
    )
    assert result["compliant"] is True
    assert len(result["excessive_fields"]) == 0


def test_minimum_necessary_excessive(hipaa):
    result = hipaa.validate_minimum_necessary(
        requested_fields=["name", "ssn", "bank_account"],
        purpose="operations",
    )
    assert result["compliant"] is False
    assert "ssn" in result["excessive_fields"]
    assert "bank_account" in result["excessive_fields"]


def test_disha_compliance_no_consent(hipaa):
    result = hipaa.check_disha_compliance(
        data_category="medical_history",
        purpose="analytics",
        consent_given=False,
    )
    assert result["compliant"] is False
    assert len(result["violations"]) > 0


def test_disha_compliance_with_consent(hipaa):
    result = hipaa.check_disha_compliance(
        data_category="medical_history",
        purpose="analytics",
        consent_given=True,
    )
    assert result["compliant"] is True


def test_disha_marketing_blocked(hipaa):
    result = hipaa.check_disha_compliance(
        data_category="physical_mental_health",
        purpose="marketing",
        consent_given=True,
    )
    assert result["compliant"] is False
    assert any("marketing" in v for v in result["violations"])
