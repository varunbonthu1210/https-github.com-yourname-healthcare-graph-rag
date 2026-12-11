"""RCA (Root Cause Analysis) agent — analyzes failures using trace data."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage

logger = logging.getLogger(__name__)

RCA_SYSTEM_PROMPT = """You are an expert Site Reliability Engineer performing root cause analysis
on a healthcare RAG platform failure.

Analyze the provided trace data, error logs, and system metrics to determine:
1. The root cause of the failure
2. The contributing factors
3. The blast radius (what services/users were affected)
4. Immediate remediation steps
5. Long-term prevention measures

Format your analysis as:
- ROOT CAUSE: [1-2 sentences]
- CONTRIBUTING FACTORS: [bulleted list]
- BLAST RADIUS: [affected services and estimated user impact]
- IMMEDIATE ACTIONS: [ordered list of actions to take now]
- PREVENTION: [architectural or process improvements]

Always consider HIPAA implications — if the incident involved PHI exposure, flag it prominently."""


@dataclass
class IncidentTrace:
    incident_id: str
    timestamp: str
    service: str
    error_type: str
    error_message: str
    stack_trace: str = ""
    request_id: str = ""
    user_id: str = ""
    affected_endpoints: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    retry_count: int = 0
    downstream_failures: list[str] = field(default_factory=list)
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class RCAReport:
    incident_id: str
    root_cause: str
    contributing_factors: list[str]
    blast_radius: str
    immediate_actions: list[str]
    prevention_measures: list[str]
    phi_exposure_risk: bool
    severity: str  # P0 | P1 | P2 | P3
    mttr_estimate_minutes: int
    raw_analysis: str = ""


class RCAAgent:
    """
    Autonomous Root Cause Analysis agent that uses LLM + trace data
    to identify failure root causes and generate remediation playbooks.
    """

    # Known failure patterns with pre-canned root causes
    KNOWN_PATTERNS = {
        "neo4j": {
            "ConnectionRefused": (
                "Neo4j connection pool exhausted or database restart",
                ["Check bolt://neo4j:7687 connectivity", "Restart Neo4j if needed"],
            ),
            "SessionExpired": (
                "Long-running query exceeded Neo4j session timeout",
                ["Increase session timeout in neo4j.conf", "Optimize slow Cypher queries"],
            ),
        },
        "llm": {
            "RateLimitError": (
                "Anthropic API rate limit exceeded",
                ["Implement token bucket rate limiter", "Add request queuing"],
            ),
            "ContextWindowExceeded": (
                "Input context exceeds model max tokens",
                ["Enable token optimization pipeline", "Truncate graph context to 8k tokens"],
            ),
        },
        "redis": {
            "ConnectionError": (
                "Redis connection lost — cache is unavailable",
                ["Restart Redis container", "Check memory limits"],
            ),
        },
    }

    def __init__(
        self,
        llm_model: str = "claude-sonnet-4-6",
        anthropic_api_key: str | None = None,
    ):
        self._llm = ChatAnthropic(
            model=llm_model,
            api_key=anthropic_api_key,
            max_tokens=2048,
            temperature=0,
        )

    async def analyze_incident(self, trace: IncidentTrace) -> RCAReport:
        """Perform automated root cause analysis on an incident."""
        # 1. Check known patterns first (fast path)
        known_rca = self._match_known_pattern(trace)

        # 2. LLM-based analysis for complex/unknown failures
        llm_analysis = await self._llm_analysis(trace)

        # 3. Determine PHI exposure risk
        phi_risk = self._assess_phi_exposure(trace)

        # 4. Determine severity
        severity = self._classify_severity(trace, phi_risk)

        return RCAReport(
            incident_id=trace.incident_id,
            root_cause=known_rca.get("root_cause") or self._extract_section(llm_analysis, "ROOT CAUSE"),
            contributing_factors=self._extract_bullets(llm_analysis, "CONTRIBUTING FACTORS"),
            blast_radius=self._extract_section(llm_analysis, "BLAST RADIUS"),
            immediate_actions=known_rca.get("actions") or self._extract_bullets(llm_analysis, "IMMEDIATE ACTIONS"),
            prevention_measures=self._extract_bullets(llm_analysis, "PREVENTION"),
            phi_exposure_risk=phi_risk,
            severity=severity,
            mttr_estimate_minutes=self._estimate_mttr(trace, severity),
            raw_analysis=llm_analysis,
        )

    def _match_known_pattern(self, trace: IncidentTrace) -> dict[str, Any]:
        service_patterns = self.KNOWN_PATTERNS.get(trace.service.lower(), {})
        for pattern, (root_cause, actions) in service_patterns.items():
            if pattern.lower() in trace.error_message.lower() or pattern.lower() in trace.error_type.lower():
                return {"root_cause": root_cause, "actions": actions}
        return {}

    async def _llm_analysis(self, trace: IncidentTrace) -> str:
        trace_summary = (
            f"Service: {trace.service}\n"
            f"Error: {trace.error_type}: {trace.error_message}\n"
            f"Affected endpoints: {', '.join(trace.affected_endpoints)}\n"
            f"Duration: {trace.duration_ms:.0f}ms\n"
            f"Retries: {trace.retry_count}\n"
            f"Downstream failures: {', '.join(trace.downstream_failures)}\n"
            f"Metrics: {trace.metrics_snapshot}\n"
            f"Stack trace (last 5 lines):\n"
            + "\n".join(trace.stack_trace.splitlines()[-5:] if trace.stack_trace else [])
        )

        response = await self._llm.ainvoke([
            SystemMessage(content=RCA_SYSTEM_PROMPT),
            SystemMessage(content=f"Incident trace:\n{trace_summary}"),
        ])
        return response.content

    def _assess_phi_exposure(self, trace: IncidentTrace) -> bool:
        phi_indicators = ["phi", "patient", "hipaa", "mrn", "dob", "ssn", "pii", "sensitive"]
        text = (trace.error_message + trace.stack_trace + str(trace.metrics_snapshot)).lower()
        return any(ind in text for ind in phi_indicators)

    def _classify_severity(self, trace: IncidentTrace, phi_risk: bool) -> str:
        if phi_risk:
            return "P0"  # PHI exposure is always P0
        if len(trace.downstream_failures) >= 3:
            return "P0"
        if len(trace.affected_endpoints) >= 2 or trace.retry_count >= 5:
            return "P1"
        if trace.duration_ms > 10000:
            return "P2"
        return "P3"

    def _estimate_mttr(self, trace: IncidentTrace, severity: str) -> int:
        base = {"P0": 15, "P1": 30, "P2": 60, "P3": 120}
        mttr = base.get(severity, 60)
        if trace.downstream_failures:
            mttr += len(trace.downstream_failures) * 10
        return mttr

    def _extract_section(self, text: str, section: str) -> str:
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if section in line:
                for j in range(i + 1, len(lines)):
                    next_line = lines[j].strip()
                    if next_line and not next_line.startswith("-"):
                        return next_line
        return "Analysis unavailable"

    def _extract_bullets(self, text: str, section: str) -> list[str]:
        lines = text.split("\n")
        in_section = False
        bullets = []
        for line in lines:
            if section in line:
                in_section = True
                continue
            if in_section:
                stripped = line.strip()
                if stripped.startswith("-") or stripped.startswith("•"):
                    bullets.append(stripped.lstrip("-•").strip())
                elif stripped and not stripped.startswith(" ") and ":" in stripped:
                    break  # Next section started
        return bullets or ["No specific items identified"]
