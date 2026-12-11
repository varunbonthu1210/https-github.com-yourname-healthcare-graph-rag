"""Prior authorization rules engine — traverses policy graph for auth requirements."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..core.knowledge_graph import KnowledgeGraphManager

logger = logging.getLogger(__name__)


@dataclass
class PriorAuthDecision:
    required: bool
    auto_approved: bool
    approval_criteria: list[str]
    documentation_required: list[str]
    turnaround_days: int
    appeal_process: str
    payer: str
    policy_id: str = ""
    denial_reasons: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)


class PriorAuthorizationEngine:
    """
    Determines prior authorization requirements by traversing the policy knowledge graph.
    Supports multi-hop: Medication → Diagnosis → Payer Policy → Auth Requirements.
    """

    def __init__(self, graph: KnowledgeGraphManager):
        self._graph = graph

    async def check_authorization(
        self,
        procedure_cpt: str,
        diagnosis_icd10: str,
        payer: str,
        patient_context: dict[str, Any] | None = None,
    ) -> PriorAuthDecision:
        """
        Check if prior authorization is required and what criteria must be met.
        Multi-hop: CPT → Policy → Requirement → Documentation.
        """
        # Multi-hop graph traversal
        auth_paths = await self._graph.get_prior_auth_path(diagnosis_icd10, procedure_cpt)

        if not auth_paths:
            return await self._fallback_policy_check(procedure_cpt, payer)

        return self._compile_auth_decision(auth_paths, payer, patient_context)

    async def _fallback_policy_check(
        self, cpt: str, payer: str
    ) -> PriorAuthDecision:
        result = await self._graph.cypher_query(
            """
            MATCH (pol:Policy {payer: $payer})
            WHERE $cpt IN pol.requires_auth_cpt
            RETURN pol.id AS policy_id, pol.turnaround_days AS turnaround,
                   pol.appeal_process AS appeal, pol.auto_approve_criteria AS auto_criteria
            LIMIT 1
            """,
            {"payer": payer, "cpt": cpt},
        )

        if result:
            pol = result[0]
            return PriorAuthDecision(
                required=True,
                auto_approved=False,
                approval_criteria=pol.get("auto_criteria", []),
                documentation_required=["Clinical notes", "Diagnosis documentation"],
                turnaround_days=pol.get("turnaround", 3),
                appeal_process=pol.get("appeal", "Submit written appeal within 60 days"),
                payer=payer,
                policy_id=pol.get("policy_id", ""),
            )

        return PriorAuthDecision(
            required=False,
            auto_approved=True,
            approval_criteria=[],
            documentation_required=[],
            turnaround_days=0,
            appeal_process="N/A",
            payer=payer,
        )

    def _compile_auth_decision(
        self,
        auth_paths: list[dict],
        payer: str,
        patient_context: dict[str, Any] | None,
    ) -> PriorAuthDecision:
        criteria: list[str] = []
        docs: list[str] = []
        alternatives: list[str] = []
        policy_id = ""
        turnaround = 3

        for path in auth_paths:
            req_type = path.get("requirement_type", "")
            req_detail = path.get("requirement_detail", "")

            if req_type == "clinical_criteria":
                criteria.append(req_detail)
            elif req_type == "documentation":
                docs.append(req_detail)
            elif req_type == "alternative":
                alternatives.append(req_detail)

            if path.get("policy"):
                policy_id = path.get("policy", "")
            if path.get("turnaround_days"):
                turnaround = path["turnaround_days"]

        # Check step therapy requirements (must try alternative first)
        step_therapy_met = self._check_step_therapy(patient_context, alternatives)

        return PriorAuthDecision(
            required=True,
            auto_approved=step_therapy_met and len(criteria) == 0,
            approval_criteria=criteria,
            documentation_required=docs or ["Physician clinical notes", "Diagnosis confirmation"],
            turnaround_days=turnaround,
            appeal_process="Submit appeal via payer portal within 60 calendar days of denial",
            payer=payer,
            policy_id=policy_id,
            alternatives=alternatives,
        )

    def _check_step_therapy(
        self,
        patient_context: dict[str, Any] | None,
        required_alternatives: list[str],
    ) -> bool:
        """Check if step therapy requirements have been met."""
        if not required_alternatives or not patient_context:
            return True
        tried_medications = patient_context.get("medication_history", [])
        return any(alt in tried_medications for alt in required_alternatives)

    async def get_payer_policies(self, payer: str) -> list[dict[str, Any]]:
        """List all authorization policies for a payer."""
        return await self._graph.cypher_query(
            """
            MATCH (pol:Policy {payer: $payer})
            RETURN pol.id AS id, pol.name AS name, pol.effective_date AS effective_date,
                   pol.requires_auth_cpt AS auth_required_cpts
            ORDER BY pol.name
            """,
            {"payer": payer},
        )
