"""Drug-drug interaction and contraindication checker."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..core.knowledge_graph import KnowledgeGraphManager

logger = logging.getLogger(__name__)


class InteractionSeverity(str, Enum):
    CONTRAINDICATED = "contraindicated"
    MAJOR = "major"
    MODERATE = "moderate"
    MINOR = "minor"
    UNKNOWN = "unknown"


@dataclass
class DrugInteraction:
    drug1: str
    drug2: str
    severity: InteractionSeverity
    mechanism: str
    clinical_effect: str
    management: str
    evidence_level: str
    source: str = "Clinical Graph DB"


@dataclass
class DrugInteractionReport:
    patient_id: str
    medications: list[str]
    interactions: list[DrugInteraction]
    contraindications: list[DrugInteraction]
    risk_score: float
    recommendations: list[str]
    hipaa_safe: bool = True


class DrugInteractionChecker:
    """
    Real-time drug interaction checker using the healthcare knowledge graph.
    Traverses the contraindication matrix for multi-drug regimens.
    """

    # Severity weights for risk score calculation
    SEVERITY_WEIGHTS = {
        InteractionSeverity.CONTRAINDICATED: 1.0,
        InteractionSeverity.MAJOR: 0.7,
        InteractionSeverity.MODERATE: 0.4,
        InteractionSeverity.MINOR: 0.1,
        InteractionSeverity.UNKNOWN: 0.2,
    }

    def __init__(self, graph: KnowledgeGraphManager):
        self._graph = graph

    async def check_interactions(
        self,
        drug_names: list[str],
        patient_id: str = "ANONYMOUS",
        patient_context: dict[str, Any] | None = None,
    ) -> DrugInteractionReport:
        """
        Check all pairwise drug interactions for a medication list.
        Also considers patient comorbidities if provided.
        """
        # Resolve drug names to graph IDs
        drug_ids = await self._resolve_drug_ids(drug_names)

        # Fetch pairwise interactions from graph
        raw_interactions = await self._graph.find_drug_interactions(drug_ids)

        interactions: list[DrugInteraction] = []
        contraindications: list[DrugInteraction] = []

        for record in raw_interactions:
            severity = InteractionSeverity(
                record.get("severity", "unknown").lower()
            )
            interaction = DrugInteraction(
                drug1=record["drug1"],
                drug2=record["drug2"],
                severity=severity,
                mechanism=record.get("mechanism", "Unknown mechanism"),
                clinical_effect=record.get("clinical_effect", "Effect not specified"),
                management=record.get("management", "Consult clinical pharmacist"),
                evidence_level=record.get("evidence_level", "Level C"),
            )
            interactions.append(interaction)
            if severity == InteractionSeverity.CONTRAINDICATED:
                contraindications.append(interaction)

        # Apply patient comorbidity adjustments
        if patient_context:
            await self._apply_comorbidity_risk(interactions, patient_context)

        risk_score = self._calculate_risk_score(interactions)
        recommendations = self._generate_recommendations(interactions, patient_context)

        return DrugInteractionReport(
            patient_id=patient_id,
            medications=drug_names,
            interactions=interactions,
            contraindications=contraindications,
            risk_score=risk_score,
            recommendations=recommendations,
        )

    async def _resolve_drug_ids(self, drug_names: list[str]) -> list[str]:
        """Map drug names to graph node IDs."""
        ids = []
        for name in drug_names:
            result = await self._graph.cypher_query(
                """
                MATCH (d:Drug)
                WHERE toLower(d.name) = toLower($name)
                   OR toLower(d.generic_name) = toLower($name)
                   OR any(brand IN d.brand_names WHERE toLower(brand) = toLower($name))
                RETURN d.id AS id
                LIMIT 1
                """,
                {"name": name},
            )
            if result:
                ids.append(result[0]["id"])
            else:
                # Fuzzy match fallback
                fuzzy = await self._graph.cypher_query(
                    "MATCH (d:Drug) WHERE d.name CONTAINS $name RETURN d.id AS id LIMIT 1",
                    {"name": name},
                )
                if fuzzy:
                    ids.append(fuzzy[0]["id"])
                else:
                    logger.warning(f"Drug not found in graph: {name}")
        return ids

    async def _apply_comorbidity_risk(
        self,
        interactions: list[DrugInteraction],
        patient_context: dict[str, Any],
    ) -> None:
        """Upgrade severity for interactions relevant to patient comorbidities."""
        comorbidities = patient_context.get("comorbidities", [])
        renal_impaired = "chronic_kidney_disease" in comorbidities
        hepatic_impaired = "liver_disease" in comorbidities
        elderly = patient_context.get("age", 0) >= 65

        for interaction in interactions:
            mechanism = interaction.mechanism.lower()
            if renal_impaired and "renal" in mechanism:
                if interaction.severity == InteractionSeverity.MODERATE:
                    interaction.severity = InteractionSeverity.MAJOR
                    interaction.clinical_effect += " [ELEVATED RISK: Renal Impairment]"
            if hepatic_impaired and "hepatic" in mechanism or "cyp" in mechanism:
                if interaction.severity == InteractionSeverity.MODERATE:
                    interaction.severity = InteractionSeverity.MAJOR
                    interaction.clinical_effect += " [ELEVATED RISK: Hepatic Impairment]"
            if elderly and interaction.severity == InteractionSeverity.MINOR:
                interaction.clinical_effect += " [NOTE: Elderly patient — monitor closely]"

    def _calculate_risk_score(self, interactions: list[DrugInteraction]) -> float:
        """Compute composite risk score 0.0 - 1.0."""
        if not interactions:
            return 0.0
        total = sum(self.SEVERITY_WEIGHTS[i.severity] for i in interactions)
        # Cap at 1.0 with diminishing returns
        return min(1.0, total / max(len(interactions), 1))

    def _generate_recommendations(
        self,
        interactions: list[DrugInteraction],
        patient_context: dict[str, Any] | None,
    ) -> list[str]:
        recs = []
        contraindicated = [i for i in interactions if i.severity == InteractionSeverity.CONTRAINDICATED]
        major = [i for i in interactions if i.severity == InteractionSeverity.MAJOR]

        if contraindicated:
            pairs = [f"{i.drug1} + {i.drug2}" for i in contraindicated]
            recs.append(f"CONTRAINDICATED: Do not co-administer {', '.join(pairs)}")

        if major:
            recs.append("Notify prescriber of major interaction risks before dispensing")
            recs.append("Consider therapeutic alternatives or enhanced monitoring protocol")

        if patient_context and patient_context.get("age", 0) >= 65:
            recs.append("Apply Beers Criteria screening for geriatric patient")

        if not interactions:
            recs.append("No significant drug interactions detected in current medication list")

        return recs
