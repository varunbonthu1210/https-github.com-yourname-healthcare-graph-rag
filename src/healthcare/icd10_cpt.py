"""ICD-10/CPT billing policy engine."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..core.knowledge_graph import KnowledgeGraphManager

logger = logging.getLogger(__name__)


@dataclass
class BillingValidationResult:
    valid: bool
    icd10_code: str
    cpt_code: str
    payer: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage_details: dict[str, Any] = field(default_factory=dict)
    bundling_rules: list[str] = field(default_factory=list)
    modifier_requirements: list[str] = field(default_factory=list)


class BillingPolicyEngine:
    """
    Validates ICD-10/CPT coding pairs against payer billing policies.
    Traverses the policy graph to enforce medical necessity and bundling rules.
    """

    # CMS Correct Coding Initiative — common mutually exclusive pairs
    NCCI_BUNDLED_PAIRS = {
        ("99213", "99214"),  # E&M same day
        ("93000", "93005"),  # ECG components
        ("27447", "27310"),  # Knee replacement + arthrotomy
    }

    def __init__(self, graph: KnowledgeGraphManager):
        self._graph = graph

    async def validate_claim(
        self,
        icd10_code: str,
        cpt_codes: list[str],
        payer: str = "CMS",
        rendering_provider_npi: str | None = None,
    ) -> list[BillingValidationResult]:
        """
        Validate a set of CPT codes against an ICD-10 diagnosis for a given payer.
        Returns one result per CPT code.
        """
        results = []
        for cpt in cpt_codes:
            result = await self._validate_single_pair(icd10_code, cpt, payer)
            results.append(result)

        # Check NCCI bundling across all CPT codes in the claim
        self._apply_bundling_rules(results, cpt_codes)
        return results

    async def _validate_single_pair(
        self, icd10: str, cpt: str, payer: str
    ) -> BillingValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        coverage = {}
        modifiers = []

        # 1. Medical necessity check via graph
        necessity_path = await self._graph.get_prior_auth_path(icd10, cpt)

        if not necessity_path:
            # Try broad policy lookup
            policy_check = await self._graph.cypher_query(
                """
                MATCH (pol:Policy {payer: $payer})
                WHERE pol.covered_cpt_codes IS NOT NULL
                  AND $cpt IN pol.covered_cpt_codes
                  AND any(dx IN pol.covered_icd10_prefixes
                          WHERE $icd10 STARTS WITH dx)
                RETURN pol.name AS policy, pol.coverage_percent AS coverage,
                       pol.requires_auth AS requires_auth
                LIMIT 1
                """,
                {"payer": payer, "cpt": cpt, "icd10": icd10},
            )

            if not policy_check:
                errors.append(
                    f"No coverage policy found for CPT {cpt} with diagnosis {icd10} "
                    f"under {payer}"
                )
            else:
                pol = policy_check[0]
                coverage = pol
                if pol.get("requires_auth"):
                    warnings.append(f"Prior authorization required for CPT {cpt} under {payer}")
        else:
            pol_data = necessity_path[0]
            coverage = pol_data
            if pol_data.get("requirement_type") == "prior_auth":
                warnings.append(f"Prior authorization required: {pol_data.get('requirement_detail')}")

        # 2. ICD-10 specificity check
        if len(icd10.replace(".", "")) < 4:
            errors.append(
                f"ICD-10 code {icd10} lacks required specificity — use 4+ character code"
            )

        # 3. CPT-specific modifier requirements
        modifiers = await self._get_modifier_requirements(cpt, payer)

        return BillingValidationResult(
            valid=len(errors) == 0,
            icd10_code=icd10,
            cpt_code=cpt,
            payer=payer,
            errors=errors,
            warnings=warnings,
            coverage_details=coverage,
            modifier_requirements=modifiers,
        )

    async def _get_modifier_requirements(self, cpt: str, payer: str) -> list[str]:
        result = await self._graph.cypher_query(
            """
            MATCH (p:Procedure {cpt: $cpt})-[:REQUIRES_MODIFIER]->(m:Modifier)
            WHERE m.payer = $payer OR m.payer = 'ALL'
            RETURN m.code AS code, m.description AS description
            """,
            {"cpt": cpt, "payer": payer},
        )
        return [f"{r['code']}: {r['description']}" for r in result]

    def _apply_bundling_rules(
        self, results: list[BillingValidationResult], all_cpts: list[str]
    ) -> None:
        """Flag NCCI mutually exclusive or bundled CPT code pairs."""
        cpt_set = set(all_cpts)
        for cpt_a, cpt_b in self.NCCI_BUNDLED_PAIRS:
            if cpt_a in cpt_set and cpt_b in cpt_set:
                for r in results:
                    if r.cpt_code in (cpt_a, cpt_b):
                        r.bundling_rules.append(
                            f"NCCI Edit: {cpt_a} and {cpt_b} cannot be billed together "
                            f"on the same date of service without modifier 59/XU"
                        )
                        r.valid = False

    async def get_icd10_description(self, code: str) -> str:
        result = await self._graph.cypher_query(
            "MATCH (c:Condition {icd10: $code}) RETURN c.name AS name",
            {"code": code},
        )
        return result[0]["name"] if result else f"Unknown ICD-10 code: {code}"

    async def get_cpt_description(self, code: str) -> str:
        result = await self._graph.cypher_query(
            "MATCH (p:Procedure {cpt: $code}) RETURN p.description AS description",
            {"code": code},
        )
        return result[0]["description"] if result else f"Unknown CPT code: {code}"
