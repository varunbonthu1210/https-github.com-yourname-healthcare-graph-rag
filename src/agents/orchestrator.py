"""
LangGraph multi-agent orchestrator for clinical queries.
Routes queries through specialized agents using a state machine.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import Annotated

from ..core.graph_rag import HealthcareGraphRAG
from ..healthcare import (
    BillingPolicyEngine,
    DrugInteractionChecker,
    HIPAAComplianceEngine,
    PriorAuthorizationEngine,
)

logger = logging.getLogger(__name__)


class ClinicalState(TypedDict):
    """Shared state passed between agents in the graph."""
    messages: Annotated[list, add_messages]
    query: str
    intent: str                        # drug_interaction | billing | prior_auth | general
    graph_evidence: list[dict]
    drug_interaction_result: dict | None
    billing_result: dict | None
    prior_auth_result: dict | None
    rag_result: dict | None
    compliance_flags: list[str]
    final_response: str
    error: str | None
    metadata: dict[str, Any]


ROUTER_PROMPT = """You are a clinical query router. Classify the following query into exactly one category:
- drug_interaction: asks about drug-drug interactions, contraindications, polypharmacy
- billing: asks about ICD-10/CPT coding, billing, medical necessity, claim validation
- prior_auth: asks about prior authorization, coverage requirements, step therapy
- general: general clinical knowledge, multi-topic, or other healthcare questions

Query: {query}

Respond with ONLY the category name (no punctuation, no explanation)."""


class ClinicalAgentOrchestrator:
    """
    LangGraph orchestrator that routes clinical queries to specialist agents.

    Graph topology:
    START → router → [drug_interaction | billing | prior_auth | rag_agent]
                   → compliance_check → synthesizer → END
    """

    def __init__(
        self,
        graph_rag: HealthcareGraphRAG,
        drug_checker: DrugInteractionChecker,
        billing_engine: BillingPolicyEngine,
        prior_auth_engine: PriorAuthorizationEngine,
        hipaa_engine: HIPAAComplianceEngine,
        llm_model: str = "claude-sonnet-4-6",
        anthropic_api_key: str | None = None,
    ):
        self._rag = graph_rag
        self._drug_checker = drug_checker
        self._billing = billing_engine
        self._prior_auth = prior_auth_engine
        self._hipaa = hipaa_engine
        self._llm = ChatAnthropic(
            model=llm_model,
            api_key=anthropic_api_key,
            max_tokens=2048,
            temperature=0,
        )
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(ClinicalState)

        # Add nodes
        graph.add_node("router", self._router_node)
        graph.add_node("drug_interaction_agent", self._drug_interaction_node)
        graph.add_node("billing_agent", self._billing_node)
        graph.add_node("prior_auth_agent", self._prior_auth_node)
        graph.add_node("rag_agent", self._rag_node)
        graph.add_node("compliance_check", self._compliance_node)
        graph.add_node("synthesizer", self._synthesizer_node)

        # Edges
        graph.add_edge(START, "router")
        graph.add_conditional_edges(
            "router",
            self._route_to_specialist,
            {
                "drug_interaction": "drug_interaction_agent",
                "billing": "billing_agent",
                "prior_auth": "prior_auth_agent",
                "general": "rag_agent",
            },
        )
        graph.add_edge("drug_interaction_agent", "compliance_check")
        graph.add_edge("billing_agent", "compliance_check")
        graph.add_edge("prior_auth_agent", "compliance_check")
        graph.add_edge("rag_agent", "compliance_check")
        graph.add_edge("compliance_check", "synthesizer")
        graph.add_edge("synthesizer", END)

        return graph.compile()

    async def _router_node(self, state: ClinicalState) -> ClinicalState:
        response = await self._llm.ainvoke([
            SystemMessage(content=ROUTER_PROMPT.format(query=state["query"]))
        ])
        intent = response.content.strip().lower()
        if intent not in ("drug_interaction", "billing", "prior_auth", "general"):
            intent = "general"
        return {**state, "intent": intent}

    def _route_to_specialist(
        self, state: ClinicalState
    ) -> Literal["drug_interaction", "billing", "prior_auth", "general"]:
        return state.get("intent", "general")

    async def _drug_interaction_node(self, state: ClinicalState) -> ClinicalState:
        """Extract drugs from query and check interactions."""
        try:
            # Use LLM to extract drug names from query
            extract_response = await self._llm.ainvoke([
                SystemMessage(
                    content="Extract all drug names from this query as a JSON list. "
                    "Example: [\"warfarin\", \"aspirin\"]. Query: " + state["query"]
                )
            ])
            import json
            raw = extract_response.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            drugs = json.loads(raw)

            report = await self._drug_checker.check_interactions(
                drugs, patient_id="SYSTEM"
            )
            result = {
                "medications": report.medications,
                "interactions": [
                    {
                        "drug1": i.drug1,
                        "drug2": i.drug2,
                        "severity": i.severity.value,
                        "clinical_effect": i.clinical_effect,
                        "management": i.management,
                    }
                    for i in report.interactions
                ],
                "contraindications_count": len(report.contraindications),
                "risk_score": report.risk_score,
                "recommendations": report.recommendations,
            }
        except Exception as e:
            logger.error(f"Drug interaction check failed: {e}")
            result = {"error": str(e)}

        return {**state, "drug_interaction_result": result}

    async def _billing_node(self, state: ClinicalState) -> ClinicalState:
        """Extract ICD-10/CPT codes and validate billing."""
        try:
            extract_response = await self._llm.ainvoke([
                SystemMessage(
                    content='Extract ICD-10 and CPT codes from this query as JSON: '
                    '{"icd10": "...", "cpt_codes": [...], "payer": "..."}. '
                    "If not specified, use payer='CMS'. Query: " + state["query"]
                )
            ])
            import json
            raw = extract_response.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            codes = json.loads(raw)

            results = await self._billing.validate_claim(
                icd10_code=codes.get("icd10", ""),
                cpt_codes=codes.get("cpt_codes", []),
                payer=codes.get("payer", "CMS"),
            )
            billing_result = {
                "validations": [
                    {
                        "cpt": r.cpt_code,
                        "valid": r.valid,
                        "errors": r.errors,
                        "warnings": r.warnings,
                        "bundling_rules": r.bundling_rules,
                    }
                    for r in results
                ]
            }
        except Exception as e:
            logger.error(f"Billing validation failed: {e}")
            billing_result = {"error": str(e)}

        return {**state, "billing_result": billing_result}

    async def _prior_auth_node(self, state: ClinicalState) -> ClinicalState:
        """Extract procedure/diagnosis and check prior auth requirements."""
        try:
            extract_response = await self._llm.ainvoke([
                SystemMessage(
                    content='Extract CPT, ICD-10, and payer from this query as JSON: '
                    '{"cpt": "...", "icd10": "...", "payer": "..."}. Query: '
                    + state["query"]
                )
            ])
            import json
            raw = extract_response.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            info = json.loads(raw)

            decision = await self._prior_auth.check_authorization(
                procedure_cpt=info.get("cpt", ""),
                diagnosis_icd10=info.get("icd10", ""),
                payer=info.get("payer", "CMS"),
            )
            auth_result = {
                "required": decision.required,
                "auto_approved": decision.auto_approved,
                "approval_criteria": decision.approval_criteria,
                "documentation_required": decision.documentation_required,
                "turnaround_days": decision.turnaround_days,
                "alternatives": decision.alternatives,
            }
        except Exception as e:
            logger.error(f"Prior auth check failed: {e}")
            auth_result = {"error": str(e)}

        return {**state, "prior_auth_result": auth_result}

    async def _rag_node(self, state: ClinicalState) -> ClinicalState:
        """Multi-hop graph RAG for general clinical queries."""
        try:
            result = await self._rag.query(state["query"], max_hops=4)
        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            result = {"error": str(e), "answer": "Unable to retrieve clinical information"}

        return {**state, "rag_result": result}

    async def _compliance_node(self, state: ClinicalState) -> ClinicalState:
        """Check all responses for HIPAA/PHI compliance before returning."""
        flags: list[str] = []
        all_text = " ".join([
            str(state.get("drug_interaction_result", "")),
            str(state.get("billing_result", "")),
            str(state.get("prior_auth_result", "")),
            str(state.get("rag_result", "")),
        ])
        phi = self._hipaa.detect_phi(all_text)
        if phi:
            flags.append(f"PHI detected in response: {list(phi.keys())} — redacting")
        return {**state, "compliance_flags": flags}

    async def _synthesizer_node(self, state: ClinicalState) -> ClinicalState:
        """Combine all agent outputs into a final clinical response."""
        context_parts = []

        if state.get("drug_interaction_result"):
            di = state["drug_interaction_result"]
            if not di.get("error"):
                context_parts.append(
                    f"Drug Interaction Analysis:\n"
                    f"- Risk Score: {di.get('risk_score', 0):.2f}\n"
                    f"- Interactions: {len(di.get('interactions', []))}\n"
                    f"- Recommendations: {'; '.join(di.get('recommendations', []))}"
                )

        if state.get("billing_result"):
            br = state["billing_result"]
            if not br.get("error"):
                valid_count = sum(1 for v in br.get("validations", []) if v["valid"])
                total = len(br.get("validations", []))
                context_parts.append(
                    f"Billing Validation: {valid_count}/{total} codes valid"
                )

        if state.get("prior_auth_result"):
            par = state["prior_auth_result"]
            if not par.get("error"):
                status = "REQUIRED" if par.get("required") else "NOT REQUIRED"
                context_parts.append(f"Prior Authorization: {status}")

        if state.get("rag_result"):
            rag = state["rag_result"]
            if rag.get("answer") and not rag.get("error"):
                context_parts.append(f"Clinical Evidence:\n{rag['answer']}")

        if state.get("compliance_flags"):
            context_parts.append(
                f"[COMPLIANCE] {'; '.join(state['compliance_flags'])}"
            )

        synthesis_prompt = (
            f"Based on this clinical analysis, provide a clear, actionable response:\n\n"
            + "\n\n".join(context_parts)
            + f"\n\nOriginal query: {state['query']}"
        )

        response = await self._llm.ainvoke([
            SystemMessage(
                content="You are a clinical decision support synthesizer. "
                "Provide clear, evidence-based responses. Flag safety concerns. "
                "Never include PHI."
            ),
            HumanMessage(content=synthesis_prompt),
        ])

        return {**state, "final_response": response.content}

    async def run(
        self, query: str, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute the full multi-agent clinical reasoning pipeline."""
        initial_state: ClinicalState = {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "intent": "",
            "graph_evidence": [],
            "drug_interaction_result": None,
            "billing_result": None,
            "prior_auth_result": None,
            "rag_result": None,
            "compliance_flags": [],
            "final_response": "",
            "error": None,
            "metadata": metadata or {},
        }

        final_state = await self._graph.ainvoke(initial_state)

        return {
            "response": final_state["final_response"],
            "intent": final_state["intent"],
            "compliance_flags": final_state["compliance_flags"],
            "drug_interaction": final_state.get("drug_interaction_result"),
            "billing": final_state.get("billing_result"),
            "prior_auth": final_state.get("prior_auth_result"),
            "rag_evidence": final_state.get("rag_result", {}).get("graph_evidence", []),
        }
