"""Healthcare Graph RAG engine — multi-hop clinical reasoning."""
from __future__ import annotations

import logging
from typing import Any

from langchain.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from .embeddings import EmbeddingPipeline
from .knowledge_graph import KnowledgeGraphManager

logger = logging.getLogger(__name__)

CLINICAL_SYSTEM_PROMPT = """You are a clinical decision support AI assistant with expertise in:
- Drug-drug interaction analysis
- ICD-10/CPT billing compliance
- HIPAA/DISHA privacy regulations
- Prior authorization policies
- Clinical comorbidity assessment

You reason step-by-step over structured graph evidence. Always cite the specific graph nodes
and relationships used in your reasoning. Flag any safety concerns with [SAFETY ALERT].
Never generate or reveal PHI (Protected Health Information) in your responses.

Graph Context:
{graph_context}

Clinical Guidelines:
{guidelines}
"""

QUERY_REWRITE_PROMPT = """Given the following clinical query, extract:
1. The primary medical entity (drug name, ICD-10 code, CPT code, condition)
2. The relationship path needed (e.g., Drug→Interaction→Drug, Condition→Procedure→Policy)
3. Any compliance requirements mentioned

Query: {query}

Respond in JSON: {{"entity": "...", "entity_type": "Drug|Condition|Procedure|Policy",
"relationship_path": ["REL1", "REL2"], "compliance_focus": "HIPAA|Prior_Auth|Drug_Safety|Billing"}}
"""


class HealthcareGraphRAG:
    """
    Multi-hop Graph RAG engine for clinical queries.

    Flow: Query → Rewrite → Graph Traversal → Context Assembly → LLM Generation
    """

    def __init__(
        self,
        graph: KnowledgeGraphManager,
        embeddings: EmbeddingPipeline,
        llm_model: str = "claude-sonnet-4-6",
        anthropic_api_key: str | None = None,
    ):
        self._graph = graph
        self._embeddings = embeddings
        self._llm = ChatAnthropic(
            model=llm_model,
            api_key=anthropic_api_key,
            max_tokens=4096,
            temperature=0,
        )
        self._query_parser = self._build_query_parser()
        self._rag_chain = self._build_rag_chain()

    def _build_query_parser(self):
        prompt = ChatPromptTemplate.from_template(QUERY_REWRITE_PROMPT)
        return prompt | self._llm | StrOutputParser()

    def _build_rag_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", CLINICAL_SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        return (
            RunnablePassthrough.assign(
                graph_context=lambda x: x.get("graph_context", "No graph context available"),
                guidelines=lambda x: x.get("guidelines", "Standard clinical guidelines apply"),
            )
            | prompt
            | self._llm
            | StrOutputParser()
        )

    async def query(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        max_hops: int = 4,
    ) -> dict[str, Any]:
        """
        Execute a multi-hop clinical query.
        Returns answer, graph evidence, and reasoning trace.
        """
        # 1. Check semantic cache
        cached = await self._embeddings.get_cached_response(question)
        if cached:
            return {**cached, "cache_hit": True}

        # 2. Parse query to extract entities and relationship paths
        query_analysis = await self._parse_query(question)

        # 3. Retrieve graph context via multi-hop traversal
        graph_context = await self._retrieve_graph_context(
            query_analysis, patient_context, max_hops
        )

        # 4. Generate clinical answer
        answer = await self._rag_chain.ainvoke({
            "question": question,
            "graph_context": graph_context["formatted"],
            "guidelines": graph_context.get("guidelines", ""),
        })

        response = {
            "answer": answer,
            "graph_evidence": graph_context["nodes"],
            "reasoning_hops": graph_context["hop_count"],
            "query_analysis": query_analysis,
            "cache_hit": False,
        }

        # 5. Cache for future similar queries
        await self._embeddings.cache_response(question, response)

        return response

    async def _parse_query(self, question: str) -> dict[str, Any]:
        """Extract entities and traversal path from natural language query."""
        import json

        try:
            raw = await self._query_parser.ainvoke({"query": question})
            # Extract JSON from possible markdown code blocks
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Query parsing failed, using defaults: {e}")
            return {
                "entity": question[:50],
                "entity_type": "Unknown",
                "relationship_path": [],
                "compliance_focus": "General",
            }

    async def _retrieve_graph_context(
        self,
        query_analysis: dict[str, Any],
        patient_context: dict[str, Any] | None,
        max_hops: int,
    ) -> dict[str, Any]:
        """Retrieve and format graph context for the LLM."""
        entity = query_analysis.get("entity", "")
        rel_path = query_analysis.get("relationship_path", [])

        nodes = []
        hop_count = 0

        try:
            # Find the entity node
            entity_results = await self._graph.cypher_query(
                """
                MATCH (n) WHERE n.name CONTAINS $name OR n.id = $name
                   OR n.generic_name CONTAINS $name OR n.icd10 = $name
                   OR n.cpt = $name
                RETURN n.id AS id, labels(n) AS labels, properties(n) AS props
                LIMIT 5
                """,
                {"name": entity},
            )

            if entity_results:
                start_id = entity_results[0]["id"]
                hops = await self._graph.multi_hop_query(start_id, rel_path, max_hops)
                nodes = hops
                hop_count = max((h.get("hops", 0) for h in hops), default=0)
        except Exception as e:
            logger.warning(f"Graph retrieval error: {e}")

        # Add patient comorbidity context if provided
        if patient_context:
            nodes.append({"patient_context": patient_context, "hops": 0})

        formatted = self._format_graph_context(nodes, query_analysis)

        return {"formatted": formatted, "nodes": nodes, "hop_count": hop_count}

    def _format_graph_context(
        self, nodes: list[dict], query_analysis: dict[str, Any]
    ) -> str:
        """Convert graph traversal results to LLM-readable context."""
        if not nodes:
            return "No direct graph evidence found. Applying general clinical guidelines."

        lines = [f"Graph Evidence ({len(nodes)} paths found):"]
        for i, path in enumerate(nodes[:10], 1):
            if "nodes" in path and "rels" in path:
                node_names = [
                    n.get("props", {}).get("name", n.get("id", "?"))
                    for n in path["nodes"]
                ]
                rel_types = [r.get("type", "?") for r in path["rels"]]
                path_str = " → ".join(
                    f"{n} --[{r}]-->" if j < len(rel_types) else n
                    for j, (n, r) in enumerate(
                        zip(node_names, rel_types + [""])
                    )
                )
                lines.append(f"  Path {i} ({path.get('hops', '?')} hops): {path_str}")
            elif "patient_context" in path:
                ctx = path["patient_context"]
                lines.append(f"  Patient: age={ctx.get('age')}, "
                              f"comorbidities={ctx.get('comorbidities', [])}")

        lines.append(f"\nCompliance focus: {query_analysis.get('compliance_focus', 'General')}")
        return "\n".join(lines)
