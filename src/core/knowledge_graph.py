"""Neo4j knowledge graph manager for healthcare entities."""
from __future__ import annotations

import logging
from typing import Any

from neo4j import AsyncGraphDatabase, AsyncDriver
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class GraphNode(BaseModel):
    id: str
    type: str
    properties: dict[str, Any]


class GraphRelationship(BaseModel):
    source_id: str
    target_id: str
    type: str
    properties: dict[str, Any] = {}


class KnowledgeGraphManager:
    """Manages the Neo4j healthcare knowledge graph."""

    SCHEMA_QUERIES = [
        # Constraints for uniqueness
        "CREATE CONSTRAINT drug_id IF NOT EXISTS FOR (d:Drug) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT condition_id IF NOT EXISTS FOR (c:Condition) REQUIRE c.icd10 IS UNIQUE",
        "CREATE CONSTRAINT procedure_id IF NOT EXISTS FOR (p:Procedure) REQUIRE p.cpt IS UNIQUE",
        "CREATE CONSTRAINT policy_id IF NOT EXISTS FOR (pol:Policy) REQUIRE pol.id IS UNIQUE",
        "CREATE CONSTRAINT patient_id IF NOT EXISTS FOR (pat:Patient) REQUIRE pat.id IS UNIQUE",
        # Full-text search indexes
        "CREATE FULLTEXT INDEX drug_search IF NOT EXISTS FOR (d:Drug) ON EACH [d.name, d.generic_name]",
        "CREATE FULLTEXT INDEX condition_search IF NOT EXISTS FOR (c:Condition) ON EACH [c.name, c.description]",
    ]

    def __init__(self, uri: str, username: str, password: str):
        self._uri = uri
        self._username = username
        self._password = password
        self._driver: AsyncDriver | None = None

    async def connect(self) -> None:
        self._driver = AsyncGraphDatabase.driver(
            self._uri, auth=(self._username, self._password)
        )
        await self._driver.verify_connectivity()
        await self._initialize_schema()
        logger.info("Connected to Neo4j knowledge graph")

    async def close(self) -> None:
        if self._driver:
            await self._driver.close()

    async def _initialize_schema(self) -> None:
        async with self._driver.session() as session:
            for query in self.SCHEMA_QUERIES:
                try:
                    await session.run(query)
                except Exception as e:
                    logger.warning(f"Schema query skipped: {e}")

    async def upsert_node(self, node: GraphNode) -> None:
        query = f"""
        MERGE (n:{node.type} {{id: $id}})
        SET n += $properties
        """
        async with self._driver.session() as session:
            await session.run(query, id=node.id, properties=node.properties)

    async def upsert_relationship(self, rel: GraphRelationship) -> None:
        query = f"""
        MATCH (a {{id: $source_id}})
        MATCH (b {{id: $target_id}})
        MERGE (a)-[r:{rel.type}]->(b)
        SET r += $properties
        """
        async with self._driver.session() as session:
            await session.run(
                query,
                source_id=rel.source_id,
                target_id=rel.target_id,
                properties=rel.properties,
            )

    async def multi_hop_query(
        self,
        start_node_id: str,
        relationship_path: list[str],
        max_hops: int = 4,
    ) -> list[dict[str, Any]]:
        """Execute multi-hop graph traversal for clinical reasoning."""
        rel_pattern = "|".join(relationship_path) if relationship_path else ""
        rel_clause = f"[:{rel_pattern}*1..{max_hops}]" if rel_pattern else f"[*1..{max_hops}]"

        query = f"""
        MATCH path = (start {{id: $start_id}})-{rel_clause}-(end)
        WHERE start.id <> end.id
        RETURN
            [n IN nodes(path) | {{id: n.id, labels: labels(n), props: properties(n)}}] AS nodes,
            [r IN relationships(path) | {{type: type(r), props: properties(r)}}] AS rels,
            length(path) AS hops
        ORDER BY hops ASC
        LIMIT 50
        """
        async with self._driver.session() as session:
            result = await session.run(query, start_id=start_node_id)
            return [record.data() async for record in result]

    async def find_drug_interactions(self, drug_ids: list[str]) -> list[dict[str, Any]]:
        """Find contraindications between a set of drugs."""
        query = """
        MATCH (d1:Drug)-[r:INTERACTS_WITH|CONTRAINDICATED_WITH]->(d2:Drug)
        WHERE d1.id IN $drug_ids AND d2.id IN $drug_ids
        RETURN
            d1.name AS drug1,
            d2.name AS drug2,
            type(r) AS interaction_type,
            r.severity AS severity,
            r.mechanism AS mechanism,
            r.clinical_effect AS clinical_effect
        ORDER BY r.severity DESC
        """
        async with self._driver.session() as session:
            result = await session.run(query, drug_ids=drug_ids)
            return [record.data() async for record in result]

    async def get_prior_auth_path(
        self, icd10_code: str, cpt_code: str
    ) -> list[dict[str, Any]]:
        """Traverse graph from diagnosis to prior authorization rules."""
        query = """
        MATCH path = (c:Condition {icd10: $icd10})-[:REQUIRES_PROCEDURE]->(p:Procedure {cpt: $cpt})
              -[:GOVERNED_BY]->(pol:Policy)
              -[:HAS_REQUIREMENT]->(req:Requirement)
        RETURN
            c.name AS condition,
            p.description AS procedure,
            pol.name AS policy,
            pol.payer AS payer,
            req.type AS requirement_type,
            req.description AS requirement_detail,
            length(path) AS path_length
        ORDER BY path_length
        """
        async with self._driver.session() as session:
            result = await session.run(query, icd10=icd10_code, cpt=cpt_code)
            return [record.data() async for record in result]

    async def cypher_query(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute arbitrary Cypher query (for LLM-generated queries)."""
        async with self._driver.session() as session:
            result = await session.run(query, **(params or {}))
            return [record.data() async for record in result]

    async def get_node_context(self, node_id: str, depth: int = 2) -> dict[str, Any]:
        """Get a node and its neighborhood for RAG context."""
        query = """
        MATCH (n {id: $id})
        OPTIONAL MATCH (n)-[r]-(neighbor)
        RETURN
            n AS center,
            labels(n) AS center_labels,
            collect({
                rel_type: type(r),
                direction: CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END,
                neighbor_id: neighbor.id,
                neighbor_labels: labels(neighbor),
                neighbor_props: properties(neighbor),
                rel_props: properties(r)
            }) AS neighborhood
        """
        async with self._driver.session() as session:
            result = await session.run(query, id=node_id)
            record = await result.single()
            return record.data() if record else {}
