"""
Seed the Neo4j knowledge graph with sample healthcare data.
Run: python data/seed_graph.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.core.knowledge_graph import GraphNode, GraphRelationship, KnowledgeGraphManager

# ── Sample Drug Data ─────────────────────────────────────────────────────────
DRUGS = [
    {"id": "warfarin", "name": "Warfarin", "generic_name": "warfarin",
     "brand_names": ["Coumadin", "Jantoven"], "drug_class": "anticoagulant",
     "mechanism": "Vitamin K antagonist", "half_life_hours": 40},
    {"id": "aspirin", "name": "Aspirin", "generic_name": "acetylsalicylic acid",
     "brand_names": ["Bayer", "Ecotrin"], "drug_class": "NSAID/antiplatelet",
     "mechanism": "COX-1/COX-2 inhibitor", "half_life_hours": 0.25},
    {"id": "clopidogrel", "name": "Clopidogrel", "generic_name": "clopidogrel",
     "brand_names": ["Plavix"], "drug_class": "P2Y12 inhibitor",
     "mechanism": "ADP receptor inhibitor", "half_life_hours": 6},
    {"id": "metformin", "name": "Metformin", "generic_name": "metformin",
     "brand_names": ["Glucophage"], "drug_class": "biguanide",
     "mechanism": "AMPK activator, reduces hepatic glucose production", "half_life_hours": 6},
    {"id": "lisinopril", "name": "Lisinopril", "generic_name": "lisinopril",
     "brand_names": ["Zestril", "Prinivil"], "drug_class": "ACE inhibitor",
     "mechanism": "ACE inhibitor", "half_life_hours": 12},
    {"id": "simvastatin", "name": "Simvastatin", "generic_name": "simvastatin",
     "brand_names": ["Zocor"], "drug_class": "statin",
     "mechanism": "HMG-CoA reductase inhibitor", "half_life_hours": 2},
    {"id": "amiodarone", "name": "Amiodarone", "generic_name": "amiodarone",
     "brand_names": ["Cordarone"], "drug_class": "antiarrhythmic",
     "mechanism": "Class III antiarrhythmic, multiple channel blocker", "half_life_hours": 1680},
    {"id": "fluconazole", "name": "Fluconazole", "generic_name": "fluconazole",
     "brand_names": ["Diflucan"], "drug_class": "azole antifungal",
     "mechanism": "CYP2C9/CYP3A4 inhibitor, ergosterol synthesis inhibitor", "half_life_hours": 30},
]

# ── Drug-Drug Interactions ────────────────────────────────────────────────────
DRUG_INTERACTIONS = [
    {"source": "warfarin", "target": "aspirin", "type": "INTERACTS_WITH",
     "severity": "major", "mechanism": "Additive anticoagulant/antiplatelet effect",
     "clinical_effect": "Increased bleeding risk including GI and intracranial hemorrhage",
     "management": "Avoid combination if possible; if necessary, reduce warfarin dose and monitor INR closely",
     "evidence_level": "Level A"},
    {"source": "warfarin", "target": "amiodarone", "type": "CONTRAINDICATED_WITH",
     "severity": "contraindicated", "mechanism": "CYP2C9 inhibition increases warfarin plasma levels",
     "clinical_effect": "Dramatic INR elevation, potentially fatal bleeding",
     "management": "If co-administration unavoidable, reduce warfarin dose by 30-50% and monitor INR daily",
     "evidence_level": "Level A"},
    {"source": "warfarin", "target": "fluconazole", "type": "CONTRAINDICATED_WITH",
     "severity": "contraindicated", "mechanism": "CYP2C9 inhibition by fluconazole",
     "clinical_effect": "Significantly increased INR, hemorrhage risk",
     "management": "Use alternative antifungal (terbinafine) or reduce warfarin by 50% with daily INR monitoring",
     "evidence_level": "Level A"},
    {"source": "simvastatin", "target": "amiodarone", "type": "INTERACTS_WITH",
     "severity": "major", "mechanism": "Amiodarone inhibits CYP3A4, increasing simvastatin exposure",
     "clinical_effect": "Myopathy, rhabdomyolysis risk",
     "management": "Max simvastatin dose 20mg/day with amiodarone; consider pravastatin instead",
     "evidence_level": "Level B"},
    {"source": "lisinopril", "target": "metformin", "type": "INTERACTS_WITH",
     "severity": "minor", "mechanism": "ACE inhibitor may enhance insulin sensitivity",
     "clinical_effect": "Slight hypoglycemia risk in diabetic patients",
     "management": "Monitor blood glucose; generally safe combination",
     "evidence_level": "Level C"},
    {"source": "aspirin", "target": "clopidogrel", "type": "INTERACTS_WITH",
     "severity": "moderate", "mechanism": "Dual antiplatelet therapy — synergistic bleeding risk",
     "clinical_effect": "Increased GI bleeding; also increased cardiovascular protection in ACS",
     "management": "Standard dual antiplatelet therapy post-ACS/stent — benefits outweigh risks; add PPI",
     "evidence_level": "Level A"},
]

# ── Conditions (ICD-10) ──────────────────────────────────────────────────────
CONDITIONS = [
    {"id": "cond_af", "icd10": "I48.0", "name": "Atrial Fibrillation, Paroxysmal",
     "description": "Episodic irregular rapid atrial rhythm"},
    {"id": "cond_dvt", "icd10": "I82.401", "name": "Deep Vein Thrombosis, Unspecified",
     "description": "Blood clot in deep vein"},
    {"id": "cond_dm2", "icd10": "E11.9", "name": "Type 2 Diabetes Mellitus without complications",
     "description": "Non-insulin-dependent diabetes mellitus"},
    {"id": "cond_htn", "icd10": "I10", "name": "Essential Hypertension",
     "description": "Primary high blood pressure"},
    {"id": "cond_ckd3", "icd10": "N18.3", "name": "Chronic Kidney Disease, Stage 3",
     "description": "Moderate loss of kidney function, GFR 30-59"},
    {"id": "cond_knee_oa", "icd10": "M17.11", "name": "Primary Osteoarthritis, Right Knee",
     "description": "Degenerative joint disease of right knee"},
]

# ── Procedures (CPT) ─────────────────────────────────────────────────────────
PROCEDURES = [
    {"id": "proc_99213", "cpt": "99213", "description": "Office visit, established patient, low complexity",
     "rvu": 1.3, "category": "E&M"},
    {"id": "proc_99214", "cpt": "99214", "description": "Office visit, established patient, moderate complexity",
     "rvu": 1.92, "category": "E&M"},
    {"id": "proc_27447", "cpt": "27447", "description": "Total knee arthroplasty",
     "rvu": 20.75, "category": "Surgery"},
    {"id": "proc_93306", "cpt": "93306", "description": "Echocardiography with spectral and color Doppler",
     "rvu": 3.49, "category": "Cardiology"},
    {"id": "proc_93000", "cpt": "93000", "description": "Electrocardiogram, routine ECG with interpretation",
     "rvu": 0.57, "category": "Cardiology"},
]

# ── Payer Policies ────────────────────────────────────────────────────────────
POLICIES = [
    {"id": "cms_knee_tka", "name": "CMS Total Knee Arthroplasty Policy",
     "payer": "CMS", "effective_date": "2024-01-01",
     "requires_auth_cpt": ["27447"],
     "covered_cpt_codes": ["27447"],
     "covered_icd10_prefixes": ["M17"],
     "turnaround_days": 3,
     "appeal_process": "Submit written appeal via CMS portal within 60 days"},
    {"id": "cms_echo", "name": "CMS Echocardiography Coverage",
     "payer": "CMS", "effective_date": "2024-01-01",
     "requires_auth_cpt": [],
     "covered_cpt_codes": ["93306", "93000"],
     "covered_icd10_prefixes": ["I48", "I50", "I25"],
     "turnaround_days": 0,
     "appeal_process": "N/A"},
]

# ── Requirements ──────────────────────────────────────────────────────────────
REQUIREMENTS = [
    {"id": "req_tka_criteria", "type": "clinical_criteria",
     "description": "Failed conservative therapy (PT ≥6 weeks, NSAIDs ≥3 months) for knee OA"},
    {"id": "req_tka_xray", "type": "documentation",
     "description": "Weight-bearing knee X-ray showing Kellgren-Lawrence Grade 3-4 OA"},
    {"id": "req_tka_pt", "type": "alternative",
     "description": "Physical therapy — 6 weeks minimum"},
]


async def seed_graph():
    graph = KnowledgeGraphManager(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "password"),
    )
    await graph.connect()
    print("Connected to Neo4j — seeding healthcare knowledge graph...")

    # Seed Drugs
    for drug in DRUGS:
        await graph.upsert_node(GraphNode(id=drug["id"], type="Drug", properties=drug))
    print(f"  ✓ Seeded {len(DRUGS)} drugs")

    # Seed Drug Interactions
    for interaction in DRUG_INTERACTIONS:
        props = {k: v for k, v in interaction.items() if k not in ("source", "target", "type")}
        await graph.upsert_relationship(GraphRelationship(
            source_id=interaction["source"],
            target_id=interaction["target"],
            type=interaction["type"],
            properties=props,
        ))
    print(f"  ✓ Seeded {len(DRUG_INTERACTIONS)} drug interactions")

    # Seed Conditions
    for cond in CONDITIONS:
        await graph.upsert_node(GraphNode(id=cond["id"], type="Condition", properties=cond))
    print(f"  ✓ Seeded {len(CONDITIONS)} conditions")

    # Seed Procedures
    for proc in PROCEDURES:
        await graph.upsert_node(GraphNode(id=proc["id"], type="Procedure", properties=proc))
    print(f"  ✓ Seeded {len(PROCEDURES)} procedures")

    # Seed Policies
    for policy in POLICIES:
        await graph.upsert_node(GraphNode(id=policy["id"], type="Policy", properties=policy))
    print(f"  ✓ Seeded {len(POLICIES)} policies")

    # Seed Requirements
    for req in REQUIREMENTS:
        await graph.upsert_node(GraphNode(id=req["id"], type="Requirement", properties=req))

    # Create condition → procedure relationships
    await graph.upsert_relationship(GraphRelationship(
        source_id="cond_knee_oa", target_id="proc_27447",
        type="REQUIRES_PROCEDURE", properties={"indication": "Severe OA unresponsive to conservative care"},
    ))
    await graph.upsert_relationship(GraphRelationship(
        source_id="cond_af", target_id="proc_93306",
        type="REQUIRES_PROCEDURE", properties={"indication": "Assess cardiac structure and function"},
    ))

    # Create procedure → policy relationships
    await graph.upsert_relationship(GraphRelationship(
        source_id="proc_27447", target_id="cms_knee_tka",
        type="GOVERNED_BY", properties={"effective": "2024-01-01"},
    ))

    # Create policy → requirement relationships
    await graph.upsert_relationship(GraphRelationship(
        source_id="cms_knee_tka", target_id="req_tka_criteria",
        type="HAS_REQUIREMENT", properties={},
    ))
    await graph.upsert_relationship(GraphRelationship(
        source_id="cms_knee_tka", target_id="req_tka_xray",
        type="HAS_REQUIREMENT", properties={},
    ))
    await graph.upsert_relationship(GraphRelationship(
        source_id="cms_knee_tka", target_id="req_tka_pt",
        type="HAS_REQUIREMENT", properties={},
    ))

    print(f"  ✓ Seeded {len(REQUIREMENTS)} requirements and all relationships")
    print("\nKnowledge graph seeded successfully!")

    await graph.close()


if __name__ == "__main__":
    asyncio.run(seed_graph())
