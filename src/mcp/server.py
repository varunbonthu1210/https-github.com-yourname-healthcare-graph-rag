"""
Model Context Protocol (MCP) server exposing clinical tools.
Implements the MCP specification for tool discovery and invocation.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequest,
    CallToolResult,
    ListToolsRequest,
    ListToolsResult,
    TextContent,
    Tool,
)

from ..healthcare import (
    BillingPolicyEngine,
    DrugInteractionChecker,
    HIPAAComplianceEngine,
    PriorAuthorizationEngine,
)

logger = logging.getLogger(__name__)


class ClinicalMCPServer:
    """
    MCP server exposing healthcare clinical tools to LLM agents.
    Tools: drug_interaction_check, billing_validate, prior_auth_check,
           phi_detect, icd10_lookup, cpt_lookup
    """

    TOOL_DEFINITIONS = [
        Tool(
            name="drug_interaction_check",
            description=(
                "Check drug-drug interactions for a list of medications. "
                "Returns interaction severity, mechanism, and clinical effects."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "medications": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of drug names to check",
                    },
                    "patient_age": {
                        "type": "integer",
                        "description": "Patient age in years (optional, for Beers criteria)",
                    },
                    "comorbidities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Patient comorbidities (e.g., chronic_kidney_disease)",
                    },
                },
                "required": ["medications"],
            },
        ),
        Tool(
            name="billing_validate",
            description=(
                "Validate ICD-10/CPT billing code pairs for a specific payer. "
                "Returns medical necessity status, errors, and bundling rules."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "icd10_code": {"type": "string", "description": "ICD-10 diagnosis code"},
                    "cpt_codes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "CPT procedure codes",
                    },
                    "payer": {
                        "type": "string",
                        "description": "Insurance payer (e.g., CMS, Aetna, BlueCross)",
                        "default": "CMS",
                    },
                },
                "required": ["icd10_code", "cpt_codes"],
            },
        ),
        Tool(
            name="prior_auth_check",
            description=(
                "Check prior authorization requirements for a procedure + diagnosis combination. "
                "Returns auth requirements, documentation needed, and step therapy rules."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "procedure_cpt": {"type": "string", "description": "CPT procedure code"},
                    "diagnosis_icd10": {"type": "string", "description": "ICD-10 diagnosis code"},
                    "payer": {"type": "string", "description": "Insurance payer"},
                },
                "required": ["procedure_cpt", "diagnosis_icd10", "payer"],
            },
        ),
        Tool(
            name="phi_detect",
            description="Detect and redact Protected Health Information (PHI) from text.",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to scan for PHI"},
                    "redact": {
                        "type": "boolean",
                        "description": "If true, return redacted text; if false, just report findings",
                        "default": True,
                    },
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="icd10_lookup",
            description="Look up ICD-10 code description and related conditions.",
            inputSchema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "ICD-10 code to look up"},
                },
                "required": ["code"],
            },
        ),
        Tool(
            name="cpt_lookup",
            description="Look up CPT procedure code description and RVU values.",
            inputSchema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "CPT code to look up"},
                },
                "required": ["code"],
            },
        ),
    ]

    def __init__(
        self,
        drug_checker: DrugInteractionChecker,
        billing_engine: BillingPolicyEngine,
        prior_auth_engine: PriorAuthorizationEngine,
        hipaa_engine: HIPAAComplianceEngine,
    ):
        self._drug_checker = drug_checker
        self._billing = billing_engine
        self._prior_auth = prior_auth_engine
        self._hipaa = hipaa_engine
        self._server = Server("healthcare-clinical-tools")
        self._register_handlers()

    def _register_handlers(self) -> None:
        @self._server.list_tools()
        async def list_tools(request: ListToolsRequest) -> ListToolsResult:
            return ListToolsResult(tools=self.TOOL_DEFINITIONS)

        @self._server.call_tool()
        async def call_tool(request: CallToolRequest) -> CallToolResult:
            tool_name = request.params.name
            args = request.params.arguments or {}

            try:
                result = await self._dispatch_tool(tool_name, args)
                return CallToolResult(
                    content=[TextContent(type="text", text=json.dumps(result, indent=2))]
                )
            except Exception as e:
                logger.error(f"MCP tool {tool_name} failed: {e}")
                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text=json.dumps({"error": str(e), "tool": tool_name}),
                        )
                    ],
                    isError=True,
                )

    async def _dispatch_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        if tool_name == "drug_interaction_check":
            patient_ctx = {}
            if "patient_age" in args:
                patient_ctx["age"] = args["patient_age"]
            if "comorbidities" in args:
                patient_ctx["comorbidities"] = args["comorbidities"]

            report = await self._drug_checker.check_interactions(
                drug_names=args["medications"],
                patient_context=patient_ctx or None,
            )
            return {
                "medications": report.medications,
                "risk_score": report.risk_score,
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
                "recommendations": report.recommendations,
            }

        elif tool_name == "billing_validate":
            results = await self._billing.validate_claim(
                icd10_code=args["icd10_code"],
                cpt_codes=args["cpt_codes"],
                payer=args.get("payer", "CMS"),
            )
            return {
                "validations": [
                    {
                        "cpt": r.cpt_code,
                        "valid": r.valid,
                        "errors": r.errors,
                        "warnings": r.warnings,
                        "bundling_rules": r.bundling_rules,
                        "modifier_requirements": r.modifier_requirements,
                    }
                    for r in results
                ]
            }

        elif tool_name == "prior_auth_check":
            decision = await self._prior_auth.check_authorization(
                procedure_cpt=args["procedure_cpt"],
                diagnosis_icd10=args["diagnosis_icd10"],
                payer=args["payer"],
            )
            return {
                "required": decision.required,
                "auto_approved": decision.auto_approved,
                "approval_criteria": decision.approval_criteria,
                "documentation_required": decision.documentation_required,
                "turnaround_days": decision.turnaround_days,
                "appeal_process": decision.appeal_process,
                "alternatives": decision.alternatives,
            }

        elif tool_name == "phi_detect":
            text = args["text"]
            if args.get("redact", True):
                redacted, redaction_map = self._hipaa.redact_phi(text)
                return {
                    "redacted_text": redacted,
                    "phi_found": redaction_map,
                    "phi_types": list(redaction_map.keys()),
                }
            else:
                phi = self._hipaa.detect_phi(text)
                return {"phi_found": phi, "phi_types": list(phi.keys())}

        elif tool_name == "icd10_lookup":
            description = await self._billing.get_icd10_description(args["code"])
            return {"code": args["code"], "description": description}

        elif tool_name == "cpt_lookup":
            description = await self._billing.get_cpt_description(args["code"])
            return {"code": args["code"], "description": description}

        else:
            raise ValueError(f"Unknown tool: {tool_name}")

    async def run_stdio(self) -> None:
        """Run MCP server over stdio transport (for Claude Desktop / CLI integration)."""
        async with stdio_server() as (read_stream, write_stream):
            await self._server.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name="healthcare-clinical-tools",
                    server_version="1.0.0",
                    capabilities=self._server.get_capabilities(
                        notification_options=None,
                        experimental_capabilities={},
                    ),
                ),
            )
