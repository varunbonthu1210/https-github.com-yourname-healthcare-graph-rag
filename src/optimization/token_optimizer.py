"""Token optimization pipeline — context compression and budget management."""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

MAX_CONTEXT_TOKENS = 8000
CHARS_PER_TOKEN_ESTIMATE = 4


class TokenOptimizer:
    """
    Optimizes LLM context to stay within token budgets.
    Strategies: truncation, summarization hooks, deduplication, priority scoring.
    """

    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS):
        self._max_tokens = max_tokens

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // CHARS_PER_TOKEN_ESTIMATE)

    def truncate_to_budget(self, text: str, budget_tokens: int) -> str:
        budget_chars = budget_tokens * CHARS_PER_TOKEN_ESTIMATE
        if len(text) <= budget_chars:
            return text
        return text[:budget_chars] + "\n[... context truncated for token budget ...]"

    def compress_graph_context(
        self,
        graph_paths: list[dict],
        budget_tokens: int = 3000,
        priority_keywords: list[str] | None = None,
    ) -> str:
        """
        Compress graph traversal results to fit token budget.
        Prioritizes paths with higher hop counts and clinical relevance keywords.
        """
        if not graph_paths:
            return "No graph context available."

        # Score each path
        scored = []
        keywords = set(k.lower() for k in (priority_keywords or []))
        for path in graph_paths:
            path_str = str(path)
            score = path.get("hops", 1)
            if keywords:
                keyword_hits = sum(1 for kw in keywords if kw in path_str.lower())
                score += keyword_hits * 2
            scored.append((score, path_str))

        scored.sort(key=lambda x: x[0], reverse=True)

        lines = ["Graph Evidence (top paths):"]
        used_tokens = self.estimate_tokens(lines[0])

        for score, path_str in scored:
            # Compress repetitive node property blobs
            compressed = self._compress_path_string(path_str)
            line_tokens = self.estimate_tokens(compressed)
            if used_tokens + line_tokens > budget_tokens:
                lines.append(f"[{len(scored) - len(lines) + 1} more paths truncated]")
                break
            lines.append(f"  - {compressed}")
            used_tokens += line_tokens

        return "\n".join(lines)

    def _compress_path_string(self, path_str: str) -> str:
        """Remove verbose Python dict syntax from graph path representation."""
        # Remove common boilerplate
        compressed = re.sub(r"'props': \{[^}]{0,200}\}", "[props]", path_str)
        compressed = re.sub(r"\s+", " ", compressed).strip()
        return compressed[:300]  # Hard cap per path

    def build_optimized_prompt(
        self,
        query: str,
        graph_context: str,
        system_prompt: str,
        conversation_history: list[str] | None = None,
        budget_tokens: int = MAX_CONTEXT_TOKENS,
    ) -> dict[str, str]:
        """
        Assemble a token-optimized prompt, distributing budget across components.
        Returns dict with system, context, and query strings.
        """
        # Reserve space
        query_tokens = self.estimate_tokens(query)
        system_tokens = self.estimate_tokens(system_prompt)
        history_budget = min(1000, budget_tokens // 10)
        context_budget = budget_tokens - query_tokens - system_tokens - history_budget - 200

        # Truncate graph context to budget
        compressed_context = self.truncate_to_budget(graph_context, max(500, context_budget))

        # Compress history
        history_str = ""
        if conversation_history:
            joined = "\n".join(conversation_history[-5:])  # Last 5 turns
            history_str = self.truncate_to_budget(joined, history_budget)

        total = (
            system_tokens
            + self.estimate_tokens(compressed_context)
            + self.estimate_tokens(history_str)
            + query_tokens
        )
        logger.debug(f"Optimized prompt: ~{total} tokens (budget={budget_tokens})")

        return {
            "system": system_prompt,
            "context": compressed_context,
            "history": history_str,
            "query": query,
            "estimated_tokens": total,
        }
