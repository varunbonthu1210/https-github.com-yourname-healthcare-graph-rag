"""Tests for token optimization pipeline."""
import pytest

from src.optimization.token_optimizer import TokenOptimizer


@pytest.fixture
def optimizer():
    return TokenOptimizer(max_tokens=8000)


def test_estimate_tokens_basic(optimizer):
    text = "Hello world"  # 11 chars → ~2-3 tokens
    tokens = optimizer.estimate_tokens(text)
    assert tokens >= 1


def test_estimate_tokens_scales_with_length(optimizer):
    short = "Hello"
    long = "Hello " * 100
    assert optimizer.estimate_tokens(long) > optimizer.estimate_tokens(short)


def test_truncate_to_budget_short_text(optimizer):
    text = "Short text"
    result = optimizer.truncate_to_budget(text, 1000)
    assert result == text


def test_truncate_to_budget_long_text(optimizer):
    text = "word " * 10000  # Very long text
    result = optimizer.truncate_to_budget(text, 100)
    assert len(result) < len(text)
    assert "truncated" in result.lower()


def test_compress_graph_context_empty(optimizer):
    result = optimizer.compress_graph_context([])
    assert "No graph context" in result


def test_compress_graph_context_with_paths(optimizer):
    paths = [
        {"nodes": [{"id": "warfarin"}, {"id": "aspirin"}],
         "rels": [{"type": "INTERACTS_WITH"}], "hops": 1},
        {"nodes": [{"id": "warfarin"}, {"id": "amiodarone"}],
         "rels": [{"type": "CONTRAINDICATED_WITH"}], "hops": 1},
    ]
    result = optimizer.compress_graph_context(paths, budget_tokens=500)
    assert "Graph Evidence" in result
    assert len(result) > 0


def test_compress_graph_context_budget_respected(optimizer):
    # Create many paths that would exceed budget
    paths = [
        {"nodes": [{"id": f"drug_{i}"}], "rels": [], "hops": 1}
        for i in range(100)
    ]
    result = optimizer.compress_graph_context(paths, budget_tokens=200)
    estimated_tokens = optimizer.estimate_tokens(result)
    assert estimated_tokens <= 300  # Allow some buffer


def test_build_optimized_prompt(optimizer):
    result = optimizer.build_optimized_prompt(
        query="What is the interaction between warfarin and aspirin?",
        graph_context="Drug: Warfarin → INTERACTS_WITH → Drug: Aspirin",
        system_prompt="You are a clinical decision support AI.",
        budget_tokens=4000,
    )
    assert "system" in result
    assert "query" in result
    assert "context" in result
    assert result["estimated_tokens"] > 0
    assert result["estimated_tokens"] <= 4500  # Allow some buffer
