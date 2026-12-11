"""Shared pytest fixtures."""
import os

import pytest

# Set test environment variables before any imports
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USERNAME", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "test_password")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("HIPAA_AUDIT_LOG_PATH", "/tmp/test_hipaa_audit.jsonl")
