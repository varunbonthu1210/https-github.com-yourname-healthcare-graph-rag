"""Embedding pipeline with semantic caching for token optimization."""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import numpy as np
import redis.asyncio as aioredis
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CLINICAL_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
FALLBACK_MODEL = "all-MiniLM-L6-v2"


class EmbeddingPipeline:
    """Clinical-domain embedding pipeline with Redis semantic cache."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        model_name: str = FALLBACK_MODEL,
        similarity_threshold: float = 0.92,
    ):
        self._model_name = model_name
        self._similarity_threshold = similarity_threshold
        self._redis_url = redis_url
        self._model: SentenceTransformer | None = None
        self._redis: aioredis.Redis | None = None

    async def initialize(self) -> None:
        try:
            self._model = SentenceTransformer(CLINICAL_MODEL)
            logger.info(f"Loaded clinical embedding model: {CLINICAL_MODEL}")
        except Exception:
            self._model = SentenceTransformer(FALLBACK_MODEL)
            logger.warning(f"Fell back to: {FALLBACK_MODEL}")

        try:
            self._redis = aioredis.from_url(self._redis_url, decode_responses=False)
            await self._redis.ping()
            logger.info("Connected to Redis semantic cache")
        except Exception as e:
            logger.warning(f"Redis unavailable, running without cache: {e}")
            self._redis = None

    def embed(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, batch_size=32)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    async def get_cached_response(self, query: str) -> dict[str, Any] | None:
        """Check semantic cache for a similar previous query."""
        if not self._redis:
            return None

        query_embedding = self.embed(query)
        cache_key = "semantic_cache:embeddings"

        try:
            cached_entries = await self._redis.hgetall(cache_key)
            best_score = 0.0
            best_response = None

            for entry_key, entry_value in cached_entries.items():
                entry = json.loads(entry_value)
                cached_embedding = np.array(entry["embedding"])
                score = self.cosine_similarity(query_embedding, cached_embedding)
                if score > best_score:
                    best_score = score
                    best_response = entry

            if best_score >= self._similarity_threshold and best_response:
                logger.info(f"Semantic cache hit (similarity={best_score:.3f})")
                return best_response["response"]
        except Exception as e:
            logger.warning(f"Cache lookup error: {e}")

        return None

    async def cache_response(
        self, query: str, response: dict[str, Any], ttl_seconds: int = 3600
    ) -> None:
        """Store query+response in semantic cache."""
        if not self._redis:
            return

        query_embedding = self.embed(query)
        entry_key = hashlib.sha256(query.encode()).hexdigest()[:16]
        entry = {"embedding": query_embedding.tolist(), "response": response, "query": query}

        try:
            cache_key = "semantic_cache:embeddings"
            await self._redis.hset(cache_key, entry_key, json.dumps(entry))
            await self._redis.expire(cache_key, ttl_seconds)
        except Exception as e:
            logger.warning(f"Cache store error: {e}")

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
