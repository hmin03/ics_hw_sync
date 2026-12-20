"""Embedding-based novelty check for the LLM fallback.

Each feed builds up a set of example homework texts that the rule-based parser handled
cleanly (heuristic score 0, or the LLM agreed with the rules). A new homework text whose
embedding isn't close to any of that feed's examples is "novel": the teacher wrote it
in a way the rules haven't proven they can handle, so it's sent to the LLM. This adapts
to each teacher's style instead of relying only on fixed trigger words.
"""

from __future__ import annotations

import hashlib
import logging
import math
import struct
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import EmbeddingConfig, LLMConfig

logger = logging.getLogger(__name__)


class EmbeddingUnavailableError(RuntimeError):
    """Raised when the embedding backend can't be reached or rejects the request."""


class EmbedBackend(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def close(self) -> None: ...


class OllamaEmbedClient:
    """Minimal client for Ollama's /api/embed endpoint."""

    def __init__(
        self,
        llm_config: LLMConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = llm_config.embeddings
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=llm_config.base_url,
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=5.0),
        )
        self._keep_alive = llm_config.keep_alive

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = self._client.post(
                "/api/embed",
                json={
                    "model": self.config.model,
                    "input": [self.config.prefix + t for t in texts],
                    "keep_alive": self._keep_alive,
                    "truncate": True,
                },
            )
        except httpx.HTTPError as exc:
            raise EmbeddingUnavailableError(f"Ollama embed request failed: {exc}") from exc
        if resp.status_code == 404:
            raise EmbeddingUnavailableError(
                f"Embedding model {self.config.model!r} not found. "
                f"Pull it with: ollama pull {self.config.model}"
            )
        if resp.status_code >= 400:
            raise EmbeddingUnavailableError(
                f"Ollama embed returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        try:
            vectors = resp.json()["embeddings"]
            if len(vectors) != len(texts):
                raise ValueError("wrong number of embeddings")
            return [[float(x) for x in v] for v in vectors]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingUnavailableError(
                f"Unexpected Ollama embed response: {resp.text[:300]}"
            ) from exc


class EmbeddingStore(Protocol):
    def get_embedding(self, model: str, text_hash: str) -> bytes | None: ...

    def set_embedding(self, model: str, text_hash: str, vector: bytes) -> None: ...

    def add_clean_example(
        self, feed_id: str, model: str, text_hash: str, max_examples: int
    ) -> None: ...

    def get_clean_example_vectors(self, feed_id: str, model: str) -> list[bytes]: ...


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _dot(a: list[float], b: list[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=False))


@dataclass(frozen=True)
class NoveltyResult:
    similarity: float | None   # best cosine similarity to a clean example; None if not checked
    examples: int              # number of clean examples the feed has
    is_novel: bool


class NoveltyChecker:
    """Embeds homework text and compares it with each feed's cleanly parsed examples."""

    def __init__(
        self,
        config: EmbeddingConfig,
        store: EmbeddingStore | None,
        backend: EmbedBackend,
        *,
        owns_backend: bool = False,
    ) -> None:
        self.config = config
        self.store = store
        self.backend = backend
        self._owns_backend = owns_backend
        self._memory: dict[str, list[float]] = {}
        self._memory_examples: dict[str, list[str]] = {}
        self.begin_cycle()

    def close(self) -> None:
        if self._owns_backend:
            self.backend.close()

    def begin_cycle(self) -> None:
        self._unavailable_reason: str | None = None

    # -- embeddings with cache ---------------------------------------------

    def _vector(self, text: str) -> list[float] | None:
        key = text_hash(text)
        if key in self._memory:
            return self._memory[key]
        if self.store is not None:
            blob = self.store.get_embedding(self.config.model, key)
            if blob is not None:
                vec = unpack_vector(blob)
                self._memory[key] = vec
                return vec
        if self._unavailable_reason is not None:
            return None
        try:
            vec = _normalize(self.backend.embed([text])[0])
        except EmbeddingUnavailableError as exc:
            self._unavailable_reason = str(exc)
            logger.warning(
                "Embeddings unavailable, using heuristic ambiguity checks only this sync: %s",
                exc,
            )
            return None
        self._memory[key] = vec
        if self.store is not None:
            self.store.set_embedding(self.config.model, key, pack_vector(vec))
        return vec

    def _example_vectors(self, feed_id: str) -> list[list[float]]:
        if self.store is not None:
            return [
                unpack_vector(b)
                for b in self.store.get_clean_example_vectors(feed_id, self.config.model)
            ]
        return [self._memory[k] for k in self._memory_examples.get(feed_id, [])]

    # -- public API ----------------------------------------------------------

    def check(self, feed_id: str, text: str) -> NoveltyResult:
        """Compare text with the feed's clean examples. Never novel until enough examples exist."""
        examples = self._example_vectors(feed_id)
        if len(examples) < self.config.min_examples:
            return NoveltyResult(similarity=None, examples=len(examples), is_novel=False)
        vec = self._vector(text)
        if vec is None:
            return NoveltyResult(similarity=None, examples=len(examples), is_novel=False)
        best = max(_dot(vec, ex) for ex in examples)
        return NoveltyResult(
            similarity=best,
            examples=len(examples),
            is_novel=best < self.config.novelty_threshold,
        )

    def remember_clean(self, feed_id: str, text: str) -> None:
        """Record text the rules handled cleanly as an example of this feed's style."""
        vec = self._vector(text)
        if vec is None:
            return
        key = text_hash(text)
        if self.store is not None:
            self.store.add_clean_example(
                feed_id, self.config.model, key, self.config.max_examples_per_feed
            )
        else:
            keys = self._memory_examples.setdefault(feed_id, [])
            if key not in keys:
                keys.append(key)
                del keys[: max(0, len(keys) - self.config.max_examples_per_feed)]
