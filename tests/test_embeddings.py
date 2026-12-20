"""Tests for the embedding-based novelty check."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest

from ics_hw_sync.ambiguity import RuleItem
from ics_hw_sync.config import EmbeddingConfig, ExtractionConfig, LLMConfig
from ics_hw_sync.embeddings import (
    EmbeddingUnavailableError,
    NoveltyChecker,
    OllamaEmbedClient,
    pack_vector,
    unpack_vector,
)
from ics_hw_sync.llm import LLMExtractor
from ics_hw_sync.state import StateStore

TUESDAY = date(2026, 12, 1)


class FakeEmbedder:
    """Maps text to a vector by keyword so similarity is predictable."""

    AXES = ("read", "worksheet", "ixl", "lab")

    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingUnavailableError("down")
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            vec = [1.0 if axis in low else 0.0 for axis in self.AXES]
            vec.append(0.1)  # never all-zero
            out.append(vec)
        return out

    def close(self) -> None:
        pass


class FakeChat:
    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.calls += 1
        return json.dumps(self.answers.pop(0))

    def close(self) -> None:
        pass


def _cfg(**kw: Any) -> EmbeddingConfig:
    base = {"enabled": True, "min_examples": 2, "novelty_threshold": 0.8}
    base.update(kw)
    return EmbeddingConfig(**base)


def test_vector_pack_roundtrip() -> None:
    vec = [0.25, -1.5, 3.0]
    assert unpack_vector(pack_vector(vec)) == vec


@pytest.mark.parametrize("use_store", [True, False])
def test_not_novel_until_enough_examples_then_flags_unfamiliar_text(use_store: bool) -> None:
    embedder = FakeEmbedder()
    with StateStore(":memory:") as state:
        checker = NoveltyChecker(_cfg(), state if use_store else None, embedder)
        assert not checker.check("math", "Lab report").is_novel  # no examples yet
        checker.remember_clean("math", "Read chapter 4")
        checker.remember_clean("math", "Read chapter 5")

        familiar = checker.check("math", "Read chapter 6")
        assert not familiar.is_novel and familiar.similarity > 0.99

        novel = checker.check("math", "Lab report")
        assert novel.is_novel and novel.similarity < 0.8

        # Examples are per feed.
        assert not checker.check("ela", "Lab report").is_novel


def test_embeddings_are_cached_in_state() -> None:
    embedder = FakeEmbedder()
    with StateStore(":memory:") as state:
        NoveltyChecker(_cfg(), state, embedder).remember_clean("math", "Read chapter 4")
        NoveltyChecker(_cfg(), state, embedder).remember_clean("math", "Read chapter 4")
        assert embedder.calls == 1
        assert len(state.get_clean_example_vectors("math", "nomic-embed-text")) == 1


def test_examples_are_capped_per_feed() -> None:
    with StateStore(":memory:") as state:
        checker = NoveltyChecker(_cfg(max_examples_per_feed=2), state, FakeEmbedder())
        for text in ("Read 1", "Worksheet 2", "IXL 3"):
            checker.remember_clean("math", text)
        assert len(state.get_clean_example_vectors("math", "nomic-embed-text")) == 2


def test_embedding_outage_disables_novelty_for_the_cycle() -> None:
    embedder = FakeEmbedder()
    checker = NoveltyChecker(_cfg(), None, embedder)
    checker.remember_clean("math", "Read 1")
    checker.remember_clean("math", "Read 2")
    embedder.fail = True
    res = checker.check("math", "Lab report")
    assert not res.is_novel and res.similarity is None
    embedder.fail = False
    assert checker.check("math", "Lab report").similarity is None  # still off this cycle
    checker.begin_cycle()
    assert checker.check("math", "Lab report").is_novel


def _extractor(chat: FakeChat, embedder: FakeEmbedder, state: StateStore) -> LLMExtractor:
    cfg = LLMConfig(enabled=True, embeddings=_cfg())
    return LLMExtractor(
        cfg,
        ExtractionConfig(),
        cache=state,
        backend=chat,
        novelty=NoveltyChecker(cfg.embeddings, state, embedder),
    )


def _refine(ex: LLMExtractor, *titles: str) -> list[RuleItem] | None:
    return ex.refine(
        description="HW:\n" + "\n".join(f"- {t}" for t in titles),
        summary="Math",
        event_date=TUESDAY,
        rule_items=[RuleItem(t) for t in titles],
        feed_id="math",
    )


def test_novel_homework_goes_to_llm_and_clean_homework_is_learned() -> None:
    chat = FakeChat({"assignments": [{"title": "Lab report", "due": "Friday"}]})
    with StateStore(":memory:") as state:
        ex = _extractor(chat, FakeEmbedder(), state)
        # Clean entries build up examples without calling the LLM.
        assert _refine(ex, "Read chapter 4") is None
        assert _refine(ex, "Read chapter 5") is None
        assert chat.calls == 0
        # Unfamiliar but heuristically clean text is now sent to the LLM.
        assert _refine(ex, "Lab report") == [RuleItem("Lab report", date(2026, 12, 4))]
        assert chat.calls == 1


def test_llm_agreeing_with_rules_teaches_the_style() -> None:
    chat = FakeChat({"assignments": [{"title": "Lab report", "due": ""}]})
    with StateStore(":memory:") as state:
        ex = _extractor(chat, FakeEmbedder(), state)
        _refine(ex, "Read chapter 4")
        _refine(ex, "Read chapter 5")
        assert _refine(ex, "Lab report") == [RuleItem("Lab report")]
        # Same style again: now familiar, so no second LLM call even for new wording.
        assert _refine(ex, "Lab write-up") is None
        assert chat.calls == 1


def test_ollama_embed_request_and_errors() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    cfg = LLMConfig(enabled=True, embeddings=_cfg())
    client = OllamaEmbedClient(
        cfg, http_client=httpx.Client(base_url=cfg.base_url, transport=httpx.MockTransport(handler))
    )
    assert client.embed(["Read ch 4"]) == [[0.1, 0.2]]
    assert seen[0]["model"] == "nomic-embed-text"
    assert seen[0]["input"] == ["clustering: Read ch 4"]

    missing = OllamaEmbedClient(
        cfg,
        http_client=httpx.Client(
            base_url=cfg.base_url,
            transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})),
        ),
    )
    with pytest.raises(EmbeddingUnavailableError, match="ollama pull nomic-embed-text"):
        missing.embed(["x"])
