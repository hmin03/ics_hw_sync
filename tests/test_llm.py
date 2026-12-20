"""Tests for ambiguity scoring and the local LLM (Ollama) fallback."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest

from ics_hw_sync.ambiguity import RuleItem, score_ambiguity
from ics_hw_sync.config import AppConfig, ExtractionConfig, LLMConfig
from ics_hw_sync.llm import (
    RESPONSE_SCHEMA,
    LLMExtractor,
    LLMUnavailableError,
    OllamaClient,
)
from ics_hw_sync.parser import parse_ics_homework
from ics_hw_sync.state import StateStore

TUESDAY = date(2026, 12, 1)


class FakeBackend:
    def __init__(self, answers: list[Any] | None = None) -> None:
        self.answers = list(answers or [])
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.calls.append((system, user))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)

    def close(self) -> None:
        pass


def _answer(*pairs: tuple[str, str]) -> dict[str, Any]:
    return {"assignments": [{"title": t, "due": d} for t, d in pairs]}


def _extractor(backend: FakeBackend, cache: StateStore | None = None, **cfg: Any) -> LLMExtractor:
    return LLMExtractor(
        LLMConfig(enabled=True, **cfg), ExtractionConfig(), cache=cache, backend=backend
    )


# --- ambiguity scoring ------------------------------------------------------


def test_clean_bullets_are_not_ambiguous() -> None:
    report = score_ambiguity(
        "Homework:\n- Read\n- Charge Chromebook",
        [RuleItem("Read"), RuleItem("Charge Chromebook")],
        TUESDAY,
        LLMConfig(),
    )
    assert report.score == 0
    assert not report.is_ambiguous(2)


def test_trigger_words_flag_description() -> None:
    report = score_ambiguity(
        "HW: Finish the worksheet or read pages 40-45 unless you finished in class",
        [RuleItem("Finish the worksheet or read pages 40-45 unless you finished in class")],
        TUESDAY,
        LLMConfig(),
    )
    assert report.is_ambiguous(2)
    assert any("or" in r and "unless" in r for r in report.reasons)


def test_due_without_readable_date_flags_description() -> None:
    report = score_ambiguity(
        "HW: Essay due next week", [RuleItem("Essay due next week")], TUESDAY, LLMConfig()
    )
    assert report.is_ambiguous(2)
    assert any(r.startswith("date trouble") for r in report.reasons)


def test_several_dates_in_one_item_flags_description() -> None:
    report = score_ambiguity(
        "HW: Quiz moved from Wednesday to Friday",
        [RuleItem("Quiz moved from Wednesday to Friday")],
        TUESDAY,
        LLMConfig(),
    )
    assert any("several dates" in r for r in report.reasons)


def test_zero_items_with_homework_hint_is_flagged_but_explicit_none_is_not() -> None:
    cfg = LLMConfig()
    flagged = score_ambiguity("Lab write-up is due Thursday.", [], TUESDAY, cfg)
    assert flagged.is_ambiguous(2)
    for text in ("HW: No homework", "Homework: none", "Students took a test. No homework."):
        assert score_ambiguity(text, [], TUESDAY, cfg).score == 0, text
    assert score_ambiguity("We did a lab in class.", [], TUESDAY, cfg).score == 0


def test_long_multi_sentence_item_is_flagged() -> None:
    long_item = (
        "Read the article about volcanoes that we started in class today. "
        "Then write a paragraph explaining how magma reaches the surface and why some "
        "eruptions are more explosive than others, using two pieces of evidence."
    )
    report = score_ambiguity(long_item, [RuleItem(long_item)], TUESDAY, LLMConfig())
    assert report.is_ambiguous(2)


# --- LLMExtractor -------------------------------------------------------------

AMBIGUOUS = "HW: Amplify 7.3 due Wednesday or Math Readiness due Friday, optional IXL"
AMBIGUOUS_RULES = [RuleItem(AMBIGUOUS.removeprefix("HW: "))]


def test_clean_description_never_calls_llm() -> None:
    backend = FakeBackend()
    ex = _extractor(backend)
    res = ex.refine(
        description="HW: Read chapter 4",
        summary="ELA",
        event_date=TUESDAY,
        rule_items=[RuleItem("Read chapter 4")],
    )
    assert res is None
    assert backend.calls == []


def test_ambiguous_description_uses_llm_items_and_resolves_due_words() -> None:
    backend = FakeBackend(
        [_answer(("Amplify 7.3 or Math Readiness", "Wednesday"), ("IXL (optional)", ""))]
    )
    ex = _extractor(backend)
    res = ex.refine(
        description=AMBIGUOUS, summary="Math", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
    )
    assert res == [
        RuleItem("Amplify 7.3 or Math Readiness", date(2026, 12, 2)),
        RuleItem("IXL (optional)", None),
    ]
    system, user = backend.calls[0]
    assert "homework" in system.lower()
    assert AMBIGUOUS in user and "Math" in user


def test_results_are_cached_by_description() -> None:
    backend = FakeBackend([_answer(("Amplify 7.3", "12/3"))])
    with StateStore(":memory:") as state:
        ex = _extractor(backend, cache=state)
        first = ex.refine(
            description=AMBIGUOUS, summary="Math", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
        )
        ex.begin_cycle()
        second = ex.refine(
            description=AMBIGUOUS, summary="Math", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
        )
    assert first == second == [RuleItem("Amplify 7.3", date(2026, 12, 3))]
    assert len(backend.calls) == 1


def test_cache_key_changes_with_model_and_text() -> None:
    ex = _extractor(FakeBackend())
    other_model = LLMExtractor(
        LLMConfig(model="qwen3.5:4b"), ExtractionConfig(), backend=FakeBackend()
    )
    base = ex.cache_key("HW: a", "Math")
    assert base == ex.cache_key("HW: a", "Math")
    assert base != ex.cache_key("HW: b", "Math")
    assert base != other_model.cache_key("HW: a", "Math")


def test_unavailable_backend_falls_back_and_stops_trying_for_the_cycle() -> None:
    backend = FakeBackend([LLMUnavailableError("connection refused"), _answer(("X", ""))])
    ex = _extractor(backend)
    for _ in range(3):
        assert (
            ex.refine(
                description=AMBIGUOUS, summary="M", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
            )
            is None
        )
    assert len(backend.calls) == 1
    assert ex.fallbacks == 3

    ex.begin_cycle()
    assert ex.refine(
        description=AMBIGUOUS, summary="M", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
    ) == [RuleItem("X")]


def test_call_budget_limits_uncached_calls() -> None:
    backend = FakeBackend([_answer(("A", "")), _answer(("B", ""))])
    ex = _extractor(backend, max_calls_per_sync=1)
    assert ex.refine(
        description=AMBIGUOUS, summary="M", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
    ) == [RuleItem("A")]
    assert (
        ex.refine(
            description=AMBIGUOUS + " or not",
            summary="M",
            event_date=TUESDAY,
            rule_items=AMBIGUOUS_RULES,
        )
        is None
    )
    assert len(backend.calls) == 1


def test_invalid_json_falls_back_and_is_not_cached() -> None:
    backend = FakeBackend(["not json", '{"assignments": "nope"}'])
    with StateStore(":memory:") as state:
        ex = _extractor(backend, cache=state)
        for _ in range(2):
            assert (
                ex.refine(
                    description=AMBIGUOUS,
                    summary="M",
                    event_date=TUESDAY,
                    rule_items=AMBIGUOUS_RULES,
                )
                is None
            )
        assert state.get_llm_cache(ex.cache_key(AMBIGUOUS, "M")) is None
    assert len(backend.calls) == 2


def test_empty_answer_only_trusted_when_text_says_cancelled() -> None:
    ex = _extractor(FakeBackend([_answer(), _answer()]))
    assert (
        ex.refine(
            description=AMBIGUOUS, summary="M", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
        )
        is None
    )
    cancelled = "HW: Worksheet 9 or reading is cancelled because of the assembly"
    assert (
        ex.refine(
            description=cancelled,
            summary="M",
            event_date=TUESDAY,
            rule_items=[RuleItem(cancelled.removeprefix("HW: "))],
        )
        == []
    )


def test_titles_are_cleaned_deduped_and_ignore_patterns_applied() -> None:
    ex = _extractor(
        FakeBackend([_answer(("  Read   ch 4 ", ""), ("read ch 4", ""), ("No homework", ""))])
    )
    res = ex.refine(
        description=AMBIGUOUS, summary="M", event_date=TUESDAY, rule_items=AMBIGUOUS_RULES
    )
    assert res == [RuleItem("Read ch 4")]


# --- OllamaClient -------------------------------------------------------------


def _ollama(handler, **cfg: Any) -> OllamaClient:
    config = LLMConfig(enabled=True, **cfg)
    http = httpx.Client(base_url=config.base_url, transport=httpx.MockTransport(handler))
    return OllamaClient(config, http_client=http)


def test_ollama_request_uses_schema_temperature_zero_and_no_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"assignments": []}'}})

    client = _ollama(handler, num_thread=6, model="qwen3.5:2b")
    assert client.chat_json("sys", "user", RESPONSE_SCHEMA) == '{"assignments": []}'
    body = seen[0]
    assert body["model"] == "qwen3.5:2b"
    assert body["format"] == RESPONSE_SCHEMA
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["temperature"] == 0
    assert body["options"]["num_thread"] == 6
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_ollama_retries_without_think_when_rejected() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support think"})
        return httpx.Response(200, json={"message": {"content": "{}"}})

    client = _ollama(handler)
    assert client.chat_json("s", "u", RESPONSE_SCHEMA) == "{}"
    client.chat_json("s", "u", RESPONSE_SCHEMA)
    assert ["think" in b for b in bodies] == [True, False, False]


def test_ollama_missing_model_and_connection_errors_raise_unavailable() -> None:
    client = _ollama(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMUnavailableError, match="ollama pull"):
        client.chat_json("s", "u", RESPONSE_SCHEMA)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError):
        _ollama(refuse).chat_json("s", "u", RESPONSE_SCHEMA)


# --- parser and sync integration ----------------------------------------------


def _ics(desc: str) -> bytes:
    return (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nX-WR-CALNAME:Math\r\n"
        "X-WR-TIMEZONE:America/Chicago\r\n"
        "BEGIN:VEVENT\r\nUID:ev-1\r\nDTSTART;VALUE=DATE:20261201\r\n"
        f"SUMMARY:Math 7\r\nDESCRIPTION:{desc}\r\nEND:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    ).encode("utf-8")


def _parse(desc: str, llm: LLMExtractor | None):
    return parse_ics_homework(
        _ics(desc),
        feed_id="math",
        fallback_feed_name="Math",
        window_start=date(2026, 12, 1),
        window_end=date(2026, 12, 31),
        default_timezone="America/Chicago",
        default_due_hour=18,
        extraction_config=ExtractionConfig(),
        llm_extractor=llm,
    )


def test_parser_uses_llm_items_with_due_date_offset() -> None:
    backend = FakeBackend([_answer(("Amplify 7.3 or Math Readiness", "Friday"))])
    parsed = _parse("HW: Amplify 7.3 or Math Readiness\\, due Friday unless noted", _extractor(backend))
    assert [(i.title, i.due_date_utc) for i in parsed.items] == [
        # Friday Dec 4, shifted one day earlier by the default offset, 18:00 CST
        ("Amplify 7.3 or Math Readiness", "2026-12-04T00:00:00Z"),
    ]


def test_parser_finds_homework_rules_missed() -> None:
    backend = FakeBackend([_answer(("Lab write-up", "Thursday"))])
    parsed = _parse("We finished the lab. Lab write-up is due Thursday.", _extractor(backend))
    assert [i.title for i in parsed.items] == ["Lab write-up"]


def test_parser_keeps_rule_result_when_llm_is_down() -> None:
    backend = FakeBackend([LLMUnavailableError("down")])
    parsed = _parse("HW: Worksheet A or B", _extractor(backend))
    assert [i.title for i in parsed.items] == ["Worksheet A or B"]


def test_llm_config_defaults_and_validation() -> None:
    cfg = LLMConfig()
    assert cfg.enabled is False
    assert cfg.model == "qwen3.5:2b"
    assert LLMConfig(base_url="http://ollama:11434/").base_url == "http://ollama:11434"
    with pytest.raises(ValueError):
        LLMConfig(base_url="ollama:11434")


def test_sync_retries_feed_after_llm_outage() -> None:
    from test_sync import CachingFetcher, _window_harness

    with StateStore(":memory:") as state:
        server, fetcher, engine = _window_harness(
            state,
            [("ev-1", "20261202", "Class", "HW: Worksheet A or B")],
            fetcher_cls=CachingFetcher,
        )
        backend = FakeBackend([LLMUnavailableError("down"), _answer(("Worksheet A or B (pick one)", ""))])
        engine.llm_extractor = LLMExtractor(
            LLMConfig(enabled=True), ExtractionConfig(), cache=state, backend=backend
        )
        assert engine.run_once(today_override=date(2026, 12, 1)).errors == []
        assert {t["title"] for t in server.tasks.values()} == {"Worksheet A or B"}
        assert state.get_feed_cache("science") is None

        # Feed unchanged, but it's re-read because the LLM was down last time.
        assert engine.run_once(today_override=date(2026, 12, 1)).errors == []
        assert fetcher.full_fetches == 2
        active = [t["title"] for t in server.tasks.values() if not t["title"].startswith("[")]
        assert "Worksheet A or B (pick one)" in active
        assert state.get_feed_cache("science") is not None
