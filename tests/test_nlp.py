"""Tests for spaCy NLP deliverable splitting and relative due-date resolution."""

from datetime import date

import pytest

from ics_hw_sync.config import ExtractionConfig, NLPConfig
from ics_hw_sync.nlp import Deliverable, SpacyNLPExtractor
from ics_hw_sync.parser import parse_ics_homework


@pytest.fixture(scope="module")
def extractor() -> SpacyNLPExtractor:
    return SpacyNLPExtractor(NLPConfig(enabled=True), ExtractionConfig())


def test_splits_compound_math_homework_with_distinct_due_dates(extractor: SpacyNLPExtractor) -> None:
    res = extractor.split_deliverables(
        items=["Amplify Practice 7.3.09 online due Wednesday, Math Readiness due Friday"],
        event_date=date(2026, 12, 1),  # Tuesday
    )
    assert res == [
        Deliverable(title="Amplify Practice 7.3.09 online due Wednesday", due_date=date(2026, 12, 2)),
        Deliverable(title="Math Readiness due Friday", due_date=date(2026, 12, 4)),
    ]


def test_does_not_split_inside_date_entity(extractor: SpacyNLPExtractor) -> None:
    res = extractor.split_deliverables(
        items=["Continue studying for date quiz on Friday, September 24th."],
        event_date=date(2026, 9, 21),
    )
    assert [d.title for d in res] == ["Continue studying for date quiz on Friday, September 24th."]


def test_splits_independent_verb_clauses_but_keeps_shared_object_verbs(
    extractor: SpacyNLPExtractor,
) -> None:
    split_res = extractor.split_deliverables(
        items=["Read Chapter 4 and complete the study guide"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in split_res] == ["Read Chapter 4", "Complete the study guide"]

    kept_res = extractor.split_deliverables(
        items=["Read and annotate Chapter 4"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in kept_res] == ["Read and annotate Chapter 4"]


def test_does_not_split_prepositional_object_conjunction(extractor: SpacyNLPExtractor) -> None:
    res = extractor.split_deliverables(
        items=["Study for the quiz on the Columbian Exchange and the Slave Trade"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in res] == [
        "Study for the quiz on the Columbian Exchange and the Slave Trade"
    ]


def test_splits_multi_sentence_and_three_item_series(extractor: SpacyNLPExtractor) -> None:
    multi_sent = extractor.split_deliverables(
        items=["Finish worksheet 4.2. Study for quiz tomorrow."],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in multi_sent] == [
        "Finish worksheet 4.2.",
        "Study for quiz tomorrow.",
    ]

    series = extractor.split_deliverables(
        items=["Complete IXL 7.3, finish lab report, and charge Chromebook"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in series] == [
        "Complete IXL 7.3",
        "Finish lab report",
        "Charge Chromebook",
    ]


def test_splits_top_level_noun_deliverables_and_semicolons(extractor: SpacyNLPExtractor) -> None:
    nouns = extractor.split_deliverables(
        items=["Worksheet 4 and Study Guide"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in nouns] == ["Worksheet 4", "Study Guide"]

    semi = extractor.split_deliverables(
        items=["Read Chapter 5; complete study guide"],
        event_date=date(2026, 12, 1),
    )
    assert [d.title for d in semi] == ["Read Chapter 5", "Complete study guide"]


def test_parser_creates_separate_tasks_from_spacy_deliverables(
    extractor: SpacyNLPExtractor,
) -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "X-WR-CALNAME:Selzer Math 7Accel\r\n"
        "X-WR-TIMEZONE:America/Chicago\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:math-compound@example.com\r\n"
        "DTSTART;VALUE=DATE:20261201\r\n"
        "SUMMARY:Lesson 9\r\n"
        "DESCRIPTION:Homework: Amplify Practice 7.3.09 online due Wednesday, Math Readiness due Friday\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    ).encode("utf-8")

    parsed = parse_ics_homework(
        ics,
        feed_id="math",
        fallback_feed_name="Math",
        window_start=date(2026, 12, 1),
        window_end=date(2026, 12, 31),
        default_timezone="America/Chicago",
        default_due_hour=20,
        extraction_config=ExtractionConfig(),
        nlp_extractor=extractor,
    )

    assert len(parsed.items) == 2
    assert parsed.items[0].title == "Amplify Practice 7.3.09 online due Wednesday"
    assert parsed.items[0].item_index == 0
    # Stated due Wed Dec 2 -> prior day Tue Dec 1 at 20:00 CST (UTC-6) = Dec 2 02:00:00Z
    assert parsed.items[0].due_date_utc == "2026-12-02T02:00:00Z"
    assert parsed.items[1].title == "Math Readiness due Friday"
    assert parsed.items[1].item_index == 1
    # Stated due Fri Dec 4 -> prior day Thu Dec 3 at 20:00 CST (UTC-6) = Dec 4 02:00:00Z
    assert parsed.items[1].due_date_utc == "2026-12-04T02:00:00Z"
