"""Tests for ICS parsing and homework extraction using real feed patterns."""

from datetime import date

from ics_hw_sync.config import ExtractionConfig
from ics_hw_sync.parser import (
    extract_homework_items,
    normalize_description,
    parse_ics_homework,
)


def test_extract_hw_colon_and_no_homework() -> None:
    cfg = ExtractionConfig()
    desc_real = normalize_description(
        "Students finished their study guide and played a review kahoot.\n\n"
        "HW: Study for the quiz tomorrow"
    )
    assert extract_homework_items(desc_real, cfg) == ["Study for the quiz tomorrow"]

    desc_none = normalize_description(
        "Students read about the Salem Witch trials.\n\nHW: No homework"
    )
    assert extract_homework_items(desc_none, cfg) == []


def test_extract_multiline_bullets_stopping_at_reminders() -> None:
    cfg = ExtractionConfig()
    raw = (
        "BW: Read/ Update Chart\xa0\n"
        "2. Stems Review\xa0\n"
        "\xa0\n"
        "Homework:\xa0\n"
        "-Read\n"
        "-Charge Chromebook\n"
        "\n"
        "Reminders:\n"
        "-STAR May 7\n"
        "-Stems Test 19"
    )
    assert extract_homework_items(normalize_description(raw), cfg) == [
        "Read",
        "Charge Chromebook",
    ]


def test_extract_dash_delimiter_and_mid_sentence_no_homework() -> None:
    cfg = ExtractionConfig()
    assert extract_homework_items(
        normalize_description("In class - Lab.\n\nHomework - No homework."), cfg
    ) == []
    assert extract_homework_items(
        normalize_description("In class - Lab.\n\nHomework - Finish lab report"), cfg
    ) == ["Finish lab report"]
    assert extract_homework_items(
        normalize_description("Students took their final chemistry test today.\xa0 No homework."),
        cfg,
    ) == []


def test_extract_html_and_spanish_tarea() -> None:
    cfg = ExtractionConfig()
    raw = (
        '1. Guía\xa0<br>2. Actividad de empezar<br>'
        '3. ISN p24: stem-changing boot verbs<br>4. Gimkit<br><br>'
        'Tarea: <a href="https://conjuguemos.com/verb/homework/135">conjuguemos</a>'
    )
    items = extract_homework_items(normalize_description(raw), cfg)
    assert items == ["conjuguemos (https://conjuguemos.com/verb/homework/135)"]


def test_parse_ics_window_and_calendar_name() -> None:
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "X-WR-CALNAME:7th Grade Social Studies\r\n"
        "X-WR-TIMEZONE:America/Chicago\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:past-event@example.com\r\n"
        "DTSTART;VALUE=DATE:20261120\r\n"
        "DTEND;VALUE=DATE:20261121\r\n"
        "SUMMARY:Past Lesson\r\n"
        "DESCRIPTION:HW: Old assignment\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:today-event@example.com\r\n"
        "DTSTART;VALUE=DATE:20261201\r\n"
        "DTEND;VALUE=DATE:20261202\r\n"
        "SUMMARY:Quiz Prep\r\n"
        "DESCRIPTION:In class review\\n\\nHW: Study chapters 4-5\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:cancelled-event@example.com\r\n"
        "DTSTART;VALUE=DATE:20261202\r\n"
        "DTEND;VALUE=DATE:20261203\r\n"
        "STATUS:CANCELLED\r\n"
        "SUMMARY:Snow Day\r\n"
        "DESCRIPTION:HW: Worksheet 9\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    ).encode("utf-8")

    parsed = parse_ics_homework(
        ics,
        feed_id="social-studies",
        fallback_feed_name="Fallback Name",
        window_start=date(2026, 12, 1),
        window_end=date(2026, 12, 31),
        default_timezone="America/Chicago",
        default_due_hour=18,
        extraction_config=ExtractionConfig(),
    )

    assert parsed.calendar_name == "7th Grade Social Studies"
    assert len(parsed.items) == 1
    item = parsed.items[0]
    assert item.title == "Study chapters 4-5"
    assert item.event_uid == "today-event@example.com"
    assert item.occurrence_key == "single"
    # Dec 1 18:00 CST (UTC-6) == Dec 2 00:00:00Z
    assert item.due_date_utc == "2026-12-02T00:00:00Z"
