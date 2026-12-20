"""ICS parsing, HTML normalization, and homework extraction."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import recurring_ical_events
from bs4 import BeautifulSoup
from icalendar import Calendar

from .ambiguity import RuleItem
from .config import ExtractionConfig

if TYPE_CHECKING:
    from .llm import LLMExtractor
    from .nlp import SpacyNLPExtractor

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<(?:br|p|div|span|a|h[1-6]|ul|ol|li|strong|em|b|i|var)\b[^>]*>", re.I)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•–—]+|\d+[.)])\s*(.+)$")


@dataclass(frozen=True)
class ExtractedHomework:
    feed_id: str
    calendar_name: str
    event_uid: str
    occurrence_key: str        # "single" for non-recurring events, YYYY-MM-DD for recurring
    occurrence_date: date
    item_index: int
    title: str
    description: str
    due_date_utc: str          # ISO-8601 UTC string: YYYY-MM-DDTHH:MM:SSZ
    event_summary: str


@dataclass(frozen=True)
class ParsedCalendar:
    calendar_name: str | None
    timezone_name: str | None
    items: list[ExtractedHomework]
    # Current date of every non-recurring, non-cancelled event in the whole
    # file, keyed by UID. Lets the sync tell "event moved outside the sync
    # window" apart from "event deleted".
    single_event_dates: dict[str, date] = field(default_factory=dict)


def normalize_description(raw: str) -> str:
    """Convert raw ICS DESCRIPTION (plain text or HTML) into clean newline-delimited text."""
    if not raw:
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    if _HTML_TAG_RE.search(text):
        soup = BeautifulSoup(text, "html.parser")
        for anchor in soup.find_all("a"):
            href = (anchor.get("href") or "").strip()
            label = anchor.get_text(" ", strip=True)
            if href and label and label != href:
                anchor.replace_with(f"{label} ({href})")
            elif href:
                anchor.replace_with(href)
        for br in soup.find_all("br"):
            br.replace_with("\n")
        for block in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]):
            block.append("\n")
        text = soup.get_text()

    text = text.replace("\xa0", " ")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _build_marker_regex(markers: list[str]) -> re.Pattern[str]:
    # Sort longest-first so "Homework:" / "Homework -" match before bare "Homework"
    ordered = sorted((m.strip() for m in markers if m.strip()), key=len, reverse=True)
    parts: list[str] = []
    for m in ordered:
        escaped = re.escape(m)
        if m[-1].isalnum():
            # Word-ending marker (e.g., "Homework"): require colon, dash, whitespace, or EOL
            parts.append(rf"{escaped}(?:\s*[:\-–—]\s*|\s+|$)")
        else:
            parts.append(rf"{escaped}\s*")
    pattern = rf"^\s*(?:[-*•]\s*)?(?:{'|'.join(parts)})(.*)$"
    return re.compile(pattern, re.IGNORECASE)


def _build_stop_regex(stop_headers: list[str]) -> re.Pattern[str] | None:
    cleaned = [h.strip() for h in stop_headers if h.strip()]
    if not cleaned:
        return None
    parts = [re.escape(h) for h in cleaned]
    return re.compile(rf"^\s*(?:{'|'.join(parts)})", re.IGNORECASE)


def extract_homework_items(text: str, config: ExtractionConfig) -> list[str]:
    """Extract individual homework task titles from normalized description text."""
    if not text or not config.markers:
        return []

    marker_re = _build_marker_regex(config.markers)
    stop_re = _build_stop_regex(config.stop_headers)
    ignore_res = [re.compile(p, re.IGNORECASE) for p in config.ignore_patterns]

    lines = text.split("\n")
    raw_blocks: list[list[str]] = []

    i = 0
    while i < len(lines):
        m = marker_re.match(lines[i])
        if not m:
            i += 1
            continue

        block_lines: list[str] = []
        inline_rest = m.group(1).strip()
        if inline_rest:
            block_lines.append(inline_rest)

        j = i + 1
        while j < len(lines):
            nxt = lines[j].strip()
            if not nxt:
                break
            if stop_re and stop_re.match(nxt):
                break
            if marker_re.match(lines[j]):
                break
            block_lines.append(nxt)
            j += 1

        if block_lines:
            raw_blocks.append(block_lines)
        i = j

    results: list[str] = []
    for block in raw_blocks:
        if config.split_bullet_items and any(_BULLET_LINE_RE.match(line) for line in block):
            current: list[str] = []
            for line in block:
                bm = _BULLET_LINE_RE.match(line)
                if bm:
                    if current:
                        results.append(" ".join(current).strip())
                    current = [bm.group(1).strip()]
                else:
                    if current:
                        current.append(line.strip())
                    else:
                        current = [line.strip()]
            if current:
                results.append(" ".join(current).strip())
        else:
            results.append(" ".join(line.strip() for line in block).strip())

    # Filter ignored/empty items and collapse internal whitespace
    filtered: list[str] = []
    for item in results:
        cleaned = re.sub(r"\s+", " ", item).strip()
        if not cleaned:
            continue
        if any(rx.search(cleaned) for rx in ignore_res):
            continue
        filtered.append(cleaned)

    return filtered


def _safe_zoneinfo(tz_name: str | None, fallback: ZoneInfo) -> ZoneInfo:
    if not tz_name:
        return fallback
    try:
        return ZoneInfo(tz_name.strip())
    except ZoneInfoNotFoundError:
        return fallback


def _to_occurrence_and_due_utc(
    dtstart_val: date | datetime,
    cal_tz: ZoneInfo,
    default_due_hour: int,
) -> tuple[date, str]:
    if isinstance(dtstart_val, datetime):
        if dtstart_val.tzinfo is None:
            local_dt = dtstart_val.replace(tzinfo=cal_tz)
        else:
            local_dt = dtstart_val.astimezone(cal_tz)
        occ_date = local_dt.date()
        due_utc = local_dt.astimezone(timezone.utc)
    else:
        occ_date = dtstart_val
        local_dt = datetime.combine(occ_date, time(hour=default_due_hour, minute=0), tzinfo=cal_tz)
        due_utc = local_dt.astimezone(timezone.utc)

    return occ_date, due_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ics_homework(
    raw_ics: bytes,
    *,
    feed_id: str,
    fallback_feed_name: str,
    window_start: date,
    window_end: date,
    default_timezone: str,
    default_due_hour: int,
    extraction_config: ExtractionConfig,
    nlp_extractor: SpacyNLPExtractor | None = None,
    llm_extractor: LLMExtractor | None = None,
) -> ParsedCalendar:
    """Parse an ICS payload and extract homework items within [window_start, window_end]."""
    cal = Calendar.from_ical(raw_ics)

    cal_name_prop = cal.get("X-WR-CALNAME")
    calendar_name = str(cal_name_prop).strip() if cal_name_prop else None
    effective_cal_name = calendar_name or fallback_feed_name

    tz_prop = cal.get("X-WR-TIMEZONE")
    tz_name = str(tz_prop).strip() if tz_prop else None
    fallback_tz = ZoneInfo(default_timezone)
    cal_tz = _safe_zoneinfo(tz_name, fallback_tz)

    # Identify UIDs that are recurring so we can key non-recurring events as "single"
    # (allowing date reschedules on non-recurring events to update the same task).
    recurring_uids: set[str] = set()
    uid_counts: dict[str, int] = {}
    for comp in cal.walk("VEVENT"):
        uid = str(comp.get("UID", "")).strip()
        if not uid:
            continue
        uid_counts[uid] = uid_counts.get(uid, 0) + 1
        if comp.get("RRULE") or comp.get("RDATE") or comp.get("RECURRENCE-ID"):
            recurring_uids.add(uid)
    for uid, count in uid_counts.items():
        if count > 1:
            recurring_uids.add(uid)

    single_event_dates: dict[str, date] = {}
    for comp in cal.walk("VEVENT"):
        uid = str(comp.get("UID", "")).strip()
        dtstart_prop = comp.get("DTSTART")
        if not uid or uid in recurring_uids or dtstart_prop is None:
            continue
        if str(comp.get("STATUS", "")).strip().upper() == "CANCELLED":
            continue
        single_event_dates[uid], _ = _to_occurrence_and_due_utc(
            dtstart_prop.dt, cal_tz, default_due_hour
        )

    start_dt = datetime.combine(window_start, time.min, tzinfo=cal_tz)
    end_dt = datetime.combine(window_end, time.max, tzinfo=cal_tz)

    events = recurring_ical_events.of(cal).between(start_dt, end_dt)
    extracted: list[ExtractedHomework] = []

    for event in events:
        status = str(event.get("STATUS", "")).strip().upper()
        if status == "CANCELLED":
            continue

        uid = str(event.get("UID", "")).strip()
        dtstart_prop = event.get("DTSTART")
        if not uid or dtstart_prop is None:
            continue

        occ_date, due_utc = _to_occurrence_and_due_utc(
            dtstart_prop.dt, cal_tz, default_due_hour
        )
        if occ_date < window_start or occ_date > window_end:
            continue

        raw_desc = str(event.get("DESCRIPTION", "") or "")
        summary = str(event.get("SUMMARY", "") or "").strip()
        cleaned_desc = normalize_description(raw_desc)
        hw_items = extract_homework_items(cleaned_desc, extraction_config)
        if not hw_items and llm_extractor is None:
            continue

        occurrence_key = occ_date.isoformat() if uid in recurring_uids else "single"

        # Stated due dates are unadjusted here; the offset is applied below.
        if nlp_extractor is not None:
            use_stated = nlp_extractor.nlp_config.use_extracted_due_dates
            offset_days = nlp_extractor.nlp_config.stated_due_date_offset_days
            rule_items = [
                RuleItem(title=d.title, due_date=d.due_date if use_stated else None)
                for d in nlp_extractor.split_deliverables(items=hw_items, event_date=occ_date)
            ]
        else:
            offset_days = (
                llm_extractor.stated_due_date_offset_days if llm_extractor is not None else 0
            )
            rule_items = [RuleItem(title=title) for title in hw_items]

        final_items = rule_items
        if llm_extractor is not None:
            llm_items = llm_extractor.refine(
                description=cleaned_desc,
                summary=summary,
                event_date=occ_date,
                rule_items=rule_items,
                feed_id=feed_id,
                log_context=f"{feed_id}/{summary or uid} on {occ_date.isoformat()}",
            )
            if llm_items is not None:
                final_items = llm_items

        if not final_items:
            continue

        item_specs: list[tuple[str, str]] = []
        for it in final_items:
            if it.due_date is not None:
                adjusted_due = it.due_date + timedelta(days=offset_days)
                if adjusted_due < occ_date:
                    adjusted_due = occ_date
                _, item_due_utc = _to_occurrence_and_due_utc(
                    adjusted_due, cal_tz, default_due_hour
                )
            else:
                item_due_utc = due_utc
            item_specs.append((it.title, item_due_utc))

        for idx, (hw_title, item_due_utc) in enumerate(item_specs):
            task_description = (
                f"Source: {effective_cal_name}\n"
                f"Event: {summary or '(untitled)'}\n"
                f"Date: {occ_date.isoformat()}\n\n"
                f"Original description:\n{cleaned_desc}"
            )
            extracted.append(
                ExtractedHomework(
                    feed_id=feed_id,
                    calendar_name=effective_cal_name,
                    event_uid=uid,
                    occurrence_key=occurrence_key,
                    occurrence_date=occ_date,
                    item_index=idx,
                    title=hw_title,
                    description=task_description,
                    due_date_utc=item_due_utc,
                    event_summary=summary,
                )
            )

    return ParsedCalendar(
        calendar_name=calendar_name,
        timezone_name=tz_name,
        items=extracted,
        single_event_dates=single_event_dates,
    )
