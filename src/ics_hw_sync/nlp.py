"""spaCy-based NLP deliverable splitter for compound homework descriptions."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

from .config import ExtractionConfig, NLPConfig

logger = logging.getLogger(__name__)

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DUE_NUMERIC_RE = re.compile(
    r"\bdue\s+(?:by\s+|on\s+)?(?:(?:monday|mon|tuesday|tues?|wednesday|wed|thursday|thurs?|friday|fri|saturday|sat|sunday|sun),?\s+)?"
    r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b",
    re.IGNORECASE,
)

_DUE_MONTH_DAY_RE = re.compile(
    r"\bdue\s+(?:by\s+|on\s+)?(?:(?:monday|mon|tuesday|tues?|wednesday|wed|thursday|thurs?|friday|fri|saturday|sat|sunday|sun),?\s+)?"
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)

_DUE_DAY_RE = re.compile(
    r"\bdue\s+(?:by\s+|on\s+|next\s+)?(tomorrow|today|"
    r"monday|mon|tuesday|tues?|wednesday|wed|thursday|thurs?|friday|fri|saturday|sat|sunday|sun)\b",
    re.IGNORECASE,
)

_COMPLEMENT_DEPS = frozenset(
    {"dobj", "iobj", "prep", "attr", "acomp", "ccomp", "xcomp", "npadvmod", "advmod", "oprd"}
)


@dataclass(frozen=True)
class Deliverable:
    title: str
    due_date: date | None = None


def _next_weekday(ref: date, target_weekday: int) -> date:
    days_ahead = (target_weekday - ref.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return ref + timedelta(days=days_ahead)


def _resolve_month_day(event_date: date, month: int, day: int, year: int | None) -> date | None:
    try:
        if year is not None:
            full_year = year + 2000 if year < 100 else year
            return date(full_year, month, day)
        candidate = date(event_date.year, month, day)
        # If the stated month/day is far in the past (>60 days before event_date), roll to next year
        if (event_date - candidate).days > 60:
            candidate = date(event_date.year + 1, month, day)
        return candidate
    except ValueError:
        return None


def extract_relative_due_date(text: str, event_date: date) -> date | None:
    """Resolve stated due dates ('due Wednesday', 'due 12/10', 'due May 21', 'due tomorrow')."""
    m_num = _DUE_NUMERIC_RE.search(text)
    if m_num:
        month, day = int(m_num.group(1)), int(m_num.group(2))
        year = int(m_num.group(3)) if m_num.group(3) else None
        resolved = _resolve_month_day(event_date, month, day, year)
        if resolved is not None:
            return resolved

    m_mon = _DUE_MONTH_DAY_RE.search(text)
    if m_mon:
        month = _MONTHS[m_mon.group(1).lower()]
        day = int(m_mon.group(2))
        year = int(m_mon.group(3)) if m_mon.group(3) else None
        resolved = _resolve_month_day(event_date, month, day, year)
        if resolved is not None:
            return resolved

    m = _DUE_DAY_RE.search(text)
    if not m:
        return None
    token = m.group(1).lower()
    if token == "today":
        return event_date
    if token == "tomorrow":
        return event_date + timedelta(days=1)
    if token in _WEEKDAYS:
        return _next_weekday(event_date, _WEEKDAYS[token])
    return None


def _protected_token_indices(doc: Doc) -> set[int]:
    """Return token indices that must not be split (inside DATE entities or URLs)."""
    protected: set[int] = set()
    for ent in doc.ents:
        if ent.label_ == "DATE":
            protected.update(range(ent.start, ent.end))
    for tok in doc:
        if tok.like_url:
            protected.add(tok.i)
    return protected


def _has_content(tokens: list[Token]) -> bool:
    return any(t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ") and not t.is_stop for t in tokens)


def _subtree_start(tok: Token) -> int:
    content_indices = [t.i for t in tok.subtree if t.pos_ not in ("PUNCT", "CCONJ")]
    return min(content_indices) if content_indices else tok.i


def _find_separator_before(sent: Span, target_idx: int, protected: set[int]) -> tuple[int, int] | None:
    """Find a comma/semicolon/conjunction separator span immediately preceding target_idx.

    Returns (sep_start_idx, sep_end_idx) exclusive of sep_end_idx, or None.
    """
    end = target_idx
    start = target_idx
    while start > sent.start:
        prev = sent.doc[start - 1]
        if prev.i in protected:
            break
        if prev.text in (",", ";") or (prev.pos_ == "CCONJ" and prev.lower_ in ("and", "&")):
            start -= 1
            continue
        break
    if start < end:
        return (start, end)
    return None


def _split_sentence_deliverables(sent: Span, protected: set[int]) -> list[str]:
    """Use spaCy's dependency parse to split a single sentence into distinct deliverables."""
    doc = sent.doc
    root = sent.root

    # Collect (sep_start, sep_end) ranges to split on
    split_ranges: list[tuple[int, int]] = []

    # 1. Explicit semicolons outside protected tokens
    for tok in sent:
        if tok.text == ";" and tok.i not in protected:
            split_ranges.append((tok.i, tok.i + 1))

    # 2. Dependency-driven splits
    for tok in sent:
        if tok.i == root.i or tok.i in protected:
            continue

        # Rule A: Top-level coordinated clause/phrase attached to ROOT (or chained conj)
        if tok.dep_ == "conj" and tok.head == root:
            sub_start = _subtree_start(tok)
            sep = _find_separator_before(sent, sub_start, protected)
            if sep is None:
                continue

            # Guard against paired verbs sharing one object ("Read and annotate Chapter 4")
            if root.pos_ == "VERB" and tok.pos_ == "VERB":
                left_tokens = [
                    t for t in doc[sent.start : sep[0]]
                    if t.head == root and t.dep_ in _COMPLEMENT_DEPS
                ]
                if not left_tokens:
                    continue

            split_ranges.append(sep)
            continue

        # Rule B: Top-level comma-separated deliverable (`dep`, sibling `dobj`, `parataxis`)
        if tok.head == root and tok.dep_ in ("dep", "parataxis", "dobj"):
            sub_start = _subtree_start(tok)
            sep = _find_separator_before(sent, sub_start, protected)
            if sep is not None:
                sep_tokens = doc[sep[0] : sep[1]]
                if any(t.text == "," for t in sep_tokens):
                    split_ranges.append(sep)
                    continue

        # Rule C: Imperative verb coordinated onto a dobj of ROOT
        # e.g. "Complete IXL 7.3, finish lab report, and charge Chromebook"
        if tok.pos_ == "VERB" and tok.dep_ == "conj" and tok.head.dep_ == "dobj" and tok.head.head == root:
            sub_start = _subtree_start(tok)
            sep = _find_separator_before(sent, sub_start, protected)
            if sep is not None:
                split_ranges.append(sep)
                continue

    if not split_ranges:
        return [sent.text.strip()]

    # Deduplicate and sort split ranges; drop overlapping ranges
    split_ranges = sorted(set(split_ranges))
    merged_ranges: list[tuple[int, int]] = []
    for s, e in split_ranges:
        if merged_ranges and s <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], e))
        else:
            merged_ranges.append((s, e))

    # Slice sentence into candidate chunks
    chunks: list[list[Token]] = []
    cursor = sent.start
    for s, e in merged_ranges:
        if s > cursor:
            chunks.append(list(doc[cursor:s]))
        cursor = e
    if cursor < sent.end:
        chunks.append(list(doc[cursor:sent.end]))

    # Validate that every chunk has real deliverable content; otherwise keep sentence intact
    if len(chunks) < 2 or not all(_has_content(c) for c in chunks):
        return [sent.text.strip()]

    results: list[str] = []
    for idx, chunk in enumerate(chunks):
        span_text = doc[chunk[0].i : chunk[-1].i + 1].text.strip()
        span_text = re.sub(r"^[,;\s]+|[,;\s]+$", "", span_text).strip()
        if not span_text:
            continue
        # Capitalize leading lowercase word on split continuation clauses (e.g. "complete the study guide")
        if idx > 0 and span_text[0].islower():
            span_text = span_text[0].upper() + span_text[1:]
        results.append(span_text)

    return results if results else [sent.text.strip()]


class SpacyNLPExtractor:
    """Uses a local spaCy pipeline to split compound homework text into separate deliverables."""

    def __init__(
        self,
        nlp_config: NLPConfig,
        extraction_config: ExtractionConfig,
        *,
        nlp_pipeline: Language | None = None,
    ) -> None:
        self.nlp_config = nlp_config
        self.extraction_config = extraction_config
        self._ignore_res = [
            re.compile(p, re.IGNORECASE) for p in extraction_config.ignore_patterns
        ]
        if nlp_pipeline is not None:
            self._nlp: Language = nlp_pipeline
        else:
            try:
                self._nlp = spacy.load(nlp_config.spacy_model)
            except OSError as exc:
                raise RuntimeError(
                    f"spaCy model {nlp_config.spacy_model!r} is not installed. "
                    f"Install it with: python -m spacy download {nlp_config.spacy_model}"
                ) from exc

    def split_deliverables(
        self,
        *,
        items: list[str],
        event_date: date,
    ) -> list[Deliverable]:
        """Split extracted homework lines into distinct deliverables using spaCy."""
        deliverables: list[Deliverable] = []

        for raw_item in items:
            cleaned_input = raw_item.strip()
            if not cleaned_input:
                continue

            doc = self._nlp(cleaned_input)
            protected = _protected_token_indices(doc)

            for sent in doc.sents:
                pieces = _split_sentence_deliverables(sent, protected)
                for piece in pieces:
                    title = re.sub(r"\s+", " ", piece).strip()
                    if not title:
                        continue
                    if any(rx.search(title) for rx in self._ignore_res):
                        continue

                    due = (
                        extract_relative_due_date(title, event_date)
                        if self.nlp_config.use_extracted_due_dates
                        else None
                    )
                    deliverables.append(Deliverable(title=title, due_date=due))

        return deliverables
