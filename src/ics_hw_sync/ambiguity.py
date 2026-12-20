"""Confidence checks that decide when a description is too messy for the rule-based parser.

Each check adds weight to a score. When the score reaches ``llm.ambiguity_threshold``
the description is handed to the local LLM. The reasons are logged so the threshold
can be tuned against real calendar data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .config import LLMConfig

# Words that usually mean a condition or a change a regex can't read.
_TRIGGER_RE = re.compile(
    r"\b(?:or|either|optional|unless|instead|extra\s+credit|if\s+you|"
    r"cancel(?:l)?ed|postponed|rescheduled|moved|pushed|changed\s+to|see\s+above)\b",
    re.IGNORECASE,
)

# Relative or vague timing the due-date resolver can't pin down.
_VAGUE_DATE_RE = re.compile(
    r"\b(?:next\s+week|end\s+of\s+(?:the\s+)?(?:week|unit|month|quarter|semester)|"
    r"after\s+(?:the\s+)?break|next\s+class|by\s+the\s+end\s+of|in\s+two\s+weeks|"
    r"before\s+(?:the\s+)?(?:test|quiz|exam))\b",
    re.IGNORECASE,
)

_DUE_RE = re.compile(r"\bdue\b", re.IGNORECASE)

# Any mention of a specific day or date, used to spot several dates in one item.
_DATE_MENTION_RE = re.compile(
    r"\b(?:monday|mon|tuesday|tues?|wednesday|wed|thursday|thurs?|friday|fri|"
    r"saturday|sat|sunday|sun|tomorrow|today)\b"
    r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)

# Words that suggest homework exists even though the rules extracted none.
_HOMEWORK_HINT_RE = re.compile(r"\b(?:due|assignment|homework|hw|tarea)\b", re.IGNORECASE)
_NO_HOMEWORK_RE = re.compile(
    r"\bno\s+(?:homework|hw|tarea)\b"
    r"|\b(?:homework|hw|tarea)\s*[:\-–—]?\s*(?:none|n/a|nothing|no\s+homework)\b",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r"[.!?](?:\s+|$)")

# Weights for each check. Two medium signals, or one strong one, reach the default threshold.
W_TRIGGER = 2
W_DATE = 2
W_ZERO_ITEMS = 3
W_TOO_MANY = 1
W_LONG = 1
W_MULTI_SENTENCE = 1


@dataclass(frozen=True)
class RuleItem:
    """One task as the rule-based parser (with optional spaCy splitting) produced it."""

    title: str
    due_date: date | None = None


@dataclass
class AmbiguityReport:
    score: int = 0
    reasons: list[str] = field(default_factory=list)

    def add(self, weight: int, reason: str) -> None:
        self.score += weight
        self.reasons.append(reason)

    def is_ambiguous(self, threshold: int) -> bool:
        return self.score >= threshold


def _sentence_count(text: str) -> int:
    return len([s for s in _SENTENCE_END_RE.split(text.strip()) if s.strip()])


def score_ambiguity(
    description: str,
    items: list[RuleItem],
    event_date: date,
    config: LLMConfig,
) -> AmbiguityReport:
    """Score how likely the rule-based result for one event is wrong."""
    report = AmbiguityReport()

    if not items:
        # Odd count: nothing extracted, but the text still talks about homework.
        if description and not _NO_HOMEWORK_RE.search(description) and _HOMEWORK_HINT_RE.search(
            description
        ):
            report.add(W_ZERO_ITEMS, "no items extracted but description mentions homework")
        return report

    if len(items) > config.max_items_per_event:
        report.add(W_TOO_MANY, f"unusually many items ({len(items)})")

    homework_text = " \n".join(item.title for item in items)

    triggers = sorted({m.group(0).lower() for m in _TRIGGER_RE.finditer(homework_text)})
    if triggers:
        report.add(W_TRIGGER, f"trigger words: {', '.join(triggers)}")

    date_reasons: list[str] = []
    if _VAGUE_DATE_RE.search(homework_text):
        date_reasons.append("vague or relative due date")
    for item in items:
        mentions = {m.group(0).lower() for m in _DATE_MENTION_RE.finditer(item.title)}
        if len(mentions) >= 2:
            date_reasons.append("several dates in one item")
        if _DUE_RE.search(item.title) and item.due_date is None:
            date_reasons.append("'due' without a date the rules could read")
        if item.due_date is not None and item.due_date < event_date:
            date_reasons.append("due date before the class date")
    if date_reasons:
        report.add(W_DATE, "date trouble: " + "; ".join(dict.fromkeys(date_reasons)))

    long_items = [i for i in items if len(i.title.split()) > config.long_item_words]
    if long_items:
        report.add(W_LONG, f"long unstructured item ({len(long_items[0].title.split())} words)")

    if any(_sentence_count(i.title) >= 2 for i in items):
        report.add(W_MULTI_SENTENCE, "several sentences in one item")

    return report
