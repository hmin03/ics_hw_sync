"""Match freshly parsed homework items to previously synced tasks by content.

Items are matched within a single event occurrence. Matching by the item's text
(rather than its bullet position) means a teacher inserting, removing, or
reordering bullets only creates or cancels the bullets that actually changed,
while a small wording edit still updates the task that already exists.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Sequence

from .parser import ExtractedHomework
from .state import SyncedTaskRecord

# Minimum similarity (0..1) for two different titles to count as "the same
# assignment, lightly edited". Tuned so e.g. "Read ch 3" -> "Read ch 3 and 4"
# matches while "Math worksheet" vs "Reading log" does not.
FUZZY_MATCH_THRESHOLD = 0.6

_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)

# Prefer live tasks when several records could take the same item.
_STATUS_RANK = {"active": 0, "cancelled": 1, "deleted_upstream": 2}


def normalize_match_text(title: str) -> str:
    """Case-, punctuation-, and whitespace-insensitive form of a homework title."""
    text = unicodedata.normalize("NFKC", title).casefold()
    return _NON_WORD_RE.sub(" ", text).strip()


def similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass(frozen=True)
class MatchResult:
    # One entry per input item, in input order: (item, matched record or None)
    pairs: list[tuple[ExtractedHomework, SyncedTaskRecord | None]]
    unmatched_records: list[SyncedTaskRecord]


def match_items_to_records(
    items: Sequence[ExtractedHomework],
    records: Sequence[SyncedTaskRecord],
    content_hashes: Sequence[str],
) -> MatchResult:
    """Pair items from one event occurrence with that occurrence's stored records.

    ``content_hashes[i]`` is the content hash of ``items[i]``.

    Passes, each only over what earlier passes left unmatched:
      1. Exact: same normalized title, or identical content hash.
      2. Fuzzy: best-scoring pairs with title similarity >= FUZZY_MATCH_THRESHOLD.
      3. Legacy: rows written before match_text existed (match_text is NULL)
         fall back to bullet position, so an upgraded install keeps its tasks.
    """
    item_texts = [normalize_match_text(it.title) for it in items]
    item_match: dict[int, int] = {}  # item idx -> record idx
    used_records: set[int] = set()

    def rank(rec_idx: int, item_idx: int) -> tuple[int, int, int]:
        rec = records[rec_idx]
        return (
            _STATUS_RANK.get(rec.status, 3),
            0 if rec.item_index == items[item_idx].item_index else 1,
            rec_idx,
        )

    # Pass 1: exact text or identical content
    for i, item in enumerate(items):
        candidates = [
            r
            for r, rec in enumerate(records)
            if r not in used_records
            and (
                (rec.match_text is not None and rec.match_text == item_texts[i])
                or rec.content_hash == content_hashes[i]
            )
        ]
        if candidates:
            best = min(candidates, key=lambda r: rank(r, i))
            item_match[i] = best
            used_records.add(best)

    # Pass 2: fuzzy text, globally best pairs first
    scored: list[tuple[float, int, int]] = []
    for i in range(len(items)):
        if i in item_match:
            continue
        for r, rec in enumerate(records):
            if r in used_records or rec.match_text is None:
                continue
            score = similarity(item_texts[i], rec.match_text)
            if score >= FUZZY_MATCH_THRESHOLD:
                scored.append((score, i, r))
    scored.sort(key=lambda t: (-t[0], rank(t[2], t[1]), t[1]))
    for _score, i, r in scored:
        if i in item_match or r in used_records:
            continue
        item_match[i] = r
        used_records.add(r)

    # Pass 3: legacy rows without match_text -> same bullet position
    for i, item in enumerate(items):
        if i in item_match:
            continue
        candidates = [
            r
            for r, rec in enumerate(records)
            if r not in used_records
            and rec.match_text is None
            and rec.item_index == item.item_index
        ]
        if candidates:
            best = min(candidates, key=lambda r: rank(r, i))
            item_match[i] = best
            used_records.add(best)

    pairs = [
        (item, records[item_match[i]] if i in item_match else None)
        for i, item in enumerate(items)
    ]
    unmatched = [rec for r, rec in enumerate(records) if r not in used_records]
    return MatchResult(pairs=pairs, unmatched_records=unmatched)
