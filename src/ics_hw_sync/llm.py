"""Local LLM (Ollama) extraction for descriptions the rule-based parser finds ambiguous.

Only descriptions flagged by :mod:`ics_hw_sync.ambiguity` are sent to the model, and
results are cached by a hash of the model, prompt version and description, so an
unchanged description is never sent twice. Any failure (Ollama down, bad JSON, budget
used up) falls back to the rule-based result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from .ambiguity import RuleItem, score_ambiguity
from .config import ExtractionConfig, LLMConfig
from .embeddings import EmbeddingStore, NoveltyChecker, OllamaEmbedClient
from .nlp import extract_relative_due_date

logger = logging.getLogger(__name__)

# Bump when the prompt or schema changes so cached answers are recomputed.
PROMPT_VERSION = "1"

MAX_TITLE_CHARS = 250
MAX_ASSIGNMENTS = 20

SYSTEM_PROMPT = """\
You extract homework from a teacher's class calendar entry for a student's to-do list.

Rules:
- Make one entry for each separate thing the student must do or turn in outside class.
- Ignore what happened in class, bell work, and general reminders. Include studying for \
a quiz or test only when the teacher assigns it as homework.
- If homework is cancelled, or there is none, return an empty list.
- If the teacher offers a choice (for example "A or B"), make one entry that keeps the choice.
- If something is optional or extra credit, end its title with " (optional)".
- "title": a short task in the teacher's own words. Keep page numbers, lesson numbers \
and links.
- "due": copy the exact words that say when it is due, such as "Wednesday", "12/10", \
"Dec 10", "tomorrow" or "next Tuesday". If the due date was moved, use the new date. \
Use "" when no due date is stated.
Return only JSON that matches the schema."""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due": {"type": "string"},
                },
                "required": ["title", "due"],
            },
        }
    },
    "required": ["assignments"],
}

_CANCEL_RE = re.compile(
    r"\b(?:cancel(?:l)?ed|no\s+(?:homework|hw)|none|postponed)\b", re.IGNORECASE
)


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _same_titles(a: list[RuleItem], b: list[RuleItem]) -> bool:
    return sorted(_title_key(i.title) for i in a) == sorted(_title_key(i.title) for i in b)


class _Assignment(BaseModel):
    title: str
    due: str = ""


class _LLMResponse(BaseModel):
    assignments: list[_Assignment] = Field(default_factory=list)


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM backend can't be reached or rejects the request."""


class ChatBackend(Protocol):
    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> str: ...

    def close(self) -> None: ...


class OllamaClient:
    """Minimal Ollama /api/chat client that requests schema-constrained JSON."""

    def __init__(self, config: LLMConfig, *, http_client: httpx.Client | None = None) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=config.base_url, timeout=httpx.Timeout(config.timeout_seconds, connect=5.0)
        )
        self._send_think = True

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _payload(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": 0,
            "seed": 0,
            # Qwen's default presence penalty discourages repeating words, which hurts
            # copying the teacher's wording into titles.
            "presence_penalty": 0,
            "num_ctx": self.config.num_ctx,
        }
        if self.config.num_thread is not None:
            options["num_thread"] = self.config.num_thread
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
            "keep_alive": self.config.keep_alive,
            "options": options,
        }
        if self._send_think:
            # Thinking mode is slow on CPU and adds nothing for extraction.
            payload["think"] = False
        return payload

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        try:
            resp = self._client.post("/api/chat", json=self._payload(system, user, schema))
            if resp.status_code == 400 and self._send_think and "think" in resp.text.lower():
                # Older Ollama builds or models without a thinking switch reject the field.
                self._send_think = False
                resp = self._client.post("/api/chat", json=self._payload(system, user, schema))
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(
                f"Ollama request to {self.config.base_url} failed: {exc}"
            ) from exc

        if resp.status_code == 404:
            raise LLMUnavailableError(
                f"Ollama model {self.config.model!r} not found. "
                f"Pull it with: ollama pull {self.config.model}"
            )
        if resp.status_code >= 400:
            raise LLMUnavailableError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return str(resp.json()["message"]["content"])
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMUnavailableError(f"Unexpected Ollama response: {resp.text[:300]}") from exc


class LLMCache(Protocol):
    def get_llm_cache(self, cache_key: str) -> str | None: ...

    def set_llm_cache(self, cache_key: str, model: str, result_json: str) -> None: ...


class LLMExtractor:
    """Decides which descriptions go to the LLM and turns its answer into tasks."""

    def __init__(
        self,
        config: LLMConfig,
        extraction_config: ExtractionConfig,
        *,
        cache: LLMCache | None = None,
        backend: ChatBackend | None = None,
        use_extracted_due_dates: bool = True,
        stated_due_date_offset_days: int = -1,
        embedding_store: EmbeddingStore | None = None,
        novelty: NoveltyChecker | None = None,
    ) -> None:
        self.config = config
        self.cache = cache
        self._owns_backend = backend is None
        self.backend: ChatBackend = backend or OllamaClient(config)
        if novelty is None and config.embeddings.enabled:
            novelty = NoveltyChecker(
                config.embeddings,
                embedding_store,
                OllamaEmbedClient(config),
                owns_backend=True,
            )
        self.novelty = novelty
        self.use_extracted_due_dates = use_extracted_due_dates
        self.stated_due_date_offset_days = stated_due_date_offset_days
        self._ignore_res = [re.compile(p, re.IGNORECASE) for p in extraction_config.ignore_patterns]
        self.begin_cycle()

    def close(self) -> None:
        if self._owns_backend:
            self.backend.close()
        if self.novelty is not None:
            self.novelty.close()

    def begin_cycle(self) -> None:
        """Reset the per-sync call budget and retry a backend that was down last cycle."""
        self._calls_this_cycle = 0
        self._unavailable_reason: str | None = None
        # Flagged descriptions that couldn't get an LLM answer (outage, budget, bad JSON).
        # The sync skips saving the feed's HTTP cache when this grows, so they're retried.
        self.fallbacks = 0
        if getattr(self, "novelty", None) is not None:
            self.novelty.begin_cycle()

    # -- public entry point ------------------------------------------------

    def refine(
        self,
        *,
        description: str,
        summary: str,
        event_date: date,
        rule_items: list[RuleItem],
        feed_id: str = "",
        log_context: str = "",
    ) -> list[RuleItem] | None:
        """Return LLM-extracted items for an ambiguous description, or None to keep the rules' result."""
        report = score_ambiguity(description, rule_items, event_date, self.config)
        homework_text = "\n".join(item.title for item in rule_items)

        if (
            self.novelty is not None
            and rule_items
            and not report.is_ambiguous(self.config.ambiguity_threshold)
        ):
            novelty = self.novelty.check(feed_id, homework_text)
            if novelty.is_novel:
                report.add(
                    self.config.embeddings.novelty_weight,
                    f"unlike past clean homework for this feed (similarity "
                    f"{novelty.similarity:.2f} < {self.config.embeddings.novelty_threshold:.2f})",
                )
            elif novelty.similarity is not None:
                logger.debug(
                    "Novelty check for %s: similarity %.2f to %d clean example(s)",
                    log_context, novelty.similarity, novelty.examples,
                )

        if not report.is_ambiguous(self.config.ambiguity_threshold):
            if self.novelty is not None and rule_items and report.score == 0:
                self.novelty.remember_clean(feed_id, homework_text)
            if report.reasons:
                logger.debug(
                    "LLM skipped for %s (score %d < %d): %s",
                    log_context, report.score, self.config.ambiguity_threshold,
                    "; ".join(report.reasons),
                )
            return None

        logger.info(
            "Ambiguous description %s (score %d): %s",
            log_context, report.score, "; ".join(report.reasons),
        )

        raw = self._get_or_call(description, summary, log_context)
        if raw is None:
            return None

        items = self._parse(raw, event_date)
        if items is None:
            return None

        if not items and rule_items and not _CANCEL_RE.search(description):
            # An empty answer would cancel tasks; only trust it when the text says so.
            logger.warning(
                "LLM found no homework for %s but rules found %d item(s) and the text "
                "doesn't say it was cancelled; keeping the rule-based result",
                log_context, len(rule_items),
            )
            return None

        logger.info(
            "LLM extracted %d item(s) for %s (rules had %d): %s",
            len(items), log_context, len(rule_items), [i.title for i in items],
        )
        if self.novelty is not None and rule_items and _same_titles(items, rule_items):
            # The rules got it right after all; learn this style as clean.
            self.novelty.remember_clean(feed_id, homework_text)
        return items

    # -- internals ---------------------------------------------------------

    def cache_key(self, description: str, summary: str) -> str:
        blob = json.dumps(
            {
                "v": PROMPT_VERSION,
                "model": self.config.model,
                "summary": summary,
                "description": description,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def build_user_prompt(description: str, summary: str) -> str:
        return (
            f"Event title: {summary or '(untitled)'}\n\n"
            f"Calendar entry:\n<<<\n{description}\n>>>"
        )

    def _get_or_call(self, description: str, summary: str, log_context: str) -> str | None:
        key = self.cache_key(description, summary)
        if self.cache is not None:
            cached = self.cache.get_llm_cache(key)
            if cached is not None:
                logger.debug("LLM cache hit for %s", log_context)
                return cached

        if self._unavailable_reason is not None:
            self.fallbacks += 1
            return None
        if self._calls_this_cycle >= self.config.max_calls_per_sync:
            self.fallbacks += 1
            logger.info(
                "LLM call budget (%d per sync) used up; using rule-based result for %s",
                self.config.max_calls_per_sync, log_context,
            )
            return None

        self._calls_this_cycle += 1
        try:
            raw = self.backend.chat_json(
                SYSTEM_PROMPT, self.build_user_prompt(description, summary), RESPONSE_SCHEMA
            )
        except LLMUnavailableError as exc:
            # Stop trying for the rest of this cycle so one outage doesn't stall the sync.
            self._unavailable_reason = str(exc)
            self.fallbacks += 1
            logger.warning("LLM unavailable, using rule-based results this sync: %s", exc)
            return None

        if self._validate(raw) is None:
            logger.warning("LLM returned invalid JSON for %s: %.300s", log_context, raw)
            self.fallbacks += 1
            return None

        if self.cache is not None:
            self.cache.set_llm_cache(key, self.config.model, raw)
        return raw

    @staticmethod
    def _validate(raw: str) -> _LLMResponse | None:
        try:
            return _LLMResponse.model_validate_json(raw)
        except ValidationError:
            return None

    def _parse(self, raw: str, event_date: date) -> list[RuleItem] | None:
        parsed = self._validate(raw)
        if parsed is None:
            return None

        items: list[RuleItem] = []
        seen: set[str] = set()
        for a in parsed.assignments[:MAX_ASSIGNMENTS]:
            title = re.sub(r"\s+", " ", a.title).strip()[:MAX_TITLE_CHARS].strip()
            if not title or title.lower() in seen:
                continue
            if any(rx.search(title) for rx in self._ignore_res):
                continue
            seen.add(title.lower())
            due: date | None = None
            due_text = a.due.strip()
            if due_text and self.use_extracted_due_dates:
                if not re.match(r"(?i)^due\b", due_text):
                    due_text = f"due {due_text}"
                due = extract_relative_due_date(due_text, event_date)
            items.append(RuleItem(title=title, due_date=due))
        return items
