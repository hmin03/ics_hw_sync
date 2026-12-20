"""Configuration schema and YAML loader for ics-hw-sync."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class PollingConfig(BaseModel):
    interval_seconds: int = Field(default=900, ge=10)
    lookahead_days: int = Field(default=30, ge=1, le=365)
    # How many days back from today each sync looks. Homework older than this
    # is left alone: never re-processed, updated, or marked cancelled.
    lookback_days: int = Field(default=14, ge=0, le=365)
    timezone: str = "America/Chicago"
    request_timeout_seconds: int = Field(default=20, ge=1, le=300)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Invalid IANA timezone: {v!r}") from exc
        return v


class StateConfig(BaseModel):
    db_path: str = "./state.db"


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class SyncConfig(BaseModel):
    update_existing_tasks: bool = True
    update_completed_tasks: bool = False
    on_removed_homework: Literal["mark_cancelled", "delete", "ignore"] = "mark_cancelled"


class VikunjaUserConfig(BaseModel):
    name: str = Field(..., min_length=1)
    api_token: str | None = None
    project_name: str | None = None
    project_id: int | None = Field(default=None, ge=1)
    assignees: list[str | int] = Field(default_factory=list)
    username: str | None = None
    user_id: int | None = Field(default=None, ge=1)
    feeds: list[str] | None = None

    def effective_assignees(self) -> list[str | int]:
        """Return deduplicated list of configured assignees (including legacy username/user_id)."""
        combined: list[str | int] = list(self.assignees)
        if self.user_id is not None and self.user_id not in combined:
            combined.append(self.user_id)
        if self.username is not None and self.username not in combined:
            combined.append(self.username)
        return combined


class VikunjaConfig(BaseModel):
    url: str = Field(..., min_length=1)
    api_token: str | None = None
    default_project_name: str | None = "Homework"
    create_missing_projects: bool = False
    default_due_hour: int = Field(default=20, ge=0, le=23)
    users: list[VikunjaUserConfig] = Field(..., min_length=1)

    @field_validator("url")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if not v.startswith(("http://", "https://")):
            raise ValueError("vikunja.url must start with http:// or https://")
        return v

    @model_validator(mode="after")
    def validate_users(self) -> VikunjaConfig:
        seen_names: set[str] = set()
        for user in self.users:
            if user.name in seen_names:
                raise ValueError(f"Duplicate vikunja user name: {user.name!r}")
            seen_names.add(user.name)

            effective_token = user.api_token or self.api_token
            if not effective_token:
                raise ValueError(
                    f"User {user.name!r} must define api_token or vikunja.api_token must be set"
                )

            if user.project_id is None and not (user.project_name or self.default_project_name):
                raise ValueError(
                    f"User {user.name!r} must define project_name/project_id "
                    "or vikunja.default_project_name must be set"
                )
        return self

    def effective_token(self, user: VikunjaUserConfig) -> str:
        token = user.api_token or self.api_token
        if not token:
            raise ValueError(f"No API token configured for user {user.name!r}")
        return token

    def effective_project_name(self, user: VikunjaUserConfig) -> str | None:
        return user.project_name or self.default_project_name


class ExtractionConfig(BaseModel):
    markers: list[str] = Field(
        default_factory=lambda: ["HW:", "Homework:", "Homework -", "Homework", "Tarea:"]
    )
    stop_headers: list[str] = Field(
        default_factory=lambda: [
            "Reminders:",
            "Reminder:",
            "Coming up:",
            "Notes:",
            "In class",
            "BW:",
        ]
    )
    ignore_patterns: list[str] = Field(
        default_factory=lambda: [
            r"^no\s+homework\.?$",
            r"^none\.?$",
            r"^n/a\.?$",
            r"^nothing\.?$",
        ]
    )
    split_bullet_items: bool = True

    @field_validator("ignore_patterns")
    @classmethod
    def validate_regexes(cls, patterns: list[str]) -> list[str]:
        for p in patterns:
            try:
                re.compile(p, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid ignore_pattern regex {p!r}: {exc}") from exc
        return patterns


class NLPConfig(BaseModel):
    enabled: bool = True
    spacy_model: str = "en_core_web_sm"
    use_extracted_due_dates: bool = True
    stated_due_date_offset_days: int = Field(default=-1, ge=-14, le=14)


class EmbeddingConfig(BaseModel):
    """Embedding-based novelty check: flag homework text unlike anything the rules handled cleanly."""

    enabled: bool = False
    model: str = "nomic-embed-text"
    # nomic-embed-text expects a task prefix; "clustering: " suits similarity comparisons.
    prefix: str = "clustering: "
    # Cosine similarity to the closest clean example below which text counts as novel.
    novelty_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    # Weight added to the ambiguity score for novel text.
    novelty_weight: int = Field(default=2, ge=0, le=100)
    # Clean examples a feed needs before novelty is checked at all.
    min_examples: int = Field(default=10, ge=1, le=10000)
    # Oldest examples beyond this are dropped, so the set follows the teacher's current style.
    max_examples_per_feed: int = Field(default=300, ge=1, le=100000)
    timeout_seconds: int = Field(default=60, ge=5, le=600)


class LLMConfig(BaseModel):
    """Local LLM (Ollama) fallback for descriptions the rule-based parser finds ambiguous."""

    enabled: bool = False
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:2b"
    timeout_seconds: int = Field(default=180, ge=5, le=1800)
    # CPU threads for inference. One per physical core is usually fastest.
    num_thread: int | None = Field(default=None, ge=1, le=256)
    num_ctx: int = Field(default=4096, ge=512, le=131072)
    # How long Ollama keeps the model loaded after a request (Ollama duration string).
    keep_alive: str = "30m"
    # A description goes to the LLM when its ambiguity score reaches this value.
    ambiguity_threshold: int = Field(default=2, ge=1, le=100)
    # More rule-based items than this from one event counts as an odd count.
    max_items_per_event: int = Field(default=6, ge=1, le=100)
    # A single item longer than this many words counts as unstructured text.
    long_item_words: int = Field(default=30, ge=5, le=1000)
    # Cap on uncached LLM calls in one sync cycle; the rest use the rule-based result.
    max_calls_per_sync: int = Field(default=20, ge=0, le=10000)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if not v.startswith(("http://", "https://")):
            raise ValueError("llm.base_url must start with http:// or https://")
        return v


class FeedConfig(BaseModel):
    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    enabled: bool = True
    label: str | None = None
    label_color: str | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"Feed URL must start with http:// or https://: {v!r}")
        return v

    @field_validator("label_color")
    @classmethod
    def validate_hex_color(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
            raise ValueError(f"label_color must be a 6-character hex string, got {v!r}")
        return cleaned.lower()


class AppConfig(BaseModel):
    polling: PollingConfig = Field(default_factory=PollingConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    sync: SyncConfig = Field(default_factory=SyncConfig)
    vikunja: VikunjaConfig
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    nlp: NLPConfig = Field(default_factory=NLPConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    feeds: list[FeedConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_feeds_and_subscriptions(self) -> AppConfig:
        seen_ids: set[str] = set()
        for feed in self.feeds:
            if feed.id in seen_ids:
                raise ValueError(f"Duplicate feed id: {feed.id!r}")
            seen_ids.add(feed.id)

        for user in self.vikunja.users:
            if user.feeds is not None:
                unknown = [fid for fid in user.feeds if fid not in seen_ids]
                if unknown:
                    raise ValueError(
                        f"User {user.name!r} references unknown feed id(s): {unknown}"
                    )
        return self

    def users_for_feed(self, feed_id: str) -> list[VikunjaUserConfig]:
        return [
            u
            for u in self.vikunja.users
            if u.feeds is None or feed_id in u.feeds
        ]


def load_config(path: str | Path) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return AppConfig.model_validate(raw)
