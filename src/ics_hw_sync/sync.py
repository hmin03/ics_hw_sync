"""Core sync engine coordinating ICS feeds, SQLite state, and per-user Vikunja clients."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

from .config import AppConfig, FeedConfig, VikunjaUserConfig
from .fetcher import ICSFetcher
from .matching import MatchResult, match_items_to_records, normalize_match_text
from .llm import LLMExtractor
from .nlp import SpacyNLPExtractor
from .parser import ExtractedHomework, parse_ics_homework
from .state import StateStore, SyncedTaskRecord
from .vikunja import VikunjaAPIError, VikunjaClient

logger = logging.getLogger(__name__)


@dataclass
class ResolvedUser:
    config: VikunjaUserConfig
    client: VikunjaClient
    project_id: int
    project_title: str
    assignee_user_ids: list[int] = field(default_factory=list)


@dataclass
class SyncSummary:
    feeds_processed: int = 0
    feeds_skipped_not_modified: int = 0
    created: int = 0
    updated: int = 0
    cancelled: int = 0
    deleted: int = 0
    unchanged: int = 0
    errors: list[str] = field(default_factory=list)


def compute_dedupe_key(
    user_name: str,
    feed_id: str,
    event_uid: str,
    occurrence_key: str,
    discriminator: int | str,
) -> str:
    """Stable primary key for a synced task.

    Legacy rows used the bullet position (an int) as the discriminator. New rows
    use the item's normalized text at creation time; the key never changes after
    that, even if the teacher later edits the text or moves the bullet. Matching
    is done by content (see matching.py), not by recomputing this key.
    """
    raw = f"{user_name}|{feed_id}|{event_uid}|{occurrence_key}|{discriminator}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _group_by_occurrence(
    items: list[ExtractedHomework],
) -> dict[tuple[str, str], list[ExtractedHomework]]:
    groups: dict[tuple[str, str], list[ExtractedHomework]] = {}
    for item in items:
        groups.setdefault((item.event_uid, item.occurrence_key), []).append(item)
    return groups


def compute_content_hash(title: str, due_date_utc: str, description: str) -> str:
    raw = f"{title}|{due_date_utc}|{description}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SyncEngine:
    """Orchestrates polling ICS feeds and syncing homework into per-user Vikunja projects."""

    def __init__(
        self,
        config: AppConfig,
        state: StateStore,
        *,
        fetcher: ICSFetcher | None = None,
        client_factory: Callable[[VikunjaUserConfig], VikunjaClient] | None = None,
        nlp_extractor: SpacyNLPExtractor | None = None,
        llm_extractor: LLMExtractor | None = None,
    ) -> None:
        self.config = config
        self.state = state
        self._owns_fetcher = fetcher is None
        self.fetcher = fetcher or ICSFetcher(
            timeout_seconds=config.polling.request_timeout_seconds
        )
        self._client_factory = client_factory or self._default_client_factory
        if nlp_extractor is not None:
            self.nlp_extractor: SpacyNLPExtractor | None = nlp_extractor
        elif config.nlp.enabled:
            self.nlp_extractor = SpacyNLPExtractor(config.nlp, config.extraction)
        else:
            self.nlp_extractor = None
        self._owns_llm = llm_extractor is None
        if llm_extractor is not None:
            self.llm_extractor: LLMExtractor | None = llm_extractor
        elif config.llm.enabled:
            self.llm_extractor = LLMExtractor(
                config.llm,
                config.extraction,
                cache=state,
                embedding_store=state,
                use_extracted_due_dates=config.nlp.use_extracted_due_dates,
                stated_due_date_offset_days=config.nlp.stated_due_date_offset_days,
            )
            logger.info(
                "Local LLM fallback enabled: model %r at %s", config.llm.model, config.llm.base_url
            )
            if config.llm.embeddings.enabled:
                logger.info(
                    "Embedding novelty check enabled: model %r", config.llm.embeddings.model
                )
        else:
            self.llm_extractor = None
        self._users: dict[str, ResolvedUser] = {}

    def _default_client_factory(self, user: VikunjaUserConfig) -> VikunjaClient:
        return VikunjaClient(
            base_url=self.config.vikunja.url,
            api_token=self.config.vikunja.effective_token(user),
            timeout_seconds=self.config.polling.request_timeout_seconds,
        )

    def close(self) -> None:
        if self._owns_fetcher:
            self.fetcher.close()
        if self._owns_llm and self.llm_extractor is not None:
            self.llm_extractor.close()
        for resolved in self._users.values():
            resolved.client.close()
        self._users.clear()

    def initialize_users(self) -> None:
        """Validate tokens and resolve Vikunja projects (and optional usernames) for all users."""
        for user in self.config.vikunja.users:
            if user.name in self._users:
                continue
            client = self._client_factory(user)
            project_name = self.config.vikunja.effective_project_name(user)
            project_id, project_title = client.resolve_project(
                project_name=project_name,
                project_id=user.project_id,
                create_missing=self.config.vikunja.create_missing_projects,
            )
            raw_assignees = user.effective_assignees()
            assignee_ids = client.resolve_assignees(raw_assignees) if raw_assignees else []

            self._users[user.name] = ResolvedUser(
                config=user,
                client=client,
                project_id=project_id,
                project_title=project_title,
                assignee_user_ids=assignee_ids,
            )
            logger.info(
                "Initialized user %r -> Vikunja project %r (id=%d, assignees=%s)",
                user.name,
                project_title,
                project_id,
                assignee_ids,
            )

    def _re_resolve_project(self, resolved: ResolvedUser) -> int:
        project_name = self.config.vikunja.effective_project_name(resolved.config)
        project_id, project_title = resolved.client.resolve_project(
            project_name=project_name,
            project_id=resolved.config.project_id,
            create_missing=self.config.vikunja.create_missing_projects,
        )
        resolved.project_id = project_id
        resolved.project_title = project_title
        return project_id

    def run_once(
        self,
        *,
        dry_run: bool = False,
        today_override: date | None = None,
    ) -> SyncSummary:
        """Execute a single sync pass across all enabled feeds and configured users."""
        if not dry_run and not self._users:
            self.initialize_users()
        if self.llm_extractor is not None:
            self.llm_extractor.begin_cycle()

        tz = ZoneInfo(self.config.polling.timezone)
        today = today_override or datetime.now(tz).date()
        window_end = today + timedelta(days=self.config.polling.lookahead_days)
        rolling_start = today - timedelta(days=self.config.polling.lookback_days)

        user_cutoffs: dict[str, date] = {}
        new_users: set[str] = set()
        for user in self.config.vikunja.users:
            existing_cutoff = self.state.get_user_cutoff(user.name)
            if existing_cutoff is None:
                user_cutoffs[user.name] = today
                new_users.add(user.name)
                logger.info(
                    "First run for user %r: importing homework on or after %s",
                    user.name,
                    today.isoformat(),
                )
            else:
                user_cutoffs[user.name] = existing_cutoff

        # Each user's sync window runs from the later of their first-run cutoff
        # and the rolling lookback start, through the lookahead end. Homework
        # outside it is left alone: not re-processed, updated, or cancelled.
        user_window_starts = {
            name: max(cutoff, rolling_start) for name, cutoff in user_cutoffs.items()
        }

        summary = SyncSummary()

        for feed in self.config.feeds:
            if not feed.enabled:
                continue

            subscribed_users = self.config.users_for_feed(feed.id)
            if not subscribed_users:
                logger.warning("Feed %r has no subscribed users; skipping", feed.id)
                continue

            # Bypass 304 cache if any subscribed user is on their first run or in dry-run mode
            use_cache = not dry_run and not any(u.name in new_users for u in subscribed_users)
            min_window_start = min(user_window_starts[u.name] for u in subscribed_users)
            window_key = f"{min_window_start.isoformat()}/{window_end.isoformat()}"
            cache = self.state.get_feed_cache(feed.id) if use_cache else None
            if cache is not None and cache.window_key != window_key:
                # The window moved since the cached copy was processed (a new day
                # or a config change). Fetch the full feed so events that just
                # entered the lookahead are picked up even if the feed is unchanged.
                logger.debug(
                    "Sync window for feed %r moved to %s; bypassing HTTP cache",
                    feed.id,
                    window_key,
                )
                cache = None
                use_cache = False

            try:
                fetch_res = self.fetcher.fetch(
                    feed.url,
                    etag=cache.etag if cache else None,
                    last_modified=cache.last_modified if cache else None,
                    use_cache=use_cache,
                )
            except Exception as exc:
                msg = f"Failed to fetch feed {feed.id!r}: {exc}"
                logger.error(msg)
                summary.errors.append(msg)
                continue

            if fetch_res.not_modified:
                logger.debug("Feed %r not modified (HTTP 304)", feed.id)
                summary.feeds_skipped_not_modified += 1
                continue

            assert fetch_res.content is not None

            llm_fallbacks_before = self.llm_extractor.fallbacks if self.llm_extractor else 0
            try:
                parsed = parse_ics_homework(
                    fetch_res.content,
                    feed_id=feed.id,
                    fallback_feed_name=feed.name,
                    window_start=min_window_start,
                    window_end=window_end,
                    default_timezone=self.config.polling.timezone,
                    default_due_hour=self.config.vikunja.default_due_hour,
                    extraction_config=self.config.extraction,
                    nlp_extractor=self.nlp_extractor,
                    llm_extractor=self.llm_extractor,
                )
            except Exception as exc:
                msg = f"Failed to parse feed {feed.id!r}: {exc}"
                logger.error(msg)
                summary.errors.append(msg)
                continue

            summary.feeds_processed += 1
            label_title = feed.label or parsed.calendar_name or feed.name

            feed_had_user_error = False
            for user in subscribed_users:
                user_window_start = user_window_starts[user.name]
                user_items = [
                    it for it in parsed.items if it.occurrence_date >= user_window_start
                ]
                try:
                    if dry_run:
                        self._sync_user_feed_dry_run(
                            user=user,
                            feed=feed,
                            label_title=label_title,
                            items=user_items,
                            summary=summary,
                        )
                    else:
                        resolved = self._users[user.name]
                        self._sync_user_feed(
                            resolved=resolved,
                            feed=feed,
                            label_title=label_title,
                            items=user_items,
                            window_start=user_window_start,
                            window_end=window_end,
                            single_event_dates=parsed.single_event_dates,
                            summary=summary,
                        )
                except Exception as exc:
                    feed_had_user_error = True
                    msg = f"Failed syncing feed {feed.id!r} for user {user.name!r}: {exc}"
                    logger.error(msg)
                    summary.errors.append(msg)

            llm_fell_back = (
                self.llm_extractor is not None
                and self.llm_extractor.fallbacks > llm_fallbacks_before
            )
            if llm_fell_back:
                logger.info(
                    "Feed %r used rule-based results for some ambiguous entries; "
                    "it will be re-read next sync to retry the LLM",
                    feed.id,
                )
            if not dry_run and not feed_had_user_error and not llm_fell_back:
                self.state.set_feed_cache(
                    feed.id, fetch_res.etag, fetch_res.last_modified, window_key=window_key
                )

        if not dry_run:
            for user_name in new_users:
                self.state.set_user_cutoff(user_name, user_cutoffs[user_name])

        logger.info(
            "Sync complete: feeds=%d (304=%d) created=%d updated=%d cancelled=%d deleted=%d unchanged=%d errors=%d",
            summary.feeds_processed,
            summary.feeds_skipped_not_modified,
            summary.created,
            summary.updated,
            summary.cancelled,
            summary.deleted,
            summary.unchanged,
            len(summary.errors),
        )
        return summary

    def _sync_user_feed_dry_run(
        self,
        *,
        user: VikunjaUserConfig,
        feed: FeedConfig,
        label_title: str,
        items: list[ExtractedHomework],
        summary: SyncSummary,
    ) -> None:
        for (event_uid, occurrence_key), group in _group_by_occurrence(items).items():
            result, hashes = self._match_occurrence(
                user.name, feed.id, event_uid, occurrence_key, group
            )
            for (item, existing), content_hash in zip(result.pairs, hashes):
                if existing is None:
                    logger.info(
                        "[DRY-RUN] CREATE user=%s project=%s label=%r assignees=%s due=%s title=%r",
                        user.name,
                        self.config.vikunja.effective_project_name(user),
                        label_title,
                        user.effective_assignees(),
                        item.due_date_utc,
                        item.title,
                    )
                    summary.created += 1
                elif existing.status == "deleted_upstream":
                    summary.unchanged += 1
                elif (
                    existing.content_hash != content_hash or existing.status != "active"
                ) and self.config.sync.update_existing_tasks:
                    logger.info(
                        "[DRY-RUN] UPDATE user=%s task_id=%d label=%r due=%s title=%r",
                        user.name,
                        existing.vikunja_task_id,
                        label_title,
                        item.due_date_utc,
                        item.title,
                    )
                    summary.updated += 1
                else:
                    summary.unchanged += 1

    def _sync_user_feed(
        self,
        *,
        resolved: ResolvedUser,
        feed: FeedConfig,
        label_title: str,
        items: list[ExtractedHomework],
        window_start: date,
        window_end: date,
        single_event_dates: dict[str, date] | None = None,
        summary: SyncSummary,
    ) -> None:
        user_name = resolved.config.name
        client = resolved.client
        seen_keys: set[str] = set()
        label_id: int | None = None

        matched: list[tuple[ExtractedHomework, SyncedTaskRecord | None, str]] = []
        for (event_uid, occurrence_key), group in _group_by_occurrence(items).items():
            result, hashes = self._match_occurrence(
                user_name, feed.id, event_uid, occurrence_key, group, client=client
            )
            for (item, existing), content_hash in zip(result.pairs, hashes):
                matched.append((item, existing, content_hash))
                if existing is not None:
                    seen_keys.add(existing.dedupe_key)

        for item, existing, content_hash in matched:
            match_text = normalize_match_text(item.title)

            if existing is None:
                dedupe_key = self._new_dedupe_key(user_name, feed.id, item, match_text)
                seen_keys.add(dedupe_key)
                task = self._create_task_with_project_recovery(resolved, item)
                task_id = int(task["id"])

                # Persist immediately after task creation so a label/assignee API error
                # (e.g. missing token scope) can never cause duplicate tasks on the next poll.
                self.state.upsert_synced_task(
                    dedupe_key=dedupe_key,
                    user_name=user_name,
                    feed_id=feed.id,
                    event_uid=item.event_uid,
                    occurrence_key=item.occurrence_key,
                    occurrence_date=item.occurrence_date,
                    item_index=item.item_index,
                    content_hash=content_hash,
                    vikunja_project_id=resolved.project_id,
                    vikunja_task_id=task_id,
                    status="active",
                    match_text=match_text,
                )

                try:
                    if label_id is None:
                        label_id = client.ensure_label(label_title, hex_color=feed.label_color)
                    client.attach_label(task_id, label_id)
                except Exception as exc:
                    logger.warning(
                        "Created task #%d (user=%s), but failed to attach label %r: %s",
                        task_id,
                        user_name,
                        label_title,
                        exc,
                    )

                for uid in resolved.assignee_user_ids:
                    try:
                        client.assign_user(task_id, uid)
                    except Exception as exc:
                        logger.warning(
                            "Created task #%d (user=%s), but failed to assign user_id=%d: %s",
                            task_id,
                            user_name,
                            uid,
                            exc,
                        )

                logger.info(
                    "Created task #%d for user=%s project=%r label=%r title=%r",
                    task_id,
                    user_name,
                    resolved.project_title,
                    label_title,
                    item.title,
                )
                summary.created += 1
                continue

            # Remember the item's current wording and position so the next sync
            # matches against what the teacher has now, not what they had first.
            self.state.update_match_info(existing.dedupe_key, match_text, item.item_index)

            if existing.status == "deleted_upstream":
                summary.unchanged += 1
                continue

            if existing.content_hash == content_hash and existing.status == "active":
                summary.unchanged += 1
                continue

            if not self.config.sync.update_existing_tasks:
                summary.unchanged += 1
                continue

            self._update_existing_task(
                resolved=resolved,
                existing=existing,
                item=item,
                content_hash=content_hash,
                summary=summary,
            )

        # Detect homework items removed or cancelled by the teacher within the
        # active window. Anything outside the window is left alone.
        active_records = self.state.get_active_tasks_for_user_feed(
            user_name, feed.id, min_occurrence_date=window_start
        )
        for rec in active_records:
            rec_date = date.fromisoformat(rec.occurrence_date)
            if rec_date > window_end:
                continue
            if rec.dedupe_key in seen_keys:
                continue
            if rec.occurrence_key == "single" and single_event_dates:
                moved_to = single_event_dates.get(rec.event_uid)
                if moved_to is not None and not (window_start <= moved_to <= window_end):
                    # The event still exists but was rescheduled outside the
                    # window; it will be matched again once it is back inside.
                    continue
            self._handle_removed_task(resolved=resolved, record=rec, summary=summary)

    def _match_occurrence(
        self,
        user_name: str,
        feed_id: str,
        event_uid: str,
        occurrence_key: str,
        items: list[ExtractedHomework],
        *,
        client: VikunjaClient | None = None,
    ) -> tuple[MatchResult, list[str]]:
        records = self.state.get_tasks_for_occurrence(
            user_name, feed_id, event_uid, occurrence_key
        )
        if client is not None and any(r.match_text is None for r in records):
            records = self._backfill_match_text(client, records)
        hashes = [
            compute_content_hash(it.title, it.due_date_utc, it.description) for it in items
        ]
        return match_items_to_records(items, records, hashes), hashes

    def _backfill_match_text(
        self,
        client: VikunjaClient,
        records: list[SyncedTaskRecord],
    ) -> list[SyncedTaskRecord]:
        """One-time upgrade step for rows synced before content matching existed.

        Those rows only know their bullet position, so read the task's title back
        from Vikunja. That lets the first sync after an upgrade match by content
        even if the teacher shuffled bullets since the last sync. Rows whose task
        is gone keep a NULL match_text and fall back to bullet position.
        """
        out: list[SyncedTaskRecord] = []
        for rec in records:
            if rec.match_text is None:
                try:
                    task = client.get_task(rec.vikunja_task_id)
                except Exception as exc:
                    logger.warning(
                        "Could not read task #%d to backfill its title: %s",
                        rec.vikunja_task_id,
                        exc,
                    )
                    task = None
                if task is not None:
                    title = str(task.get("title", "")).removeprefix("[Cancelled] ")
                    text = normalize_match_text(title)
                    if text:
                        self.state.update_match_info(rec.dedupe_key, text, rec.item_index)
                        rec = replace(rec, match_text=text)
            out.append(rec)
        return out

    def _new_dedupe_key(
        self,
        user_name: str,
        feed_id: str,
        item: ExtractedHomework,
        match_text: str,
    ) -> str:
        base = f"text:{match_text}"
        n = 1
        while True:
            discriminator = base if n == 1 else f"{base}#{n}"
            key = compute_dedupe_key(
                user_name, feed_id, item.event_uid, item.occurrence_key, discriminator
            )
            if self.state.get_synced_task(key) is None:
                return key
            n += 1

    def _create_task_with_project_recovery(
        self,
        resolved: ResolvedUser,
        item: ExtractedHomework,
    ) -> dict:
        try:
            return resolved.client.create_task(
                resolved.project_id,
                title=item.title,
                description=item.description,
                due_date=item.due_date_utc,
            )
        except VikunjaAPIError as exc:
            if exc.status_code == 404:
                logger.warning(
                    "Project %d returned 404 for user %r; re-resolving project",
                    resolved.project_id,
                    resolved.config.name,
                )
                new_id = self._re_resolve_project(resolved)
                return resolved.client.create_task(
                    new_id,
                    title=item.title,
                    description=item.description,
                    due_date=item.due_date_utc,
                )
            raise

    def _update_existing_task(
        self,
        *,
        resolved: ResolvedUser,
        existing: SyncedTaskRecord,
        item: ExtractedHomework,
        content_hash: str,
        summary: SyncSummary,
    ) -> None:
        client = resolved.client
        current = client.get_task(existing.vikunja_task_id)
        if current is None:
            logger.warning(
                "Task #%d for user %r no longer exists in Vikunja; marking deleted_upstream",
                existing.vikunja_task_id,
                resolved.config.name,
            )
            self.state.mark_task_status(existing.dedupe_key, "deleted_upstream")
            summary.unchanged += 1
            return

        if current.get("done") and not self.config.sync.update_completed_tasks:
            logger.info(
                "Skipping update for completed task #%d (user=%s)",
                existing.vikunja_task_id,
                resolved.config.name,
            )
            summary.unchanged += 1
            return

        # Vikunja v1 POST /tasks/{id} replaces the full object; merge into fetched task
        merged = dict(current)
        merged["title"] = item.title
        merged["description"] = item.description
        merged["due_date"] = item.due_date_utc

        client.update_task(existing.vikunja_task_id, merged)
        self.state.upsert_synced_task(
            dedupe_key=existing.dedupe_key,
            user_name=existing.user_name,
            feed_id=existing.feed_id,
            event_uid=item.event_uid,
            occurrence_key=item.occurrence_key,
            occurrence_date=item.occurrence_date,
            item_index=item.item_index,
            content_hash=content_hash,
            vikunja_project_id=existing.vikunja_project_id,
            vikunja_task_id=existing.vikunja_task_id,
            status="active",
            match_text=normalize_match_text(item.title),
        )
        logger.info(
            "Updated task #%d for user=%s title=%r due=%s",
            existing.vikunja_task_id,
            resolved.config.name,
            item.title,
            item.due_date_utc,
        )
        summary.updated += 1

    def _handle_removed_task(
        self,
        *,
        resolved: ResolvedUser,
        record: SyncedTaskRecord,
        summary: SyncSummary,
    ) -> None:
        policy = self.config.sync.on_removed_homework
        if policy == "ignore":
            return

        client = resolved.client
        if policy == "delete":
            client.delete_task(record.vikunja_task_id)
            self.state.delete_synced_task(record.dedupe_key)
            logger.info(
                "Deleted removed homework task #%d for user=%s",
                record.vikunja_task_id,
                resolved.config.name,
            )
            summary.deleted += 1
            return

        # Default: mark_cancelled
        current = client.get_task(record.vikunja_task_id)
        if current is None:
            self.state.mark_task_status(record.dedupe_key, "deleted_upstream")
            return

        if current.get("done") and not self.config.sync.update_completed_tasks:
            self.state.mark_task_status(record.dedupe_key, "cancelled")
            return

        merged = dict(current)
        title = str(merged.get("title", ""))
        if not title.startswith("[Cancelled] "):
            merged["title"] = f"[Cancelled] {title}"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        desc = str(merged.get("description", ""))
        note = f"\n\n[ics-hw-sync {now_utc}] Homework removed or cancelled on source calendar."
        if "Homework removed or cancelled on source calendar." not in desc:
            merged["description"] = desc + note

        client.update_task(record.vikunja_task_id, merged)
        self.state.mark_task_status(record.dedupe_key, "cancelled")
        logger.info(
            "Marked task #%d as [Cancelled] for user=%s",
            record.vikunja_task_id,
            resolved.config.name,
        )
        summary.cancelled += 1
