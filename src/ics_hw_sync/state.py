"""SQLite persistence for per-user cutoffs, synced tasks, and HTTP feed caches."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class SyncedTaskRecord:
    dedupe_key: str
    user_name: str
    feed_id: str
    event_uid: str
    occurrence_key: str
    occurrence_date: str
    item_index: int
    content_hash: str
    vikunja_project_id: int
    vikunja_task_id: int
    status: str
    created_at: str
    updated_at: str
    # Normalized item title used to match items across syncs. NULL for rows
    # written before content matching existed; backfilled on their next sync.
    match_text: str | None = None


@dataclass(frozen=True)
class FeedCacheRecord:
    feed_id: str
    etag: str | None
    last_modified: str | None
    # The sync window the cached copy was processed for. When the window has
    # moved (a new day, or a config change), the cache is bypassed once so
    # events newly entering the window are picked up even if the feed itself
    # didn't change. NULL for rows written before the rolling window existed.
    window_key: str | None = None


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_state (
    user_name      TEXT PRIMARY KEY,
    cutoff_date    TEXT NOT NULL,
    initialized_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS synced_tasks (
    dedupe_key         TEXT PRIMARY KEY,
    user_name          TEXT NOT NULL,
    feed_id            TEXT NOT NULL,
    event_uid          TEXT NOT NULL,
    occurrence_key     TEXT NOT NULL,
    occurrence_date    TEXT NOT NULL,
    item_index         INTEGER NOT NULL,
    content_hash       TEXT NOT NULL,
    vikunja_project_id INTEGER NOT NULL,
    vikunja_task_id    INTEGER NOT NULL,
    status             TEXT NOT NULL DEFAULT 'active',
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    match_text         TEXT
);

CREATE INDEX IF NOT EXISTS idx_synced_tasks_event
    ON synced_tasks (user_name, feed_id, event_uid, occurrence_key);

CREATE INDEX IF NOT EXISTS idx_synced_tasks_user_feed
    ON synced_tasks (user_name, feed_id, status);

CREATE TABLE IF NOT EXISTS feed_cache (
    feed_id       TEXT PRIMARY KEY,
    etag          TEXT,
    last_modified TEXT,
    updated_at    TEXT NOT NULL,
    window_key    TEXT
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    model      TEXT NOT NULL,
    text_hash  TEXT NOT NULL,
    vector     BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (model, text_hash)
);

CREATE TABLE IF NOT EXISTS clean_examples (
    feed_id    TEXT NOT NULL,
    model      TEXT NOT NULL,
    text_hash  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (feed_id, model, text_hash)
);

CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key   TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StateStore:
    """Thin SQLite wrapper for durable sync state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(synced_tasks)").fetchall()
        }
        if "match_text" not in cols:
            self._conn.execute("ALTER TABLE synced_tasks ADD COLUMN match_text TEXT")
        cache_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(feed_cache)").fetchall()
        }
        if "window_key" not in cache_cols:
            self._conn.execute("ALTER TABLE feed_cache ADD COLUMN window_key TEXT")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # --- Per-user first-run cutoff (a floor under the rolling sync window) ---

    def get_user_cutoff(self, user_name: str) -> date | None:
        row = self._conn.execute(
            "SELECT cutoff_date FROM user_state WHERE user_name = ?",
            (user_name,),
        ).fetchone()
        if row is None:
            return None
        return date.fromisoformat(row["cutoff_date"])

    def set_user_cutoff(self, user_name: str, cutoff_date: date) -> None:
        now = _utc_now_iso()
        self._conn.execute(
            """
            INSERT INTO user_state (user_name, cutoff_date, initialized_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_name) DO NOTHING
            """,
            (user_name, cutoff_date.isoformat(), now),
        )
        self._conn.commit()

    # --- Synced tasks ---

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SyncedTaskRecord:
        return SyncedTaskRecord(
            dedupe_key=row["dedupe_key"],
            user_name=row["user_name"],
            feed_id=row["feed_id"],
            event_uid=row["event_uid"],
            occurrence_key=row["occurrence_key"],
            occurrence_date=row["occurrence_date"],
            item_index=row["item_index"],
            content_hash=row["content_hash"],
            vikunja_project_id=row["vikunja_project_id"],
            vikunja_task_id=row["vikunja_task_id"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            match_text=row["match_text"],
        )

    def get_synced_task(self, dedupe_key: str) -> SyncedTaskRecord | None:
        row = self._conn.execute(
            "SELECT * FROM synced_tasks WHERE dedupe_key = ?",
            (dedupe_key,),
        ).fetchone()
        return self._row_to_record(row) if row else None

    def get_tasks_for_occurrence(
        self,
        user_name: str,
        feed_id: str,
        event_uid: str,
        occurrence_key: str,
    ) -> list[SyncedTaskRecord]:
        """All records (any status) for one event occurrence, oldest first."""
        rows = self._conn.execute(
            """
            SELECT * FROM synced_tasks
            WHERE user_name = ? AND feed_id = ? AND event_uid = ? AND occurrence_key = ?
            ORDER BY created_at, item_index, rowid
            """,
            (user_name, feed_id, event_uid, occurrence_key),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_active_tasks_for_user_feed(
        self,
        user_name: str,
        feed_id: str,
        min_occurrence_date: date,
    ) -> list[SyncedTaskRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM synced_tasks
            WHERE user_name = ? AND feed_id = ? AND status = 'active'
              AND occurrence_date >= ?
            """,
            (user_name, feed_id, min_occurrence_date.isoformat()),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def upsert_synced_task(
        self,
        *,
        dedupe_key: str,
        user_name: str,
        feed_id: str,
        event_uid: str,
        occurrence_key: str,
        occurrence_date: date,
        item_index: int,
        content_hash: str,
        vikunja_project_id: int,
        vikunja_task_id: int,
        status: str = "active",
        match_text: str | None = None,
    ) -> None:
        now = _utc_now_iso()
        self._conn.execute(
            """
            INSERT INTO synced_tasks (
                dedupe_key, user_name, feed_id, event_uid, occurrence_key,
                occurrence_date, item_index, content_hash,
                vikunja_project_id, vikunja_task_id, status, created_at, updated_at,
                match_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dedupe_key) DO UPDATE SET
                occurrence_date = excluded.occurrence_date,
                item_index = excluded.item_index,
                match_text = COALESCE(excluded.match_text, synced_tasks.match_text),
                content_hash = excluded.content_hash,
                vikunja_project_id = excluded.vikunja_project_id,
                vikunja_task_id = excluded.vikunja_task_id,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                dedupe_key,
                user_name,
                feed_id,
                event_uid,
                occurrence_key,
                occurrence_date.isoformat(),
                item_index,
                content_hash,
                vikunja_project_id,
                vikunja_task_id,
                status,
                now,
                now,
                match_text,
            ),
        )
        self._conn.commit()

    def update_match_info(self, dedupe_key: str, match_text: str, item_index: int) -> None:
        """Record an item's current text and position without touching anything else."""
        self._conn.execute(
            """
            UPDATE synced_tasks SET match_text = ?, item_index = ?
            WHERE dedupe_key = ? AND (match_text IS NOT ? OR item_index != ?)
            """,
            (match_text, item_index, dedupe_key, match_text, item_index),
        )
        self._conn.commit()

    def mark_task_status(self, dedupe_key: str, status: str) -> None:
        self._conn.execute(
            "UPDATE synced_tasks SET status = ?, updated_at = ? WHERE dedupe_key = ?",
            (status, _utc_now_iso(), dedupe_key),
        )
        self._conn.commit()

    def delete_synced_task(self, dedupe_key: str) -> None:
        self._conn.execute(
            "DELETE FROM synced_tasks WHERE dedupe_key = ?",
            (dedupe_key,),
        )
        self._conn.commit()

    # --- HTTP feed cache ---

    def get_feed_cache(self, feed_id: str) -> FeedCacheRecord | None:
        row = self._conn.execute(
            "SELECT feed_id, etag, last_modified, window_key FROM feed_cache WHERE feed_id = ?",
            (feed_id,),
        ).fetchone()
        if row is None:
            return None
        return FeedCacheRecord(
            feed_id=row["feed_id"],
            etag=row["etag"],
            last_modified=row["last_modified"],
            window_key=row["window_key"],
        )

    def set_feed_cache(
        self,
        feed_id: str,
        etag: str | None,
        last_modified: str | None,
        window_key: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO feed_cache (feed_id, etag, last_modified, updated_at, window_key)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(feed_id) DO UPDATE SET
                etag = excluded.etag,
                last_modified = excluded.last_modified,
                updated_at = excluded.updated_at,
                window_key = excluded.window_key
            """,
            (feed_id, etag, last_modified, _utc_now_iso(), window_key),
        )
        self._conn.commit()

    # --- Local LLM extraction cache (keyed by a hash of model + prompt + description) ---

    def get_llm_cache(self, cache_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT result_json FROM llm_cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        return row["result_json"] if row else None

    def set_llm_cache(self, cache_key: str, model: str, result_json: str) -> None:
        self._conn.execute(
            """
            INSERT INTO llm_cache (cache_key, model, result_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                model = excluded.model,
                result_json = excluded.result_json,
                created_at = excluded.created_at
            """,
            (cache_key, model, result_json, _utc_now_iso()),
        )
        self._conn.commit()

    # --- Embeddings for the novelty check ---

    def get_embedding(self, model: str, text_hash: str) -> bytes | None:
        row = self._conn.execute(
            "SELECT vector FROM embedding_cache WHERE model = ? AND text_hash = ?",
            (model, text_hash),
        ).fetchone()
        return bytes(row["vector"]) if row else None

    def set_embedding(self, model: str, text_hash: str, vector: bytes) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO embedding_cache (model, text_hash, vector, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (model, text_hash, vector, _utc_now_iso()),
        )
        self._conn.commit()

    def add_clean_example(
        self, feed_id: str, model: str, text_hash: str, max_examples: int
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO clean_examples (feed_id, model, text_hash, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(feed_id, model, text_hash) DO UPDATE SET created_at = excluded.created_at
            """,
            (feed_id, model, text_hash, _utc_now_iso()),
        )
        self._conn.execute(
            """
            DELETE FROM clean_examples
            WHERE feed_id = ? AND model = ? AND rowid NOT IN (
                SELECT rowid FROM clean_examples
                WHERE feed_id = ? AND model = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
            )
            """,
            (feed_id, model, feed_id, model, max_examples),
        )
        self._conn.commit()

    def get_clean_example_vectors(self, feed_id: str, model: str) -> list[bytes]:
        rows = self._conn.execute(
            """
            SELECT e.vector FROM clean_examples c
            JOIN embedding_cache e ON e.model = c.model AND e.text_hash = c.text_hash
            WHERE c.feed_id = ? AND c.model = ?
            """,
            (feed_id, model),
        ).fetchall()
        return [bytes(r["vector"]) for r in rows]
