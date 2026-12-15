"""End-to-end sync engine tests with a mocked Vikunja API v1 server."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx

from ics_hw_sync.config import AppConfig
from ics_hw_sync.fetcher import FetchResult, ICSFetcher
from ics_hw_sync.state import StateStore
from ics_hw_sync.sync import SyncEngine
from ics_hw_sync.vikunja import VikunjaClient


class FakeVikunjaServer:
    """In-memory Vikunja API v1 simulator scoped by bearer token."""

    def __init__(self) -> None:
        self._next_id = 100
        self.projects: dict[str, list[dict[str, Any]]] = {}
        self.labels: dict[str, list[dict[str, Any]]] = {}
        self.users_by_token: dict[str, dict[str, Any]] = {}
        self.all_users: list[dict[str, Any]] = []
        self.tasks: dict[int, dict[str, Any]] = {}
        self.task_labels: dict[int, list[int]] = {}
        self.task_assignees: dict[int, list[int]] = {}

    def add_user(self, username: str, *, token: str | None = None, user_id: int | None = None) -> int:
        uid = user_id or self._alloc_id()
        u = {"id": uid, "username": username}
        self.all_users.append(u)
        if token:
            self.users_by_token[token] = u
        return uid

    def add_project(self, token: str, title: str, *, project_id: int | None = None) -> int:
        pid = project_id or self._alloc_id()
        self.projects.setdefault(token, []).append(
            {"id": pid, "title": title, "is_archived": False}
        )
        return pid

    def _alloc_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def make_client(self, base_url: str, token: str) -> VikunjaClient:
        transport = httpx.MockTransport(self._handle)
        http_client = httpx.Client(
            transport=transport,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        return VikunjaClient(base_url=base_url, api_token=token, client=http_client)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        path = request.url.path.removeprefix("/api/v1")
        body = json.loads(request.content.decode("utf-8")) if request.content else {}

        # GET /user
        if request.method == "GET" and path == "/user":
            u = self.users_by_token.get(token)
            if not u:
                return httpx.Response(404, json={"message": "User not found"})
            return httpx.Response(200, json=u)

        # GET /users
        if request.method == "GET" and path == "/users":
            q = (request.url.params.get("s") or "").lower()
            matches = [u for u in self.all_users if q in u["username"].lower()]
            return httpx.Response(200, json=matches)

        # GET /projects
        if request.method == "GET" and path == "/projects":
            q = (request.url.params.get("s") or "").lower()
            projs = [
                p for p in self.projects.get(token, []) if q in p["title"].lower()
            ]
            return httpx.Response(200, json=projs)

        # PUT /projects
        if request.method == "PUT" and path == "/projects":
            pid = self.add_project(token, body["title"])
            return httpx.Response(200, json={"id": pid, "title": body["title"]})

        # GET /labels
        if request.method == "GET" and path == "/labels":
            q = (request.url.params.get("s") or "").lower()
            lbls = [
                l for l in self.labels.get(token, []) if q in l["title"].lower()
            ]
            return httpx.Response(200, json=lbls)

        # PUT /labels
        if request.method == "PUT" and path == "/labels":
            lid = self._alloc_id()
            lbl = {"id": lid, "title": body["title"], "hex_color": body.get("hex_color", "")}
            self.labels.setdefault(token, []).append(lbl)
            return httpx.Response(200, json=lbl)

        # PUT /projects/{id}/tasks
        if request.method == "PUT" and path.startswith("/projects/") and path.endswith("/tasks"):
            pid = int(path.split("/")[2])
            tid = self._alloc_id()
            task = {
                "id": tid,
                "project_id": pid,
                "title": body["title"],
                "description": body.get("description", ""),
                "due_date": body.get("due_date", ""),
                "done": False,
                "priority": 0,
                "bucket_id": 7,
            }
            self.tasks[tid] = task
            self.task_labels[tid] = []
            self.task_assignees[tid] = []
            return httpx.Response(200, json=task)

        # PUT /tasks/{id}/labels
        if request.method == "PUT" and path.startswith("/tasks/") and path.endswith("/labels"):
            tid = int(path.split("/")[2])
            lid = int(body["label_id"])
            if lid not in self.task_labels[tid]:
                self.task_labels[tid].append(lid)
            return httpx.Response(200, json={"label_id": lid})

        # PUT /tasks/{id}/assignees
        if request.method == "PUT" and path.startswith("/tasks/") and path.endswith("/assignees"):
            tid = int(path.split("/")[2])
            uid = int(body["user_id"])
            if uid not in self.task_assignees[tid]:
                self.task_assignees[tid].append(uid)
            return httpx.Response(200, json={"user_id": uid})

        # GET /tasks/{id}
        if request.method == "GET" and path.startswith("/tasks/"):
            tid = int(path.split("/")[2])
            if tid not in self.tasks:
                return httpx.Response(404, json={"message": "Not found"})
            return httpx.Response(200, json=self.tasks[tid])

        # POST /tasks/{id}
        if request.method == "POST" and path.startswith("/tasks/"):
            tid = int(path.split("/")[2])
            if tid not in self.tasks:
                return httpx.Response(404, json={"message": "Not found"})
            self.tasks[tid] = dict(body, id=tid)
            return httpx.Response(200, json=self.tasks[tid])

        # DELETE /tasks/{id}
        if request.method == "DELETE" and path.startswith("/tasks/"):
            tid = int(path.split("/")[2])
            self.tasks.pop(tid, None)
            self.task_labels.pop(tid, None)
            return httpx.Response(200, json={"message": "deleted"})

        return httpx.Response(404, json={"message": f"Unhandled {request.method} {path}"})


class StaticFetcher(ICSFetcher):
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        return FetchResult(not_modified=False, content=self.payloads[url])

    def close(self) -> None:
        pass


def _make_ics(events: list[tuple[str, str, str, str]], cal_name: str = "Science Homework Calendar") -> bytes:
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"X-WR-CALNAME:{cal_name}",
        "X-WR-TIMEZONE:America/Chicago",
    ]
    for uid, yyyymmdd, summary, desc in events:
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTART;VALUE=DATE:{yyyymmdd}",
                f"SUMMARY:{summary}",
                f"DESCRIPTION:{desc}",
                "END:VEVENT",
            ]
        )
    lines.append("END:VCALENDAR")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def _make_config(on_removed: str = "mark_cancelled") -> AppConfig:
    return AppConfig.model_validate(
        {
            "polling": {"timezone": "America/Chicago", "lookahead_days": 30},
            "state": {"db_path": ":memory:"},
            "sync": {
                "update_existing_tasks": True,
                "update_completed_tasks": False,
                "on_removed_homework": on_removed,
            },
            "vikunja": {
                "url": "https://vikunja.local",
                "default_project_name": "Homework",
                "create_missing_projects": True,
                "default_due_hour": 18,
                "users": [
                    {
                        "name": "alex",
                        "api_token": "tk_alex",
                        "project_name": "Alex HW",
                        "assignees": ["alex", "parent"],
                    },
                    {
                        "name": "jordan",
                        "api_token": "tk_jordan",
                        "assignees": ["self"],
                    },
                ],
            },
            "feeds": [
                {
                    "id": "science",
                    "name": "Science",
                    "url": "https://cal.local/science.ics",
                    "enabled": True,
                }
            ],
        }
    )


def test_first_run_per_user_projects_labels_and_updates() -> None:
    server = FakeVikunjaServer()
    alex_uid = server.add_user("alex", token="tk_alex")
    jordan_uid = server.add_user("jordan", token="tk_jordan")
    parent_uid = server.add_user("parent")
    alex_pid = server.add_project("tk_alex", "Alex HW")
    # jordan has no project yet -> create_missing_projects=True should create "Homework"

    feed_url = "https://cal.local/science.ics"
    fetcher = StaticFetcher(
        {
            feed_url: _make_ics(
                [
                    ("ev-past", "20261115", "Old Lab", "HW: Old worksheet"),
                    ("ev-1", "20261202", "Chemistry", "In class lab\\n\\nHomework - Read ch 3"),
                ]
            )
        }
    )

    cfg = _make_config()
    with StateStore(":memory:") as state:
        engine = SyncEngine(
            cfg,
            state,
            fetcher=fetcher,
            client_factory=lambda u: server.make_client(cfg.vikunja.url, cfg.vikunja.effective_token(u)),
        )

        # 1) First run on 2026-12-01: past event ignored, current/future imported for BOTH users
        s1 = engine.run_once(today_override=date(2026, 12, 1))
        assert s1.created == 2
        assert s1.errors == []
        assert len(server.tasks) == 2

        # Verify separate projects + calendar name label attached to each task
        alex_tasks = [t for t in server.tasks.values() if t["project_id"] == alex_pid]
        jordan_tasks = [t for t in server.tasks.values() if t["project_id"] != alex_pid]
        assert len(alex_tasks) == 1
        assert len(jordan_tasks) == 1
        assert alex_tasks[0]["title"] == "Read ch 3"

        alex_label_ids = server.task_labels[alex_tasks[0]["id"]]
        assert len(alex_label_ids) == 1
        assert server.labels["tk_alex"][0]["title"] == "Science Homework Calendar"

        # Verify assignees attached (Alex has ["alex", "parent"]; Jordan has ["self"])
        assert server.task_assignees[alex_tasks[0]["id"]] == [alex_uid, parent_uid]
        assert server.task_assignees[jordan_tasks[0]["id"]] == [jordan_uid]

        # 2) Second identical run is a no-op
        s2 = engine.run_once(today_override=date(2026, 12, 1))
        assert s2.created == 0
        assert s2.updated == 0
        assert s2.unchanged == 2

        # 3) Teacher edits event description AND moves date from Dec 2 -> Dec 4
        #    Meanwhile, Alex marks their task done & sets priority=3 on Jordan's task
        server.tasks[alex_tasks[0]["id"]]["done"] = True
        server.tasks[jordan_tasks[0]["id"]]["priority"] = 3

        fetcher.payloads[feed_url] = _make_ics(
            [
                ("ev-past", "20261115", "Old Lab", "HW: Old worksheet"),
                ("ev-1", "20261204", "Chemistry", "Homework - Read ch 3 and 4"),
            ]
        )
        s3 = engine.run_once(today_override=date(2026, 12, 1))
        assert s3.created == 0
        assert s3.updated == 1  # Jordan updated; Alex skipped because done=True
        assert server.tasks[alex_tasks[0]["id"]]["title"] == "Read ch 3"
        assert server.tasks[jordan_tasks[0]["id"]]["title"] == "Read ch 3 and 4"
        assert server.tasks[jordan_tasks[0]["id"]]["priority"] == 3  # preserved!
        assert server.tasks[jordan_tasks[0]["id"]]["due_date"] == "2026-12-05T00:00:00Z"

        # 4) Teacher changes event to "Homework - No homework." -> marks Jordan's task [Cancelled]
        fetcher.payloads[feed_url] = _make_ics(
            [
                ("ev-1", "20261204", "Chemistry", "Homework - No homework."),
            ]
        )
        s4 = engine.run_once(today_override=date(2026, 12, 1))
        assert s4.cancelled == 1
        assert server.tasks[jordan_tasks[0]["id"]]["title"] == "[Cancelled] Read ch 3 and 4"
        # Alex's completed task was untouched
        assert server.tasks[alex_tasks[0]["id"]]["title"] == "Read ch 3"


def test_label_or_assignee_failure_does_not_create_duplicates() -> None:
    """If attach_label or assign_user fails with 401/403 after task creation, state must still be saved."""

    class FailingExtrasServer(FakeVikunjaServer):
        def _handle(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path.removeprefix("/api/v1")
            if request.method == "PUT" and (
                path.endswith("/labels") or path.endswith("/assignees")
            ):
                return httpx.Response(401, json={"code": 11, "message": "missing scope"})
            return super()._handle(request)

    server = FailingExtrasServer()
    server.add_user("alex", token="tk_alex")
    server.add_user("jordan", token="tk_jordan")
    server.add_user("parent")
    server.add_project("tk_alex", "Alex HW")

    feed_url = "https://cal.local/science.ics"
    fetcher = StaticFetcher(
        {
            feed_url: _make_ics(
                [("ev-1", "20261202", "Chemistry", "Homework - Read ch 3")]
            )
        }
    )

    cfg = _make_config()
    with StateStore(":memory:") as state:
        engine = SyncEngine(
            cfg,
            state,
            fetcher=fetcher,
            client_factory=lambda u: server.make_client(
                cfg.vikunja.url, cfg.vikunja.effective_token(u)
            ),
        )

        s1 = engine.run_once(today_override=date(2026, 12, 1))
        assert s1.created == 2
        assert len(server.tasks) == 2

        # Second poll must NOT create duplicates even though label/assignee calls failed
        s2 = engine.run_once(today_override=date(2026, 12, 1))
        assert s2.created == 0
        assert s2.unchanged == 2
        assert len(server.tasks) == 2


# --- Content-based matching: bullets added, removed, reordered, or edited ---

FEED_URL = "https://cal.local/science.ics"


def _bullets(*titles: str) -> bytes:
    desc = "Homework:" + "".join(f"\\n- {t}" for t in titles)
    return _make_ics([("ev-1", "20261202", "Class", desc)])


def _single_user_config(on_removed: str = "mark_cancelled") -> AppConfig:
    cfg = _make_config(on_removed)
    data = cfg.model_dump()
    data["vikunja"]["users"] = [data["vikunja"]["users"][0]]  # alex only
    return AppConfig.model_validate(data)


class _Harness:
    def __init__(self, state: StateStore, *titles: str, on_removed: str = "mark_cancelled") -> None:
        self.server = FakeVikunjaServer()
        self.server.add_user("alex", token="tk_alex")
        self.server.add_user("parent")
        self.server.add_project("tk_alex", "Alex HW")
        self.fetcher = StaticFetcher({FEED_URL: _bullets(*titles)})
        cfg = _single_user_config(on_removed)
        self.engine = SyncEngine(
            cfg,
            state,
            fetcher=self.fetcher,
            client_factory=lambda u: self.server.make_client(
                cfg.vikunja.url, cfg.vikunja.effective_token(u)
            ),
        )

    def run(self, *titles: str):
        if titles:
            self.fetcher.payloads[FEED_URL] = _bullets(*titles)
        summary = self.engine.run_once(today_override=date(2026, 12, 1))
        assert summary.errors == []
        return summary

    def task_ids_by_title(self) -> dict[str, int]:
        return {t["title"]: tid for tid, t in self.server.tasks.items()}


def test_bullet_inserted_at_top_creates_only_the_new_task() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Math worksheet", "Reading log")
        h.run()
        before = h.task_ids_by_title()
        assert set(before) == {"Math worksheet", "Reading log"}

        s = h.run("Spelling test", "Math worksheet", "Reading log")
        assert s.created == 1
        assert s.cancelled == 0
        after = h.task_ids_by_title()
        assert set(after) == {"Spelling test", "Math worksheet", "Reading log"}
        # The original tasks kept their identity and their titles
        assert after["Math worksheet"] == before["Math worksheet"]
        assert after["Reading log"] == before["Reading log"]

        # A further poll with the same content is a no-op
        s = h.run()
        assert (s.created, s.updated, s.cancelled) == (0, 0, 0)
        assert s.unchanged == 3


def test_bullet_removed_cancels_only_that_task() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Spelling test", "Math worksheet", "Reading log")
        h.run()
        before = h.task_ids_by_title()

        s = h.run("Math worksheet", "Reading log")
        assert s.created == 0
        assert s.cancelled == 1
        assert h.server.tasks[before["Spelling test"]]["title"] == "[Cancelled] Spelling test"
        assert h.server.tasks[before["Math worksheet"]]["title"] == "Math worksheet"
        assert h.server.tasks[before["Reading log"]]["title"] == "Reading log"
        assert len(h.server.tasks) == 3


def test_bullets_reordered_changes_nothing() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Math worksheet", "Reading log", "Spelling test")
        h.run()
        before = h.task_ids_by_title()

        s = h.run("Spelling test", "Math worksheet", "Reading log")
        assert (s.created, s.cancelled) == (0, 0)
        assert h.task_ids_by_title() == before


def test_minor_edit_updates_existing_task() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Math worksheet p. 12", "Reading log")
        h.run()
        before = h.task_ids_by_title()

        # Teacher fixes a page number and moves the bullet to the top
        s = h.run("Reading log", "Math worksheet p. 12-14")
        assert (s.created, s.cancelled) == (0, 0)
        tid = before["Math worksheet p. 12"]
        assert h.server.tasks[tid]["title"] == "Math worksheet p. 12-14"
        assert h.server.tasks[before["Reading log"]]["title"] == "Reading log"

        # A later edit is matched against the latest wording
        s = h.run("Reading log", "Math worksheet pages 12-14")
        assert (s.created, s.cancelled) == (0, 0)
        assert h.server.tasks[tid]["title"] == "Math worksheet pages 12-14"


def test_insert_and_remove_together_does_not_shift_completed_task() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Math worksheet", "Reading log")
        h.run()
        before = h.task_ids_by_title()
        h.server.tasks[before["Math worksheet"]]["done"] = True

        s = h.run("Science poster", "Math worksheet")
        assert s.created == 1
        assert s.cancelled == 1
        assert h.server.tasks[before["Math worksheet"]]["title"] == "Math worksheet"
        assert h.server.tasks[before["Reading log"]]["title"] == "[Cancelled] Reading log"
        assert "Science poster" in h.task_ids_by_title()


def test_removed_bullet_restored_reuses_cancelled_task() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Math worksheet", "Reading log")
        h.run()
        before = h.task_ids_by_title()

        h.run("Math worksheet")
        assert h.server.tasks[before["Reading log"]]["title"] == "[Cancelled] Reading log"

        s = h.run("Math worksheet", "Reading log")
        assert s.created == 0
        assert h.server.tasks[before["Reading log"]]["title"] == "Reading log"
        assert len(h.server.tasks) == 2


def test_duplicate_titles_in_one_event_get_separate_tasks() -> None:
    with StateStore(":memory:") as state:
        h = _Harness(state, "Practice", "Practice")
        s = h.run()
        assert s.created == 2
        s = h.run()
        assert (s.created, s.unchanged) == (0, 2)


LEGACY_SCHEMA = """
CREATE TABLE synced_tasks (
    dedupe_key TEXT PRIMARY KEY, user_name TEXT NOT NULL, feed_id TEXT NOT NULL,
    event_uid TEXT NOT NULL, occurrence_key TEXT NOT NULL, occurrence_date TEXT NOT NULL,
    item_index INTEGER NOT NULL, content_hash TEXT NOT NULL,
    vikunja_project_id INTEGER NOT NULL, vikunja_task_id INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE user_state (
    user_name TEXT PRIMARY KEY, cutoff_date TEXT NOT NULL, initialized_at TEXT NOT NULL
);
"""


def _write_legacy_db(db_path, server: FakeVikunjaServer, *titles: str) -> dict[str, int]:
    """Simulate a database and Vikunja tasks left behind by the position-keyed version."""
    import sqlite3

    from ics_hw_sync.parser import parse_ics_homework
    from ics_hw_sync.sync import compute_content_hash, compute_dedupe_key

    cfg = _single_user_config()
    pid = server.projects["tk_alex"][0]["id"]
    parsed = parse_ics_homework(
        _bullets(*titles),
        feed_id="science",
        fallback_feed_name="Science",
        window_start=date(2026, 12, 1),
        window_end=date(2026, 12, 31),
        default_timezone=cfg.polling.timezone,
        default_due_hour=cfg.vikunja.default_due_hour,
        extraction_config=cfg.extraction,
    )
    conn = sqlite3.connect(db_path)
    conn.executescript(LEGACY_SCHEMA)
    ids: dict[str, int] = {}
    for item in parsed.items:
        tid = server._alloc_id()
        server.tasks[tid] = {
            "id": tid,
            "project_id": pid,
            "title": item.title,
            "description": item.description,
            "due_date": item.due_date_utc,
            "done": False,
        }
        ids[item.title] = tid
        legacy_key = compute_dedupe_key(
            "alex", "science", item.event_uid, item.occurrence_key, item.item_index
        )
        conn.execute(
            "INSERT INTO synced_tasks VALUES (?,?,?,?,?,?,?,?,?,?,'active','x','x')",
            (
                legacy_key,
                "alex",
                "science",
                item.event_uid,
                item.occurrence_key,
                item.occurrence_date.isoformat(),
                item.item_index,
                compute_content_hash(item.title, item.due_date_utc, item.description),
                pid,
                tid,
            ),
        )
    conn.execute("INSERT INTO user_state VALUES ('alex', '2026-12-01', 'x')")
    conn.commit()
    conn.close()
    return ids


def test_upgrade_from_position_keyed_rows_keeps_existing_tasks(tmp_path) -> None:
    db = tmp_path / "state.db"
    with StateStore(":memory:") as placeholder:
        h = _Harness(placeholder, "Math worksheet", "Reading log")
    old_ids = _write_legacy_db(db, h.server, "Math worksheet", "Reading log")

    with StateStore(db) as state:
        h.engine.state = state
        # First run after upgrade with an unchanged calendar is a no-op
        s = h.run()
        assert (s.created, s.updated, s.cancelled) == (0, 0, 0)
        assert s.unchanged == 2

        # From now on, inserting at the top no longer shifts tasks
        s = h.run("Spelling test", "Math worksheet", "Reading log")
        assert (s.created, s.cancelled) == (1, 0)
        for title, tid in old_ids.items():
            assert h.server.tasks[tid]["title"] == title


def test_upgrade_when_teacher_inserted_bullet_before_first_new_sync(tmp_path) -> None:
    """Legacy rows learn their titles from Vikunja, so even the first run matches by content."""
    db = tmp_path / "state.db"
    with StateStore(":memory:") as placeholder:
        h = _Harness(placeholder, "Math worksheet", "Reading log")
    old_ids = _write_legacy_db(db, h.server, "Math worksheet", "Reading log")

    with StateStore(db) as state:
        h.engine.state = state
        s = h.run("Spelling test", "Math worksheet", "Reading log")
        assert (s.created, s.cancelled) == (1, 0)
        for title, tid in old_ids.items():
            assert h.server.tasks[tid]["title"] == title
        assert "Spelling test" in h.task_ids_by_title()


# --- Rolling sync window ---


class CachingFetcher(StaticFetcher):
    """Answers 304 when the caller presents the ETag of the current payload."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        super().__init__(payloads)
        self.full_fetches = 0

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        body = self.payloads[url]
        etag = f'"{hash(body)}"'
        if kwargs.get("use_cache", True) and kwargs.get("etag") == etag:
            return FetchResult(not_modified=True, etag=etag)
        self.full_fetches += 1
        return FetchResult(not_modified=False, content=body, etag=etag)


def _window_harness(
    state: StateStore,
    events: list[tuple[str, str, str, str]],
    *,
    lookback: int = 14,
    lookahead: int = 30,
    fetcher_cls: type[StaticFetcher] = StaticFetcher,
) -> tuple[FakeVikunjaServer, StaticFetcher, SyncEngine]:
    server = FakeVikunjaServer()
    server.add_user("alex", token="tk_alex")
    server.add_user("parent")
    server.add_project("tk_alex", "Alex HW")
    fetcher = fetcher_cls({FEED_URL: _make_ics(events)})
    data = _single_user_config().model_dump()
    data["polling"]["lookback_days"] = lookback
    data["polling"]["lookahead_days"] = lookahead
    cfg = AppConfig.model_validate(data)
    engine = SyncEngine(
        cfg,
        state,
        fetcher=fetcher,
        client_factory=lambda u: server.make_client(
            cfg.vikunja.url, cfg.vikunja.effective_token(u)
        ),
    )
    return server, fetcher, engine


def _titles(server: FakeVikunjaServer) -> set[str]:
    return {t["title"] for t in server.tasks.values()}


def test_lookback_defaults_to_14_days() -> None:
    assert _make_config().polling.lookback_days == 14


def test_homework_older_than_lookback_is_left_alone() -> None:
    old = ("ev-old", "20261202", "Class", "HW: Old worksheet")
    recent = ("ev-recent", "20261220", "Class", "HW: Recent worksheet")
    with StateStore(":memory:") as state:
        server, fetcher, engine = _window_harness(state, [old, recent])
        s = engine.run_once(today_override=date(2026, 12, 1))
        assert s.created == 2

        # Four weeks later the Dec 2 event is outside the 14-day lookback.
        # The teacher deletes it and edits the recent one: only the recent one changes.
        later = date(2026, 12, 29)
        fetcher.payloads[FEED_URL] = _make_ics(
            [("ev-recent", "20261220", "Class", "HW: Recent worksheet v2")]
        )
        s = engine.run_once(today_override=later)
        assert s.errors == []
        assert (s.cancelled, s.deleted, s.updated) == (0, 0, 1)
        assert _titles(server) == {"Old worksheet", "Recent worksheet v2"}

        # Editing the old event later doesn't touch its task either.
        fetcher.payloads[FEED_URL] = _make_ics(
            [("ev-old", "20261202", "Class", "HW: Old worksheet edited"), recent]
        )
        s = engine.run_once(today_override=later)
        assert (s.created, s.updated, s.cancelled) == (0, 1, 0)
        assert "Old worksheet" in _titles(server)
        assert "Old worksheet edited" not in _titles(server)


def test_removal_inside_lookback_is_still_cancelled() -> None:
    ev = ("ev-1", "20261220", "Class", "HW: Worksheet")
    with StateStore(":memory:") as state:
        server, fetcher, engine = _window_harness(state, [ev])
        engine.run_once(today_override=date(2026, 12, 15))
        fetcher.payloads[FEED_URL] = _make_ics([])
        s = engine.run_once(today_override=date(2026, 12, 29))  # Dec 20 is 9 days back
        assert s.cancelled == 1
        assert _titles(server) == {"[Cancelled] Worksheet"}


def test_event_rescheduled_beyond_lookahead_is_not_cancelled() -> None:
    with StateStore(":memory:") as state:
        server, fetcher, engine = _window_harness(
            state, [("ev-1", "20261203", "Class", "HW: Project")], lookahead=7
        )
        engine.run_once(today_override=date(2026, 12, 1))
        (task_id,) = server.tasks

        # Teacher pushes the event out to Dec 20, past the 7-day lookahead
        fetcher.payloads[FEED_URL] = _make_ics([("ev-1", "20261220", "Class", "HW: Project")])
        s = engine.run_once(today_override=date(2026, 12, 1))
        assert (s.cancelled, s.created, s.updated) == (0, 0, 0)
        assert server.tasks[task_id]["title"] == "Project"

        # Once it comes back into the window, the same task picks up the new date
        s = engine.run_once(today_override=date(2026, 12, 15))
        assert (s.created, s.updated, s.cancelled) == (0, 1, 0)
        assert list(server.tasks) == [task_id]
        assert server.tasks[task_id]["due_date"].startswith("2026-12-21")


def test_unchanged_feed_still_picks_up_events_entering_lookahead() -> None:
    far = ("ev-far", "20261210", "Class", "HW: Essay")
    with StateStore(":memory:") as state:
        server, fetcher, engine = _window_harness(
            state, [far], lookahead=7, fetcher_cls=CachingFetcher
        )
        s = engine.run_once(today_override=date(2026, 12, 1))
        assert s.created == 0  # Dec 10 is beyond the 7-day lookahead

        # Same day, unchanged feed: the HTTP cache is used
        s = engine.run_once(today_override=date(2026, 12, 1))
        assert s.feeds_skipped_not_modified == 1

        # Next days: the feed never changed, but the window moved, so it's re-read
        s = engine.run_once(today_override=date(2026, 12, 3))
        assert s.feeds_skipped_not_modified == 0
        assert s.created == 1
        assert _titles(server) == {"Essay"}

        s = engine.run_once(today_override=date(2026, 12, 3))
        assert s.feeds_skipped_not_modified == 1
        assert fetcher.full_fetches == 2


def test_upgrade_with_old_cutoff_and_feed_cache(tmp_path) -> None:
    """A database from before the rolling window keeps its tasks and syncs cleanly."""
    import sqlite3

    db = tmp_path / "state.db"
    with StateStore(":memory:") as placeholder:
        h = _Harness(placeholder, "Math worksheet", "Reading log")
    old_ids = _write_legacy_db(db, h.server, "Math worksheet", "Reading log")  # event on Dec 2
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE feed_cache (feed_id TEXT PRIMARY KEY, etag TEXT, "
        "last_modified TEXT, updated_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO feed_cache VALUES ('science', '\"stale\"', NULL, 'x')")
    conn.commit()
    conn.close()

    with StateStore(db) as state:
        assert state.get_feed_cache("science").window_key is None
        h.engine.state = state
        # A month later the teacher has deleted the Dec 2 event entirely
        h.fetcher.payloads[FEED_URL] = _make_ics(
            [("ev-2", "20270105", "Class", "HW: New unit")]
        )
        s = h.engine.run_once(today_override=date(2027, 1, 4))
        assert s.errors == []
        assert (s.created, s.cancelled, s.deleted) == (1, 0, 0)
        for title, tid in old_ids.items():
            assert h.server.tasks[tid]["title"] == title
        assert state.get_feed_cache("science").window_key == "2026-12-21/2027-02-03"
