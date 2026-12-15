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
