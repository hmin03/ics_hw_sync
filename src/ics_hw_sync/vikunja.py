"""Vikunja API v1 REST client (per-user token context)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class VikunjaAPIError(RuntimeError):
    """Raised on non-recoverable Vikunja API failures."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class VikunjaClient:
    """Client bound to a single Vikunja base URL and user API token."""

    def __init__(
        self,
        base_url: str,
        api_token: str,
        *,
        timeout_seconds: int = 20,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_base = f"{self.base_url}/api/v1"
        self.max_retries = max_retries
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        self._label_cache: dict[str, int] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> Any:
        url = f"{self.api_base}{path}"
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.request(method, url, params=params, json=json_body)
                if allow_404 and resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Vikunja %s %s returned HTTP %s (attempt %d/%d); retrying in %ds",
                        method,
                        path,
                        resp.status_code,
                        attempt,
                        self.max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                if resp.status_code >= 400:
                    raise VikunjaAPIError(
                        f"Vikunja {method} {path} failed with HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                    )
                if resp.status_code == 204 or not resp.content:
                    return {}
                return resp.json()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Network error on Vikunja %s %s (attempt %d/%d): %s; retrying in %ds",
                        method,
                        path,
                        attempt,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise VikunjaAPIError(f"Network error calling Vikunja {method} {path}: {exc}") from exc

        raise VikunjaAPIError(f"Vikunja {method} {path} failed: {last_exc}")

    # --- Projects ---

    def get_project(self, project_id: int) -> dict[str, Any] | None:
        return self._request("GET", f"/projects/{project_id}", allow_404=True)

    def resolve_project(
        self,
        *,
        project_name: str | None,
        project_id: int | None = None,
        create_missing: bool = False,
    ) -> tuple[int, str]:
        """Resolve a user's Vikunja project by ID or name, optionally creating it."""
        if project_id is not None:
            proj = self.get_project(project_id)
            if proj is None:
                raise VikunjaAPIError(
                    f"Configured project_id={project_id} not found or inaccessible",
                    status_code=404,
                )
            return int(proj["id"]), str(proj.get("title", project_name or f"#{project_id}"))

        if not project_name:
            raise VikunjaAPIError("Neither project_id nor project_name was provided")

        target = project_name.strip().lower()
        matches: list[dict[str, Any]] = []
        page = 1
        while True:
            batch = self._request(
                "GET",
                "/projects",
                params={"s": project_name, "page": page, "per_page": 50},
            )
            if not isinstance(batch, list) or not batch:
                break
            for proj in batch:
                if proj.get("is_archived"):
                    continue
                if str(proj.get("title", "")).strip().lower() == target:
                    matches.append(proj)
            if len(batch) < 50:
                break
            page += 1

        if len(matches) == 1:
            return int(matches[0]["id"]), str(matches[0]["title"])

        if len(matches) > 1:
            ids = [m["id"] for m in matches]
            raise VikunjaAPIError(
                f"Ambiguous project_name {project_name!r}: found multiple active projects "
                f"with IDs {ids}. Set project_id explicitly in config.yaml."
            )

        if create_missing:
            created = self._request("PUT", "/projects", json_body={"title": project_name.strip()})
            return int(created["id"]), str(created["title"])

        raise VikunjaAPIError(
            f"Project {project_name!r} not found (and create_missing_projects is false)",
            status_code=404,
        )

    # --- Users ---

    def get_current_user(self) -> dict[str, Any]:
        user = self._request("GET", "/user")
        if not isinstance(user, dict) or "id" not in user:
            raise VikunjaAPIError("Unexpected response from GET /user")
        return user

    def resolve_user_id(self, username: str) -> int:
        target = username.strip().lower()
        users = self._request("GET", "/users", params={"s": username})
        if isinstance(users, list):
            for u in users:
                if str(u.get("username", "")).strip().lower() == target:
                    return int(u["id"])
        raise VikunjaAPIError(f"Vikunja user {username!r} not found", status_code=404)

    def resolve_assignees(self, assignees: list[str | int]) -> list[int]:
        """Resolve a list of usernames, numeric user IDs, or 'self' to deduplicated user IDs."""
        resolved: list[int] = []
        seen: set[int] = set()
        for entry in assignees:
            if isinstance(entry, int):
                uid = entry
            elif isinstance(entry, str) and entry.strip().lower() == "self":
                uid = int(self.get_current_user()["id"])
            elif isinstance(entry, str) and entry.strip().isdigit():
                uid = int(entry.strip())
            elif isinstance(entry, str) and entry.strip():
                uid = self.resolve_user_id(entry.strip())
            else:
                continue
            if uid not in seen:
                seen.add(uid)
                resolved.append(uid)
        return resolved

    # --- Labels ---

    def ensure_label(self, title: str, hex_color: str | None = None) -> int:
        key = title.strip().lower()
        if key in self._label_cache:
            return self._label_cache[key]

        page = 1
        while True:
            batch = self._request(
                "GET",
                "/labels",
                params={"s": title, "page": page, "per_page": 50},
            )
            if not isinstance(batch, list) or not batch:
                break
            for lbl in batch:
                if str(lbl.get("title", "")).strip().lower() == key:
                    label_id = int(lbl["id"])
                    self._label_cache[key] = label_id
                    return label_id
            if len(batch) < 50:
                break
            page += 1

        payload: dict[str, Any] = {"title": title.strip()}
        if hex_color:
            payload["hex_color"] = hex_color
        created = self._request("PUT", "/labels", json_body=payload)
        label_id = int(created["id"])
        self._label_cache[key] = label_id
        return label_id

    def attach_label(self, task_id: int, label_id: int) -> None:
        self._request("PUT", f"/tasks/{task_id}/labels", json_body={"label_id": label_id})

    # --- Tasks ---

    def create_task(
        self,
        project_id: int,
        *,
        title: str,
        description: str,
        due_date: str,
    ) -> dict[str, Any]:
        payload = {
            "title": title,
            "description": description,
            "due_date": due_date,
        }
        return self._request("PUT", f"/projects/{project_id}/tasks", json_body=payload)

    def get_task(self, task_id: int) -> dict[str, Any] | None:
        return self._request("GET", f"/tasks/{task_id}", allow_404=True)

    def update_task(self, task_id: int, task_payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/tasks/{task_id}", json_body=task_payload)

    def delete_task(self, task_id: int) -> None:
        self._request("DELETE", f"/tasks/{task_id}", allow_404=True)

    def assign_user(self, task_id: int, user_id: int) -> None:
        self._request("PUT", f"/tasks/{task_id}/assignees", json_body={"user_id": user_id})
