"""HTTP fetcher for ICS feeds with retries and ETag/Last-Modified support."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FetchResult:
    not_modified: bool
    content: bytes | None = None
    etag: str | None = None
    last_modified: str | None = None


class ICSFetcher:
    """Fetches ICS calendar feeds with exponential backoff on transient failures."""

    def __init__(
        self,
        timeout_seconds: int = 20,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.max_retries = max_retries
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "ics-hw-sync/0.1 (+https://vikunja.io)"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        use_cache: bool = True,
    ) -> FetchResult:
        headers: dict[str, str] = {}
        if use_cache:
            if etag:
                headers["If-None-Match"] = etag
            if last_modified:
                headers["If-Modified-Since"] = last_modified

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.get(url, headers=headers)
                if resp.status_code == 304:
                    return FetchResult(not_modified=True, etag=etag, last_modified=last_modified)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Transient HTTP %s fetching %s (attempt %d/%d); retrying in %ds",
                        resp.status_code,
                        url,
                        attempt,
                        self.max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return FetchResult(
                    not_modified=False,
                    content=resp.content,
                    etag=resp.headers.get("ETag"),
                    last_modified=resp.headers.get("Last-Modified"),
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Network error fetching %s (attempt %d/%d): %s; retrying in %ds",
                        url,
                        attempt,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch {url}")
