"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ics_hw_sync.config import AppConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_config_loads_cleanly() -> None:
    cfg = load_config(REPO_ROOT / "config.example.yaml")
    assert len(cfg.feeds) == 5
    for feed in cfg.feeds:
        assert "%40group.calendar.google.com" in feed.url
    assert cfg.vikunja.default_project_name == "Homework"
    assert len(cfg.vikunja.users) >= 1


def test_missing_token_fails_validation() -> None:
    with pytest.raises(ValidationError, match="api_token"):
        AppConfig.model_validate(
            {
                "vikunja": {
                    "url": "https://vikunja.example.com",
                    "users": [{"name": "alex", "project_name": "Homework"}],
                },
                "feeds": [
                    {"id": "f1", "name": "Math", "url": "https://example.com/a.ics"},
                ],
            }
        )


def test_unknown_user_feed_fails_validation() -> None:
    with pytest.raises(ValidationError, match="unknown feed"):
        AppConfig.model_validate(
            {
                "vikunja": {
                    "url": "https://vikunja.example.com",
                    "users": [
                        {
                            "name": "alex",
                            "api_token": "tk_123",
                            "project_name": "Homework",
                            "feeds": ["nonexistent"],
                        }
                    ],
                },
                "feeds": [
                    {"id": "f1", "name": "Math", "url": "https://example.com/a.ics"},
                ],
            }
        )


def test_invalid_timezone_fails_validation() -> None:
    with pytest.raises(ValidationError, match="Invalid IANA timezone"):
        AppConfig.model_validate(
            {
                "polling": {"timezone": "Mars/Olympus_Mons"},
                "vikunja": {
                    "url": "https://vikunja.example.com",
                    "users": [{"name": "alex", "api_token": "tk_123"}],
                },
                "feeds": [
                    {"id": "f1", "name": "Math", "url": "https://example.com/a.ics"},
                ],
            }
        )
