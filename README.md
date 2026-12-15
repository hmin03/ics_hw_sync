# ics-hw-sync

Polls configured iCalendar (`.ics`) feeds, extracts homework assignments from event descriptions, and syncs them into per-user Vikunja projects tagged with each source calendar's name.

## Features
- Extracts homework from plain-text and HTML descriptions (`HW:`, `Homework:`, `Homework -`, `Homework`, `Tarea:`), splits bulleted lists, stops at `Reminders:` / `Coming up:` / other section headers, and ignores `"No homework"` / `"None"` entries.
- **spaCy NLP deliverable splitting:** Uses local spaCy (`en_core_web_sm`) sentence segmentation, dependency parsing, and `DATE` entity protection to detect when multiple homework deliverables exist in a single line (e.g., `"Amplify Practice 7.3.09 online due Wednesday, Math Readiness due Friday"`, `"Read Chapter 4 and complete the study guide"`) and emit separate tasks with per-deliverable due dates — without splitting dates like `"Friday, September 24th"` or paired verbs like `"Read and annotate Chapter 4"`.
- **First-run cutoff:** Imports only current and future homework (`occurrence_date >= today`) per user so historical calendar events are never backfilled.
- **Rolling sync window:** Each poll only looks at homework from `polling.lookback_days` ago (default 14) through `polling.lookahead_days` ahead. Older homework is left alone: it is never re-processed, updated, or marked `[Cancelled]`, even if the teacher later edits or deletes the old event. An event rescheduled outside the window is also left alone until it moves back in. Existing databases need no changes; tasks synced earlier in the year simply stop being checked once they're older than the lookback.
- **Per-user Vikunja projects:** Each user in `config.yaml` has their own Vikunja `project_name` (resolved via API, with optional auto-creation) and `api_token`.
- **Calendar tagging:** Automatically creates/reuses a Vikunja label matching the ICS `X-WR-CALNAME` (or optional `feed.label` override) and attaches it to every task.
- **Teacher update propagation:** Detects description edits, date reschedules, added bullets, and removed/cancelled homework (`mark_cancelled`, `delete`, or `ignore`), while preserving user-set fields and completed tasks.
- **Content-based item matching:** Homework items are matched to existing tasks by their text (tolerant of small edits like a changed page number), not by bullet position, so inserting, removing, or reordering bullets only creates or cancels the items that actually changed. Databases from earlier versions are upgraded automatically on the first sync.
- **Systemd daemon:** Runs on a configurable polling interval with graceful `SIGTERM`/`SIGINT` shutdown and `ETag`/`If-Modified-Since` caching. The cache is skipped once a day when the window moves, so events entering the lookahead are picked up even if the calendar itself hasn't changed.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m spacy download en_core_web_sm
```

## Configuration

Copy the example and fill in your values (`config.yaml` is git-ignored because it holds API tokens):

```bash
cp config.example.yaml config.yaml
chmod 600 config.yaml
```

Then set:
- `vikunja.url`
- Each user's `api_token` and `project_name` (or `vikunja.default_project_name`)
- Each feed's public iCal `url`

Required Vikunja API token scopes (`Settings -> API Tokens`):
- `projects:read_all` (plus `projects:create` if `create_missing_projects: true`)
- `tasks:create`, `tasks:read_one`, `tasks:update` (plus `tasks:delete` if `on_removed_homework: "delete"`)
- `labels:read_all`, `labels:create`, `task_labels:create`
- `users:read_all` (only if setting `username` for explicit task assignment)

## Usage

```bash
# Test parsing against your live ICS feeds without touching Vikunja
.venv/bin/ics-hw-sync --config config.yaml --dry-run

# Run a single sync pass
.venv/bin/ics-hw-sync --config config.yaml --once

# Run continuously (polling loop)
.venv/bin/ics-hw-sync --config config.yaml
```

## Systemd Deployment

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin ics-hw-sync
sudo mkdir -p /etc/ics-hw-sync /var/lib/ics-hw-sync
sudo cp config.yaml /etc/ics-hw-sync/config.yaml
sudo chown -R ics-hw-sync:ics-hw-sync /etc/ics-hw-sync /var/lib/ics-hw-sync
sudo chmod 600 /etc/ics-hw-sync/config.yaml

sudo cp deploy/ics-hw-sync.service /etc/systemd/system/ics-hw-sync.service
sudo systemctl daemon-reload
sudo systemctl enable --now ics-hw-sync.service
sudo journalctl -u ics-hw-sync.service -f
```

## Tests

```bash
.venv/bin/pytest -v
```
