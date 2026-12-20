# ics-hw-sync

Polls configured iCalendar (`.ics`) feeds, extracts homework assignments from event descriptions, and syncs them into per-user Vikunja projects tagged with each source calendar's name.

## Features
- Extracts homework from plain-text and HTML descriptions (`HW:`, `Homework:`, `Homework -`, `Homework`, `Tarea:`), splits bulleted lists, stops at `Reminders:` / `Coming up:` / other section headers, and ignores `"No homework"` / `"None"` entries.
- **spaCy NLP deliverable splitting:** Uses local spaCy (`en_core_web_sm`) sentence segmentation, dependency parsing, and `DATE` entity protection to detect when multiple homework deliverables exist in a single line (e.g., `"Amplify Practice 7.3.09 online due Wednesday, Math Readiness due Friday"`, `"Read Chapter 4 and complete the study guide"`) and emit separate tasks with per-deliverable due dates — without splitting dates like `"Friday, September 24th"` or paired verbs like `"Read and annotate Chapter 4"`.
- **Local LLM fallback (optional):** Descriptions the rules find ambiguous (choices like "A or B", "optional", "unless", moved or vague due dates, several dates in one item, long unstructured paragraphs, or homework mentioned outside a `HW:` block) are re-read by a small local model through [Ollama](https://ollama.com). Clean descriptions never touch the model, results are cached by a hash of the text, and the rule-based result is used whenever Ollama is unavailable. See [Local LLM fallback](#local-llm-fallback-ollama).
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

## Local LLM fallback (Ollama)

The rule-based parser and spaCy splitter handle tidy descriptions well. For messy ones, the sync can ask a small local LLM instead. Nothing leaves your machine, and it's off by default.

### How entries are picked

Each event gets an ambiguity score from these checks. When the score reaches `llm.ambiguity_threshold` (default 2), the description goes to the model:

| Check | Weight | Example |
|---|---|---|
| Trigger words | 2 | "or", "either", "optional", "unless", "instead", "extra credit", "cancelled", "moved", "see above" |
| Date trouble | 2 | "due next week", "due end of unit", "moved from Wednesday to Friday", "due" with no readable date |
| Homework mentioned but nothing extracted | 3 | "Lab write-up is due Thursday." with no `HW:` marker ("No homework" doesn't count) |
| Unusually many items | 1 | more than `max_items_per_event` (default 6) |
| Long item | 1 | one item over `long_item_words` (default 30) words |
| Several sentences in one item | 1 | "Read the article. Then write a paragraph..." |

**Embedding novelty check (optional).** With `llm.embeddings.enabled: true`, the sync also embeds each event's homework text with `nomic-embed-text` (274 MB, well under a second per entry on CPU) and compares it with that feed's past *clean* homework: entries that scored 0, plus entries where the LLM agreed with the rules. If the closest match is below `novelty_threshold` (cosine similarity, default 0.75), `novelty_weight` (default 2) is added to the score, which sends it to the LLM. This catches a teacher's new or unusual phrasing that the fixed checks miss, and it adapts to each teacher's style over time.
- Novelty is only checked once a feed has `min_examples` (default 10) clean examples, so it takes a couple of weeks of syncs to warm up. A `--dry-run` starts with an empty database, so it rarely shows novelty flags.
- Examples are stored per feed in the state database. The newest `max_examples_per_feed` are kept, so the set follows the teacher's current style.
- If the embedding model is unavailable, the sync logs a warning and uses the fixed checks only.

Every flagged entry is logged at `INFO` with its score and reasons (`Ambiguous description math/Math 7 on 2026-12-01 (score 2): trigger words: or`), and entries that scored below the threshold are logged at `DEBUG`, so you can tune the threshold on your own calendars with `--dry-run`.

### How the model is used

- Requests go to Ollama's `/api/chat` with a JSON schema in `format`, temperature 0, a fixed seed, and thinking turned off (`think: false`). The schema forces output like `{"assignments": [{"title": "...", "due": "Friday"}]}`.
- The model copies the due-date words ("Friday", "12/10", "next Tuesday"); the existing resolver turns them into dates, and `nlp.stated_due_date_offset_days` applies as usual. Small models are much more reliable at copying than at calendar math.
- Answers are cached in the state database by a hash of the model, prompt version and description. An unchanged description is never sent again, and an edited one is sent once.
- Safety nets: an answer that isn't valid JSON is discarded; an empty answer is only trusted when the text says homework was cancelled or there is none (otherwise an empty answer would cancel tasks); titles are cleaned, de-duplicated and run through `extraction.ignore_patterns`.
- If Ollama is down, the sync stops asking for the rest of that cycle, uses the rule-based result, and re-reads that feed next cycle (bypassing the HTTP cache) to try again. `max_calls_per_sync` caps uncached calls per cycle the same way.

Turning the LLM on can change a few task titles the first time it reads an ambiguous entry. Content-based matching updates the existing task when the text is close, and otherwise the old task is marked `[Cancelled]` and a new one is created.

### Running Ollama in Docker (CPU-only)

These steps target a CPU-only box like an Intel Core i5-10500T. Its UHD 630 graphics can't accelerate Ollama, so inference runs on the 6 CPU cores. Expect roughly 8 to 15 seconds per flagged description with `qwen3.5:2b`, and about twice that with `qwen3.5:4b`. Dual-channel RAM noticeably helps, since memory bandwidth is the bottleneck.

1. **Install Docker** (Docker Engine with the Compose plugin): https://docs.docker.com/engine/install/

2. **Start Ollama.** Use the compose file in this repo:

   ```bash
   docker compose -f deploy/ollama/docker-compose.yml up -d
   ```

   or the equivalent single command:

   ```bash
   docker run -d --name ollama --restart unless-stopped \
     -p 127.0.0.1:11434:11434 \
     -v ollama:/root/.ollama \
     -e OLLAMA_KEEP_ALIVE=30m -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_MAX_LOADED_MODELS=2 \
     ollama/ollama:latest
   ```

   The port is bound to `127.0.0.1`, so only this machine can reach the API. The `ollama` volume keeps downloaded models across container upgrades.

3. **Pull the model** (about a 2.7 GB download), plus the embedding model if you'll use the novelty check:

   ```bash
   docker exec ollama ollama pull qwen3.5:2b
   docker exec ollama ollama pull nomic-embed-text   # optional, 274 MB
   ```

4. **Check that it answers** (the first request loads the model into RAM and is slower):

   ```bash
   curl -s http://127.0.0.1:11434/api/chat -d '{
     "model": "qwen3.5:2b", "stream": false, "think": false,
     "options": {"temperature": 0, "num_thread": 6},
     "format": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
     "messages": [{"role": "user", "content": "Reply with ok=true"}]
   }'
   ```

5. **Point the sync at it** in `config.yaml`:

   ```yaml
   llm:
     enabled: true
     base_url: "http://localhost:11434"
     model: "qwen3.5:2b"
     num_thread: 6        # one per physical core
     embeddings:
       enabled: true      # optional novelty check
   ```

   If the sync itself runs in a container on the same Compose network, use `http://ollama:11434` instead.

6. **Try it without touching Vikunja**, then restart the service:

   ```bash
   .venv/bin/ics-hw-sync --config config.yaml --dry-run
   sudo systemctl restart ics-hw-sync.service
   journalctl -u ics-hw-sync.service | grep -E "Ambiguous|LLM"
   ```

   The systemd unit orders itself after `docker.service` when Docker is installed, and the sync falls back to the rules until Ollama is ready, so start-up order doesn't matter.

**Tuning:** if the model misreads entries, `docker exec ollama ollama pull qwen3.5:4b` and set `llm.model: "qwen3.5:4b"` (cached answers are per model, so everything flagged is re-read once). If too many or too few entries are flagged, raise or lower `llm.ambiguity_threshold`. To update Ollama, `docker compose -f deploy/ollama/docker-compose.yml pull && docker compose -f deploy/ollama/docker-compose.yml up -d`.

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
