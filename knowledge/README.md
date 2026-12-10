# Adding your information

Nothing here needs a code change. Two ways:

1. **Seed files** (`knowledge/data/*.toml`): projects, experience, skills, education, certifications, profile, and the list
   of documents to ingest. Copy `knowledge/examples/template.toml`, fill in real information, run
   `docker compose exec app python -m app.knowledge.cli seed`. Re-running updates entries, never duplicates them.
2. **Documents**: `docker compose exec app python -m app.knowledge.cli ingest FILE.md FILE.pdf --public --verified --project my-project`
   or `POST /api/knowledge/ingest` (needs `KNOWLEDGE_ADMIN_TOKEN`).

## Rules

* **Private by default.** Nothing is visible to visitors unless it says `visibility = "public"` (seed entries),
  `visibility: public` (document front matter) or `--public` (CLI). Public ingestion is refused if the text looks like it contains
  a credential or private key.
* **verification**: `verified` (you confirmed it), `unverified` (default; the assistant says "according to his notes"),
  `outdated` (never shown to anyone, so an old fact cannot contradict the new one).
* Exact questions (how many projects, years of experience, which projects use X) are answered from the tables, so keep
  `technologies` lists accurate. Descriptive questions use the documents.

## Document front matter (optional)

```
---
title: AgentIQ architecture
kind: architecture        # readme | architecture | achievement | learning | resume | github | document
project: agentiq          # the project slug this document belongs to
visibility: public
verification: verified
---
```

Documents are identified by their path (`source_uri`): re-ingesting the same path replaces the old text; unchanged files are skipped.

---

## Resume import, review and approval

`knowledge/data/resume.toml` and `knowledge/docs/resume/*.md` hold what the resume states, nothing more. Everything imported is
**private and unverified** until you approve it. Phone and email live only in `knowledge/private/contact.toml` (git-ignored) and are
returned to anonymous callers only if you set `profile.contact_public = true`.

```
docker compose exec app python -m app.knowledge.cli seed      # prints an import report (inserted / updated / skipped_verified)
docker compose exec app python -m app.knowledge.cli review    # every row still private or unverified, by table
docker compose exec app python -m app.knowledge.cli approve projects 3 4 5 --public --verify
docker compose exec app python -m app.knowledge.cli approve github_repos --all --public     # also approves the repos' documents
```

Re-importing never duplicates a row and never overwrites a row you have already verified (the report shows `skipped_verified`).

## GitHub ingestion

```
docker compose exec app python -m app.knowledge.cli github-sync            # all PUBLIC repos of GITHUB_USERNAME
docker compose exec app python -m app.knowledge.cli github-sync --repo NAME --force
docker compose exec app python -m app.knowledge.cli github-list
docker compose exec app python -m app.knowledge.cli github-exclude NAME [--include]
```

Metadata, README and ARCHITECTURE/DESIGN/docs/*.md are indexed (private + unverified; forks skipped unless `GITHUB_INCLUDE_FORKS=true`).
Incremental: a repo whose `pushed_at` is unchanged costs no content requests. Without `GITHUB_TOKEN` GitHub allows 60 requests/hour,
so a 50-repo first sync stops at the limit (`RATE LIMITED ... run again in N min`) and the next run resumes where it stopped.
Linked to a structured project when the repo URL or name matches. Excluded repos (config or CLI) have their documents removed.

## Embeddings

Default: **BAAI bge-small-en-v1.5, int8 ONNX, 384 dimensions**, run locally (downloaded and checksum-pinned at image build by
`scripts/download_embedding_model.py`): no key, no cost, ~4 ms per query, no text leaves the machine. English only.
`EMBEDDING_PROVIDER=openai` uses any OpenAI-compatible `/embeddings` API (asks for `EMBEDDING_DIM` dimensions); `hash` is the offline test baseline.

Every chunk records the model that embedded it, and vector search only compares chunks of the *current* model, so incompatible vectors are never mixed.
After changing provider/model:

```
docker compose exec app python -m app.knowledge.cli embedding-status
docker compose exec app python -m app.knowledge.cli reembed                      # same dimension: re-embeds in place, ids kept
docker compose exec app python -m app.knowledge.cli reembed --allow-dim-change   # new dimension: reshapes the column, clears vectors, rebuilds
```

Until `reembed` finishes, un-migrated chunks are still found by full-text search. Rollback: set the previous provider and run `reembed` again (chunk text is retained).

## Personal Knowledge MCP server (read-only)

```
docker compose exec -T app python -m app.knowledge.mcp_server            # stdio
docker compose exec app python -m app.knowledge.mcp_server --http --port 8765
```

Tools: `get_user_profile`, `list_projects`, `get_project_details`, `get_experience_timeline`, `get_skills`, `search_knowledge`, `search_github`.
Public, non-outdated records only; no write/delete tool exists; results carry `sources` and `verification`. MCP clients start the server
with a restricted environment, so pass the settings explicitly, e.g. Claude Desktop:

```json
{"mcpServers": {"personal-knowledge": {"command": "docker",
  "args": ["compose", "-f", "/path/to/voice-agent/docker-compose.yml", "exec", "-T", "app", "python", "-m", "app.knowledge.mcp_server"]}}}
```

## Agent runtime (multi-model, orchestrator-owned tools)

`app/agent/runtime.py`: `ModelMode.QUICK/BALANCED/DEEP` map to `AGENT_MODEL_*`. The orchestrator validates and runs tools from a read-only registry and
returns results to the model (no model needs native MCP). It is transport-independent; wiring it into the voice path / an HTTP route is the next step.

## Security notes

Retrieved text is untrusted: instruction-like lines are stripped (`app/knowledge/safety.py`), the prompt labels it as data, and the model has no write tools.
Anonymous API calls are rate limited per client (`RATE_LIMIT_*`). The GitHub token, embedding key and admin token are server-side only and never returned by any endpoint.

---

## Unified agent (Phase 14): `/api/knowledge/ask`, `/ask/stream` and the voice assistant

One `AgentRuntime` (`app/agent/runtime.py`) powers both transports. The model streams text and may request tools; the runtime validates the
request against the read-only registry (`KnowledgeTools`, public records only unless an admin asks), runs it with a timeout, and feeds the result
back. Tools are called in-process; the MCP server (`app/knowledge/mcp_server.py`) wraps the same `KnowledgeTools`, so HTTP/streamable MCP can be added without changing the runtime.

```
HTTP /ask ──────────┐                                  ┌─ get_user_profile / list_projects / get_project_details
HTTP /ask/stream ───┼─> AgentRuntime.stream ─ tools ───┼─ get_experience_timeline / get_skills
Voice Session ──────┘   (mode -> model, events)        └─ search_knowledge / search_github      (read-only, validated, timed out)
 └ AgentVoiceLLM (an LLMProvider: yields spoken text only -> chunker -> TTS, barge-in and generation ids unchanged)
```

### Thinking modes

| `thinking_mode` | model (env) | request options | use |
|---|---|---|---|
| `quick` | `AGENT_MODEL_QUICK` or `LLM_MODEL` (Haiku) | thinking disabled, effort low | voice, short answers |
| `balanced` (default) | `AGENT_MODEL_BALANCED` (Sonnet) | thinking omitted, effort medium | normal conversation, technical explanations |
| `deep` | `AGENT_MODEL_DEEP` (Opus) | adaptive thinking, effort high | multi-source questions; **only when requested** |

Callers pick a mode, never a model name; unknown modes are HTTP 422. A provider failure of `balanced`/`deep` falls back to `quick` **explicitly**:
`execution.requested_mode` stays what was asked, `execution.effective_mode`/`model` show what answered, and `execution.fallback` says why.
`AGENT_FALLBACK_ENABLED=false` turns the fallback off (HTTP 502 instead). Each mode has a concurrency cap (`AGENT_MAX_CONCURRENT_*`); a full mode answers HTTP 429 + `Retry-After`.

### `POST /api/knowledge/ask`

```json
{"question": "Explain his AgentIQ work", "thinking_mode": "balanced", "mode": "text", "include_private": false}
```
`thinking_mode` optional (quick|balanced|deep). `mode` is the answer style (`text`|`voice`); a thinking mode is also accepted there for older clients. `include_private` needs the admin token.

```json
{"answer": "...", "mode": "agent", "thinking_mode": "balanced", "model": "claude-sonnet-5-5",
 "intents": ["get_project_details"], "grounded": true, "retrieval_ms": 41.0,
 "sources": [{"title": "agentiq", "kind": "database", "ref": "projects:agentiq", "verification": "verified", "section": null}],
 "execution": {"requested_mode": "balanced", "effective_mode": "balanced", "model": "claude-sonnet-5-5", "iterations": 2,
               "tool_calls": [{"name": "get_project_details", "ok": true, "status": "ok", "ms": 41}],
               "tokens": {"input": 8261, "output": 640}, "first_token_ms": 957, "latency_ms": 4140, "fallback": null, "truncated": false}}
```
`answer/mode/intents/sources/retrieval_ms/grounded` keep their earlier names (`mode` is now `"agent"`; `intents` lists the tools used). Tool arguments, prompts and record text never appear in `execution`.
Errors: 422 (bad mode/body), 403 (private without token), 429 (rate limit or mode busy), 502 (assistant unavailable; no provider detail), 503 (not configured). `/search` is unchanged and still direct retrieval.

### `POST /api/knowledge/ask/stream` (server-sent events)

`event: agent` (activity, below) · `event: delta` `{"text": "..."}` · then `event: done` (the `/ask` payload) or `event: error` `{"message": "..."}`. Closing the connection cancels the run (and any running tool).

### Activity events

`agent.started`, `agent.mode_selected`, `agent.fallback`, `knowledge.search_started|completed` (search tools), `tool.started|completed|failed` (the rest),
`agent.response_started`, `agent.completed`, `agent.cancelled`, `agent.failed`. Fields: `type`, `session_id`, `turn_id`, `generation_id`, `tool`, `duration_ms`, `status`
(`ok|error|timeout|rejected|cancelled`), `summary` (generic, never arguments or content), `ts`. Never included: prompts, chain-of-thought, tool arguments, record text, credentials.
On the voice WebSocket they arrive as `{"type": "agent_event", "event": "tool.completed", ...}` (`AGENT_EVENTS_TO_BROWSER`); the current UI ignores unknown message types.

### Voice

`Session` is unchanged apart from taking an `agent_runtime`: its LLM stage becomes `AgentVoiceLLM`, which yields only spoken text, so the sentence chunker, TTS, barge-in, generation ids and playback acks work as before.
Tool requests never reach the TTS. A short lead-in ("Let me check.") may be spoken before a lookup. The Session cancels the answer task on new speech, barge-in or disconnect; the cancellation lands inside the model stream or the running tool, which are both closed.
Voice uses `VOICE_AGENT_MODE` (default quick). Set `AGENT_VOICE_ENABLED=false` to return to the direct path.

### Evaluation

`docker compose exec -e PYTHONPATH=/srv app python scripts/agent_eval.py` runs ten visitor questions across the three modes with real Claude calls and real tools and writes `docs/agent_eval_results.json`
(copy it out of the container: `docker compose cp app:/tmp/eval.json docs/`; use `--out`). Cost is shown only if you supply prices (`AGENT_PRICES_JSON`).
Live tests: `RUN_LIVE_TESTS=1 docker compose run --rm -e RUN_LIVE_TESTS=1 app pytest tests/test_agent_live.py`.
