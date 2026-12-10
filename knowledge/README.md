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

Target: **hosted BAAI/bge-m3 on Hugging Face (`EMBEDDING_PROVIDER=huggingface`, 1024 dimensions), see "Embeddings: hosted BAAI/bge-m3" below.** Until that is configured and validated the app keeps the previous
default, **BAAI bge-small-en-v1.5, int8 ONNX, 384 dimensions**, run locally (downloaded and checksum-pinned at image build by `scripts/download_embedding_model.py`): this is the rollback path and is removed once the hosted index is validated.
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

`ModelMode.QUICK/BALANCED/DEEP` map to `AGENT_MODEL_*`. The orchestrator validates and runs tools from a read-only registry and
returns results to the model (no model needs native MCP). See "Agent orchestration: LangGraph" below for the current implementation.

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

---

## Agent orchestration: LangGraph (Phase 14.5)

`app/agent/graph.py` is the current orchestrator. **LangChain** supplies the model and tool abstractions (`ChatAnthropic` for Claude streaming, thinking and
tool calling; message types; `StructuredTool` with Pydantic argument models generated from `TOOL_SPECS`). **LangGraph** supplies the control flow (a
`StateGraph` with a typed state and conditional edges) and the streaming (`astream`, custom stream mode). Everything that makes it safe is unchanged and shared:
`KnowledgeTools` (the only implementation of the seven tools), `ToolRegistry` validation, public/private isolation, `AgentEvent`, metrics, `AgentVoiceLLM`.

```
START -> init -> retrieve -> call_model --tool calls?--> tools --> call_model ...   (bounded by AGENT_MAX_ITERATIONS / AGENT_MAX_TOOL_CALLS)
                                  |                                                  
                                  +-- no --> finalize -> END          provider failure -> handle_error -> END
```

| Node | What it does |
|---|---|
| `init` | records the requested mode and its model (from configuration only), emits `agent.started` / `agent.mode_selected` |
| `retrieve` | optional deterministic pre-retrieval (`AGENT_PRERETRIEVE=off\|voice\|all`, default off): the existing router + hybrid search, one capped sanitised block, no model call |
| `call_model` | streams one Claude turn (text deltas to the custom stream), explicit fallback to Quick on a provider failure before any text, no tools on the last allowed call |
| `tools` | application-controlled: validate against the registry, refuse repeats and over-budget calls, run with `AGENT_TOOL_TIMEOUT_S`, return a `ToolMessage` |
| `finalize` | an empty answer is a failure (`empty_answer`), never a silent "ok" |
| `handle_error` | emits `agent.failed`; the caller gets a clean 502 (HTTP) or a short spoken fallback line (voice) |

State (`AgentState`) holds only what execution needs: the conversation messages (tool results live there as `ToolMessage`), a capped context string, source *references*,
tool-call summaries (name, outcome, milliseconds, never arguments or results), counters, the fallback record and a safe error kind. No keys, no prompts, no private records beyond the tool
results the model is entitled to see. LangChain tracing is disabled (`LANGSMITH_TRACING=false`): traces would contain private data.

**Selecting the implementation:** `AGENT_IMPL=langgraph|custom`. `custom` is the previous hand-written loop in `app/agent/runtime.py`, kept for one release as the documented rollback
(`AGENT_IMPL=custom`, restart). Both expose the same `stream` / `respond` / `is_busy` surface, so `/ask`, `/ask/stream` and the voice `AgentVoiceLLM` do not know which one runs.

**Streaming:** nodes write `{"delta": text}` and `{"event": {...}}` to the custom stream; `LangGraphAgent.stream` yields deltas (SSE `delta` events, the voice sentence chunker) and re-emits events
through the existing `AgentEvent` protocol, so the browser contract is identical. Thinking blocks are never text and never leave the process.

**Cancellation:** the Session cancels the answer task on barge-in / new speech / disconnect; `CancelledError` propagates through `astream` into the running node (the Anthropic stream or the tool
call), the run records `agent.cancelled`, releases its concurrency slot and leaves no task behind. The next question starts a fresh graph run: nothing is shared between runs or visitors.

## GitHub inventory (Phase 14.5)

The GitHub integration here is the REST API (no GitHub MCP server was configured in the Claude Code environment when this was built). Public repositories only. To stay inside the unauthenticated
quota (60 requests/hour) README and documentation are read from `raw.githubusercontent.com` (`GITHUB_RAW_URL`), so a full sync costs about one REST request per repository (its tree) plus one listing request.
Everything imported is private and unverified. Any other importer (for example a GitHub MCP client) must write `source_uri = github:<owner>/<repo>/<path>`: the same key replaces instead of duplicating.

```
python -m app.knowledge.cli github-sync [--wait]        # incremental; --wait sleeps past a rate-limit reset and resumes
python -m app.knowledge.cli github-audit                # docs/github_inventory.md + .json: totals, categories, mapping, what needs review
python -m app.knowledge.cli github-projects [--apply]   # dry run by default; --apply creates PRIVATE, UNVERIFIED project records and links repositories
python -m app.knowledge.cli github-classify REPO CATEGORY [--reason ...]   # your override; later syncs keep it
python -m app.knowledge.cli review [--table github_repos|projects|knowledge_documents]
python -m app.knowledge.cli approve github_repos ID... --public --verify   # also approves that repository's documents
```

Categories (rule-based, with the evidence in `category_reason`): `major_personal_project`, `professional_project` (never assigned automatically: repository authorship does not prove professional
ownership; a repository that mentions one of your employers is only flagged), `experiment`, `learning`, `fork`, `archived_or_inactive`, `incomplete`, `unknown`.

### LangGraph vs the custom loop: measured parity (REAL Claude calls, real tools, owner visibility, same 10 questions, same day, same data)

Files: `docs/agent_eval_custom_rerun.json` (custom), `docs/agent_eval_langgraph.json` (LangGraph). Judge = Claude Haiku (noisy: expect +-2 on "grounded" between identical runs).

| | Quick custom / LG | Balanced custom / LG | Deep custom / LG |
|---|---|---|---|
| Tool selection ok | 10 / 10 | 10 / 10 | 10 / 10 |
| Tool failures, false claims | 0, 0 / 0, 0 | 0, 0 / 0, 0 | 0, 0 / 0, 0 |
| Correctness (keyword groups) | 1.0 / 0.9 | 1.0 / 1.0 | 1.0 / 1.0 |
| Judged grounded | 6 / 6 | 8 / 7 | 4 / 6 |
| Median first token | 902 / 868 ms | 921 / 1018 ms | 8175 / 9144 ms |
| Median total | 3.5 / 3.7 s | 5.6 / 5.9 s | 8.2 / 9.2 s |
| Tokens in (sum) | 73k / 72k | 83k / 81k | 106k / 104k |

Reading: identical tool choices and no regressions in any hard check; correctness and grounded differences are within the noise seen between two runs of the same implementation. Latency is equal within run-to-run variance for Quick and Balanced;
Deep ran about 1 s slower on this sample (Opus variance; one run each, not a benchmark). The same 26 behavioural tests (fallback, caps, cancellation, HTTP, SSE, voice) pass against both (`tests/test_agent_integration.py` runs every test twice).
The Phase 14 numbers in `docs/agent_eval_results.json` predate the GitHub documents and are not comparable.

### Embeddings: hosted BAAI/bge-m3 (Hugging Face)

`EMBEDDING_PROVIDER=huggingface` embeds documents and queries with **BAAI/bge-m3 through Hugging Face hosted inference**: no weights are downloaded and no model (ONNX, PyTorch, Transformers) runs locally.
Dense 1024-dimensional vectors go into the existing pgvector pipeline; full-text search is unchanged, so hybrid retrieval (keyword + vector, RRF) works as before.

Which route (checked against Hugging Face's public provider mapping): BGE-M3 is served for **feature-extraction by `deepinfra` and `parasail`** (Inference Providers); `hf-inference` lists it only as sentence-similarity. Use either
a **dedicated Inference Endpoint** (`HF_EMBEDDING_ENDPOINT_URL`, preferred for production) or an explicit provider (`HF_EMBEDDING_PROVIDER`). One of them is required together with `HF_TOKEN`; if anything is missing the app logs what, keeps answering with keyword
search, and the CLI refuses to index. There is no fallback to local inference.

Reliability (`HuggingFaceEmbedder`): batches of `HF_BATCH_SIZE`, at most `HF_CONCURRENCY` in flight, `HF_TIMEOUT_S` per request, `HF_MAX_RETRIES` retries with exponential backoff (and `Retry-After`) for 429/5xx/timeouts/connection errors,
credential problems (401/403/404) are configuration errors and are not retried, every response is checked for shape, finiteness and width (`EMBEDDING_DIM` must equal what the service returns: 1024), the token never appears in a log or error.

**Migration (non-destructive).** Migration 0004 adds `embedding_1024` / `embedding_model_1024` next to the original 384-dim `embedding`. Chunk ids, text and metadata are shared, so nothing is duplicated, and each column has its own model id, so vectors of
different models are never compared. The old index keeps answering until you drop it.

```
# 1. set HF_TOKEN, HF_EMBEDDING_ENDPOINT_URL (or HF_EMBEDDING_PROVIDER), EMBEDDING_PROVIDER=huggingface, EMBEDDING_DIM=1024  (restart the app after step 4)
python -m app.knowledge.cli embedding-status
python -m app.knowledge.cli reembed --stats-out docs/embedding_index_stats.json   # batched, progress shown, resumable: if interrupted, run it again
python -m app.knowledge.cli embedding-validate                                    # nothing pending, real service width, self-retrieval of a chunk sample
python scripts/embedding_eval.py                                                  # hosted latency + retrieval quality (docs/embedding_eval_hosted.json)
# 4. restart the app with the new settings; once you are satisfied:
python -m app.knowledge.cli embedding-drop-old --yes                              # refuses unless the new index validates
```
Rollback before the drop: set `EMBEDDING_PROVIDER=onnx`, `EMBEDDING_DIM=384` and restart (the old vectors are still there). After the drop, rolling back means re-embedding with the old provider (`reembed`).
`docs/embedding_baseline_local.json` is the earlier local-CPU measurement (bge-small and a local bge-m3 trial, taken before the hosted decision); it is only the retrieval-quality baseline to compare against, not a benchmark of the hosted service.
