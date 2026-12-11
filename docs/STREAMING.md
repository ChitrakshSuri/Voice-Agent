# AUDÉ: streaming architecture, event protocol and retrieval audit

What the code actually does today, how each stage was classified, what was measured against real providers and what was only
tested with mocks. Every number below says which of the two it is.

## 1. Data flow

```
TEXT   browser /chat ── POST /api/knowledge/ask/stream (SSE) ──► FastAPI (api.py)
                                                                   │  asyncio.Queue  (deltas, activity)
                                                                   ▼
                          LangGraphAgent.stream ─► _pumped (own task) ─► StateGraph: init ► retrieve ► call_model ◄► tools ► finalize
                                                                                         │ llm.astream (langchain-anthropic → Claude, streamed)
                                                          tools: SQL tools + hybrid search (public AND verified only)
                          ◄── event: agent / delta{text,seq} / done{answer,sources,request_id,deltas} / error ──┘

VOICE  mic ─20 ms PCM16 frames─► WS /ws ─► Session
          audio queue(250, drop-oldest) ─► Silero VAD + gate ─► Deepgram nova-3 WS (interim_results)
          ◄─ transcript{final:false} immediately ─ transcript{final:true} ─► turn detector (VAD end + STT settled)
          ─► LangGraphAgent.stream (channel=voice) ── text deltas ──► sentence chunker ──► chunk queue(512)
          ─► TTSStage ─► Smallest AI WS (one request per sentence) ── audio as it arrives ──► WS binary [gen id][PCM16]
          browser: GenerationFilter ─► PcmPlayer (gapless scheduling) ─► speakers
          barge-in: VAD / browser hint ─► cancel LLM task ─► TTSStage.cancel ─► clear_audio{gen} + provider cancel ─► player flush
```

## 2. Classification

| Stage | Class | Evidence / caveat |
|---|---|---|
| Mic → server | Fully streaming | 20 ms frames, bounded queue (250, drops oldest, counted) |
| Silero VAD, endpointing | Fully streaming | per 32 ms chunk; turn ends on VAD end **and** STT settled (1.5 s fallback) |
| Deepgram STT | Fully streaming | live WS, `interim_results`; interim forwarded at once |
| LangGraph → Claude | Fully streaming (text path: bounded hold-back) | deltas yielded as they arrive. On a tool-capable **text** turn the first ≤160 characters are held, so a "Let me check…" preamble before a tool call is never shown (`graph.NARRATION_HOLD_CHARS`). Voice has no hold-back |
| Text SSE | Fully streaming | one event per delta, `X-Accel-Buffering: no` |
| Sentence chunker | Fully streaming | incremental, sentence-granular, comma break for the first chunk, 200-char safety valve |
| Smallest AI TTS | **Partially** streaming | persistent WS; input is sentence-sized requests (not word-level), audio returns as it is generated and is forwarded immediately |
| Browser playback | Fully streaming | gapless scheduling, generation-id filter, flush on clear |
| Retrieval (hybrid) | Buffered (per call) | one SQL round-trip per search; not a stream by nature |
| Reranker | Not implemented | see §5 |

Bounded queues: audio 250, turns 32, chunks 512 (all drop-and-count, never block the producer); STT events 500 interims,
TTS events 1000 audio frames (new; finals / errors / done are never dropped). The SSE queue is bounded by `max_tokens`; its
non-essential activity events are capped at 256.

## 3. Event protocol

**Text (SSE)** `POST /api/knowledge/ask/stream`: `event: agent` `{type, session_id, tool?, status?, duration_ms?, summary}`
(types: `agent.started`, `agent.mode_selected`, `tool.started|completed|failed`, `knowledge.search_started|completed`,
`agent.response_started`, `agent.fallback`, `agent.completed`, `agent.cancelled`, `agent.failed`; never arguments, prompts or
hidden reasoning). `event: delta` `{text, seq}` (seq = 1, 2, 3 …). `event: done` the `/ask` payload (`answer`, `sources`,
`grounded`, `thinking_mode`, `model`, `execution`) plus `request_id` and `deltas`. `event: error` `{message}`. Closing the
connection cancels the run (the partial text stays in the client).

**Voice (WebSocket)**: unchanged audio contract. Binary = `[uint32 LE generation_id][PCM16]`. Server → browser: `audio_format`,
`features`, `state`, `transcript{text, final, role}`, `vad`, `clear_audio{generation_id}`, `interrupted{heard, generation_id}`,
`mode_set`, `error`, `agent_event`. Browser → server: raw 16 kHz PCM16, `audio_received`, `playback_started`, `playback_ended`
(`reason: drained|flushed`, `played_ms`, `stale_dropped`), `barge_in_hint`, `set_mode`, `seed_context`, `ping`.
New and additive: assistant captions carry `turn_id` and `generation_id` (`AssistantTranscript`), and `interrupted` carries
`generation_id`. User captions are unchanged byte for byte. Live assistant captions are cumulative text, now coalesced to one per
`ASSISTANT_CAPTION_INTERVAL_MS` (50); the final caption always carries the complete text.

The suggested names (`stt.partial`, `llm.delta`, …) were **not** introduced: the existing events already express the same
transitions and the client contract is stable. There are no per-frame sequence numbers on audio: ordering comes from the single
WebSocket (TCP) plus the generation id. Sessions are identified in logs and agent events, not on the wire.

## 4. Cancellation and barge-in

* Voice barge-in (VAD or browser hint): estimate what was heard → cancel the LLM task → `TTSStage.cancel` bumps the generation,
  sends `clear_audio(generation)` first, then cancels the provider (socket closed, outbox and pending events dropped) → the browser
  flushes and rejects any later chunk of that generation or older → listening resumes; the next utterance is a new turn.
* **Defect found and fixed**: closing LangGraph's `astream` did not cancel a node blocked on the model or a tool. LangGraph's own
  cleanup waits for it, so a text Stop or a voice barge-in left the model generating with its output discarded. The graph now runs
  in a task owned by `LangGraphAgent._pumped`, node tasks are registered (`_tracked`) and cancelled first. Mock A/B on a real
  socket: original code 0 of 5 cancelled in time; fixed 5 of 5 in ≈10 ms. Real server log: `agent_graph_stopped nodes_cancelled=1`.
* **Latency fix (voice)**: when the agent starts a tool call the chunker is flushed, so narration like "Let me check." is spoken
  while the tool and the next model call run. Real log evidence of the problem: that sentence was held ≈2.4 s.

## 5. Retrieval audit

| Question | Finding |
|---|---|
| Dense | Cloudflare Workers AI `@cf/baai/bge-m3`, 1024 dims, `knowledge_chunks.embedding_1024 vector(1024)`, HNSW `vector_cosine_ops`, cosine (`<=>`, score `1−distance`). Live DB: 413 chunks, all with model id `cf:@cf/baai/bge-m3:1024`; 399 also keep the legacy 384-dim BGE-small vector (kept, unused for queries). Query vectors only match chunks of the same model id |
| Sparse | PostgreSQL FTS: generated `tsv` column (`to_tsvector('english', heading ‖ content)`), GIN index, `to_tsquery` on an OR-joined stopword-filtered term string, ranked with `ts_rank_cd` |
| Hybrid | `KnowledgeService.search`: 20 FTS + 20 vector candidates, reciprocal rank fusion `1/(60+rank)`, merged by `chunk_id`; vector-only hits need cosine ≥ 0.25; verified rows sort first; final `top_k` (tool arg 1–10, default 5). 20 / 60 / 0.25 / the 1.0 s embed timeout are **not** configurable. No per-document de-duplication |
| Invoked in production? | Yes on the text and voice agent paths, as the `search_knowledge` / `search_github` tools (seen in live runs). The model decides when; `AGENT_PRERETRIEVE` is `off`. If embedding fails, search silently degrades to FTS (warning logged; 0 occurrences in the live log) |
| Reranker | **Absent.** No cross-encoder, MMR or rerank code anywhere in `app/`; only a TODO in `docs/retrieval_miss_diagnostic.md`. None was added |
| Structured | SQL tools: profile, introduction, certifications, projects, project details, experience timeline (months), skills, GitHub repos. Counts/dates come from those tools' fields. Routing of exact questions to them is by tool descriptions and the system prompt (the rule-based router only runs on the pre-retrieve / non-agent paths) |
| Security | Every read goes through `repository._vis()`: visitors get `verification_status='verified' AND visibility='public'` in the SQL `WHERE` (before `LIMIT`), for FTS, vector, chunks, projects, experience, skills, education, certifications, GitHub repos and the introduction. The tool registry's `public_only` is fixed at construction (never a model argument). `include_private` on REST needs the admin token (403 otherwise). The MCP server exposes only the 9 read-only tools with `public_only=True`. `github_repo(full_name)` has no filter but is reachable only from the ingestion CLI |
| Sources | tools return `sources` → accumulated in graph state → `public_sources` (dedup by ref) → `done.sources` and `grounded`. **Voice does not send sources to the browser** (no UI for them) |

Risks recorded, not changed (out of scope): `/api/knowledge/projects[/slug]` return `SELECT *` rows (all columns of public
verified projects); some aggregate sources are labelled "verified" by constant; one long document can fill all `top_k` slots.

## 6. Measurements

**Real providers**
| Measurement | Result |
|---|---|
| Text, Haiku, one tool call: first delta / total | 2.2–2.7 s / 2.5–3.8 s (2 runs) |
| Text, Sonnet (Balanced), no tool: first delta / total | 2.3 s / 4.5 s |
| Text, Sonnet (Balanced), 1–3 tool calls: first delta / total | 6.5–8.1 s / 6.6–10.7 s (3 runs) |
| Stop → server stopped the model task (real Claude) | 0–2 ms after the client closed (same-host clocks) |
| Smallest TTS (live test, 6.6 s of audio) | first audio 197 ms pre-connected, 142 ms warm; whole answer in 1630 ms (4.0× real time); cancel → next answer's first audio 307 ms |
| Voice turns recorded in the app log by an earlier real session (3 turns, **before** the changes in this document, Balanced mode with a lookup) | end of speech → first audible: 2.6 / 4.8 / 5.2 s; VAD endpoint 512 ms; STT final 229–269 ms; LLM first token 1.5–1.9 s; first chunk 29 ms / 2.3 s / 2.4 s; TTS first audio 150–163 ms; browser receive → play 62 ms; barge-in → cancel done 2–3 ms |

**Mocks (timing and order, not speed)**: first delta reaches the client while the model is blocked mid-answer; Stop cancels the
model in ≈10 ms; barge-in → `clear_audio` in 20–26 ms; narration is audible while the next model call is blocked.

## 7. Not verified

* A real voice call after these changes: it would use one of the visitor's eight daily calls, and the quota was neither reset nor
  bypassed. The voice path is covered with mocked providers through the real session code, the real browser client against a scripted
  server socket, and the live TTS/STT tests individually. The expected effect of the narration flush on real latency is unmeasured.
* End of speech → first audible on the real chain after the change; real interruption-to-silence on real hardware.
* Output-device latency is not in any number (browser reports are RTT/2 estimates).
