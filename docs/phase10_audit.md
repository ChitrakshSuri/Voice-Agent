# Phase 10 architecture audit

Written before any Phase 10 code. It describes what the repository actually does today (Phases 1-9), where it differs from the Phase 10 brief, and what is missing.

## Differences from the brief
- TTS is **Smallest AI Lightning** (`app/providers/tts_smallest.py`), not Cartesia. The provider interface (`tts_base.py`) is neutral, so metrics are keyed by a `provider` label, not by vendor-specific code.
- Python is 3.12 (Docker image). Frontend is a separate nginx container on :3000 that proxies `/ws` and `/health` to the backend on :8001/:8000.
- A `generation_id` already exists in disguise: `Session._answer_id` / `TTSStage.answer_id` (incremented per answer and on every cancel). It is not yet exposed to the browser.

## Pipeline stages (per session, all asyncio tasks joined by queues)
| Stage | Where | Task / queue |
|---|---|---|
| WebSocket receive | `Session.run` | receive loop; `_on_audio` puts frames in `_audio_q` (bounded, 250 frames, drop-oldest) |
| VAD + gate + pre-roll | `_audio_loop`, `vad_model.py`, `vad_state.py` | task `audio`, inline ONNX (~0.3 ms / 32 ms chunk) |
| STT | `stt_deepgram.py`, `_stt_loop` | task `stt`, provider WebSocket with own reconnect/backoff |
| Turn detection | `turn_detector.py`, `_turn_loop` | task `turn`, `_turn_q` (unbounded) |
| LLM | `llm_claude.py`, `_llm_main` | one task per answer |
| Chunker | `chunker.py` (pure) + `_chunk_loop` | task `chunks`, `_chunk_q` (unbounded) |
| TTS | `tts_stage.py`, `tts_smallest.py` | stage event task + provider supervisor/sender/keepalive tasks |
| State machine | `conversation_state.py` | pure, `Session._fire` |
| Supervision | `Session._supervise/_guard` | restarts crashed loops, bounded |

## Existing logging and timing
- JSON logs with `session_id` (`utils/logging.py`). Per-turn timing exists but is scattered over several lines: `speech_start` (onset/detected ms), `speech_end` (utterance ms), `turn_end` (`speech_end_to_final_ms`), `first_chunk` (first delta -> first chunk), `chunk_ready` (`ms_since_turn_end`), `turn_metrics` (TTS stage: turn_end -> first audio *sent*), `state_transition` (with ms in previous state), `session_closed` (state totals).
- **No single record per turn, no turn/generation ids in logs, no percentiles, no persistence, no /metrics.**

## Missing metrics (what Phase 10 adds)
1. One correlated record per turn (session_id, turn_id, generation_id).
2. VAD end-of-speech measured from the *physical* end of speech (the VAD waits `min_silence_ms` before it fires; that wait is real latency the user feels).
3. **Browser truth:** the server only knows when audio was *sent*. It never learns when the browser received or played it, so "end of speech to first audible response" cannot be measured. The only browser messages today are `playback_started` / `playback_ended` (no generation, no timing, no played duration).
4. Barge-in: no measurement of "barge-in detected -> audio stopped" or "-> backend cancel done".
5. Task / queue / provider-failure counters; queue depth; queue delay.

## Race conditions and stale-audio risks found
- **Stale audio after a cancel.** The server drops events of a cancelled answer in `TTSStage._on_event` (`_cur is None`), and the WebSocket preserves order, so `clear_audio` followed by new audio is safe in practice. But binary frames carry no generation id, so the **browser cannot prove** a chunk belongs to the current response. A delayed/reordered frame (different transport later, or a late frame racing a `clear_audio`) would play. Fix: generation id on every audio frame and on `clear_audio`; the browser rejects stale ones.
- `playback_ended` can arrive for an old generation after a new answer began (flush emits one). Today this is handled only by the `_tts_done` guard. Acks must carry the generation.
- Audio header read for a frame must be captured before any `await` (a cancel between the check and the send would otherwise stamp the frame with the next generation).
- Duplicate turn processing: nothing prevents the same `TurnEnd` being answered twice if a future change re-queues it. Add an idempotency guard.

## Memory / task / queue leak risks
- `_turn_q` and `_chunk_q` are **unbounded**. `_audio_q` is bounded.
- Fire-and-forget tasks are tracked in `Session._bg` and cancelled on close, but nothing *measures* leaks: no count of tasks started/finished/cancelled/failed, and nothing asserts zero active tasks after a session ends.
- Provider reconnect attempts and failures are only logged, not counted.
- A silently stuck stage (queue full and not draining) is not detected; only the per-state timers exist.

## Where timestamps can be taken without blocking
All hooks are plain `time.perf_counter_ns()` reads plus a dict store, executed where the event already happens (`_on_vad_event`, `_on_stt_event`, `_run_llm_turn`, `_chunk_loop`, `TTSStage._on_event`, `Session._on_text` for browser acks). Persistence (SQLite) and aggregation never run in those paths: finished turns are handed to a bounded queue drained by a background writer that uses a single worker thread.

## Measurement limitations (to be documented in the README)
- Browser clock is not synchronised with the server. Browser timestamps are used only as **durations measured entirely inside the browser**. Cross-machine intervals use server receipt time of the acks minus half of the browser's last measured round trip (an estimate, not a measurement).
- "First audible" is the moment the browser *scheduled* audio on its `AudioContext` clock; output-device latency (tens of ms, hardware dependent) is not included.
