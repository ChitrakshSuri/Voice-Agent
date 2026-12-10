# Phase 10.1: task-leak investigation and latency outlier

All numbers below were measured on the developer's machine with the real providers unless marked MOCKED.
Nothing is projected. n is stated everywhere.

## 1. Task leak

**Warning source:** `Session._log_closed` (`app/session.py`) emits `task_leak` when `MetricsHub.tasks_alive(session_id)` is
non-zero after the shutdown steps.

**Reproduction (REAL providers, `scripts/ws_driver.py`):** the warning now names the task. In 3 of 3 early real runs:
`{"kind": "tts", "name": "tts-events", "cancelling": false, "at": "?"}`. `cancelling: false` plus no stack frame
means the task had *already finished on its own* and had never been cancelled.

**Root cause: a false positive in the monitor, not an orphaned task.** `TTSStage._event_loop` ends by itself when its
provider closes (the provider emits `closed`). `TTSStage.close()` then does `await task` on an already finished task, which
does not yield to the event loop. The hub's done-callback (scheduled with `call_soon`) had therefore not run yet when
`_log_closed` counted live tasks, so the counter still said 1. Mocked-provider scenarios (12 of them) never hit this
because their event loops end a different way. Only the real provider timing exposed it.

**Fix:** `MetricsHub.tasks_alive` counts tasks that are not `done()` instead of trusting callback book-keeping; the warning
carries `tasks: [{kind, name, cancelling, at}]` so a real leak can be identified from one log line. The warning is not
suppressed: a task that is genuinely still running is still reported (tested).

**After (REAL):** 4 real sessions (normal, 2 turns, hang-up while listening / speaking): `tasks_leaked: 0`,
`voice_task_leaks_total 0`, `voice_active_tasks 0`, `voice_active_sessions 0`.

**Regression tests** (`tests/test_task_lifecycle.py`, MOCKED providers, 16 tests): the exact "finished but callback not run"
window; a really running task is reported with kind/name/location; normal completion and 3 turns; disconnect while
listening / thinking / speaking; barge-in during LLM / TTS / playback followed by a working next turn; 4 repeated
interruptions; STT failure; TTS failure; 6 concurrent sessions (half hang up mid-speech); `close()` twice; and, at the
provider level with `asyncio.all_tasks()` before/after, SmallestTTS (cancel, reconnect, close) and DeepgramSTT (dropped
connection, reconnect, close) leave no task behind.

## 2. Task ownership map

| Task | Created in | Owner | Ends when | Cancelled by | Awaited by |
|---|---|---|---|---|---|
| audio loop, STT event loop, turn loop, chunk loop, watchdog | `Session._spawn` (supervised, restartable) | Session | session close | `_close_steps` (`_cancel`) | `_cancel` |
| LLM turn | `_begin_llm_turn` (`_llm_task`) | Session, keyed by generation | answer done / new speech / barge-in / close | `_cancel_llm`, `_close_steps` | `_cancel` |
| state messages, fallbacks, crash handlers | `Session._spawn_bg` (`_bg`) | Session | done | `_close_steps` | `gather` in `_close_steps` |
| TTS event loop (`tts-events`) | `TTSStage.start` | TTSStage (tracked by the session) | provider `closed` event or `close()` | `TTSStage.close` | `TTSStage.close` |
| TTS cancel / listen timer | `TTSStage.cancel`, `_on_listening` | TTSStage | done | `TTSStage.close` | `TTSStage.close` |
| Smallest supervisor, sender, keepalive | `SmallestTTS.start`, `_run` | provider | `close()`; sender/keepalive on every connection end | `close()`, `finally` in `_run` | same |
| socket aborter | `SmallestTTS._drop_connection`, `cancel` | provider | `ws.close()` bounded to 1 s | none (self-terminating) | none |
| Deepgram supervisor, keepalive | `DeepgramSTT.start`, `_run` | provider | `close()` | `close()`, `finally` | same |

Provider-internal tasks are not counted by the hub; they are covered by the `all_tasks()` provider tests above.

## 3. The ~5 s outlier

**Identified (SQLite, REAL):** session `db33b09655c3`, turn `t4`. Timeline (ms): STT final 315, **Claude first token
4968**, TTS first audio 160, speech end to first audible audio 6033.
The slowest stage is Claude's first token (turn end to first token), 5x its normal value (p50 968, n=23).

**Root cause: not established.** The turn's log lines (retry count, request id) were lost when the container was rebuilt,
so it cannot be told whether it was a retry with backoff or a slow Anthropic response. It is **unreproduced**: 25 further
real Claude calls (cold connection, warm, after 25 s idle) gave 661 to 1465 ms, all single attempt.
Instrumentation added so that the next one explains itself: `llm_slow_first_token` warning (above 2.5 s) with
`attempts`, `request_id`, `input_tokens`; and `llm_attempts` / `llm_request_id` on every turn record.

### What is measured about each stage (REAL, this machine)

| Stage | Measurement | n |
|---|---|---|
| Claude TTFT, cold connection | 796 / 872 / 916 ms | 3 |
| Claude TTFT, warm client | p50 848, 739 to 1205 ms | 8 |
| Claude TTFT, after 25 s idle | 661, 887 ms | 2 |
| Claude TTFT, full prompt (3152 chars) vs 80-char prompt, interleaved | p50 1035 vs 736 ms (suggestive only, noisy) | 6 each |
| Smallest TTS first audio, warm socket | 146 to 240 ms for 17, 62 and 128 chars (no length effect) | 12 |
| Smallest TTS, fresh socket incl. connect | 243 to 290 ms | 4 |
| Deepgram connect from the container | median 1382 ms; 14 of 15 ok, one 8 s timeout, others 3 to 4 s | 15 |
| Same TCP+TLS from the host without Docker (curl) | TCP 0.3 to 1.4 s, TLS done 0.6 to 4.0 s, one total hang (10 s) | 15 |
| Whole pipeline, completed turns (DB) | STT p50 278, LLM p50 968, TTS p50 158, end of speech to first audio p50 2006, max 6033 | 21 to 23 |

Correction to earlier numbers: the "1.0 to 1.4 s" quoted before was *turn end to first audio sent*. Measured from the end
of the user's speech to audible sound it is about **2.0 s** (p50), because it also contains the 500 ms VAD silence wait and
the STT final.

### TTS first-byte variability (150 to 1300 ms in the logs)

Single requests on a warm socket are 146 to 240 ms. The 480 / 598 / 1301 ms values were the 2nd and 3rd sentence sent
back to back: the service renders one request at a time per connection, so request N also waits for the audio of requests
1..N-1. It is queueing behind the same answer, not slowness, and does not delay the first audible sound. The log now has
`request_no` on `tts_ttfb` so this is visible. Connection reuse already works (one socket per session, pre-connected).

### Deepgram stalls are the network path, not the code

A first connect sometimes takes 3 to 10 s (`timed out during opening handshake`) and an established socket sometimes
dies with `keepalive ping timeout` (no pong for 5 s). The same stalls happen with plain `curl` from the host, so this is the
route from this machine to the Deepgram edge, not Docker and not DNS (DNS took 10 to 160 ms).
Mitigations made (all tested): `open_timeout_s` 10 to 4 s (healthy handshake is 0.9 to 1.8 s, so a stalled attempt is
retried 6 s sooner); the offline backlog is trimmed of silence before replay (the replay runs at 1.2x real time, so a 4 s
connect delay used to take about 20 s to catch up and the first transcripts arrived after the turn was already dropped as
late); `stt_connected` now logs `handshake_ms`, `replay_took_ms`, `silence_trimmed_ms`; `stt_connection_error` logs the close
reason.

## 4. Remaining risks

* A user who speaks in the first 1 to 4 s of a call, while the Deepgram socket is still opening, still gets a late first
  transcript (REAL driver runs showed it). The mic indicator could wait for the first `stt_connected`.
* The 5 s outlier recurs only if Anthropic is slow; the warning will now say why.
* The latency numbers come from a small sample on one network; p95/p99 need the benchmark run (Phase 10 step 11, not
  done yet).
* Provider-internal tasks are verified by tests, not by the hub, so a leak there would not raise `task_leak`.

## 5. Recommendations (by evidence)

1. Cut the end-of-speech wait: it is about 500 ms VAD silence + about 280 ms STT final out of about 2.0 s. Try the VAD
   silence at 300 to 350 ms and let Deepgram's `speech_final` end the turn, then measure false cut-offs.
2. Claude first token is the largest single block (p50 968 ms). Test a shorter system prompt with a larger sample (the 6-vs-6
   run suggests about 300 ms but is noisy), and measure a first sentence generated with a tiny max_tokens.
3. Gate the "listening" UI (or buffer visibly) until Deepgram is connected, and try a closer Deepgram region if one exists.
