"""Per-turn metrics and the process-wide hub (Prometheus registry, recent turns, SQLite sink, task tracking)."""
import asyncio
import contextlib
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.observability.latency import compute_latencies, percentile
from app.observability.prometheus import Counter, Gauge, Histogram, Registry
from app.observability.store import TurnStore, row_from_record
from app.utils.logging import get_logger

log = get_logger("metrics")

STATUSES = ("completed", "interrupted", "failed", "cancelled")
STAGES = ("audio", "stt", "turn", "chunks", "llm", "tts", "state", "session", "other")
QUEUES = ("audio", "turn", "chunks", "tts_events")
TASK_KINDS = ("audio", "stt", "turn", "chunks", "llm", "tts", "state_msg", "fallback", "watchdog", "other")
PROVIDERS = ("deepgram", "smallest", "claude")
PROVIDER_EVENTS = ("connect_failure", "reconnect", "timeout", "error")
PERCENTILE_METRICS = (
    "stt_final_ms", "llm_first_token_ms", "tts_first_audio_ms", "browser_playback_ms",
    "end_of_speech_to_first_audio_ms", "total_turn_ms", "barge_in_to_playback_stopped_ms", "barge_in_to_cancel_done_ms",
)


def _now_ns() -> int:
    return time.perf_counter_ns()


@dataclass
class TurnMetrics:
    """Everything measured for one turn (one user utterance -> one assistant response = one generation).

    `t` holds event times in ns on the monotonic perf_counter clock. Durations are only ever computed from these.
    The two datetimes are UTC wall-clock stamps for humans/databases and are NEVER used for latency arithmetic."""
    session_id: str
    turn_id: str
    generation_id: int
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    t: dict[str, int] = field(default_factory=dict)
    status: str = "open"
    interrupted: bool = False
    error_type: str | None = None
    completed_at: datetime | None = None
    rtt_ms: float | None = None  # browser round trip, as last reported by the browser
    barge_in_source: str | None = None
    chunks: int = 0
    chunk_chars: int = 0
    stale_audio_dropped: int = 0
    llm_attempts: int | None = None  # >1 means Claude was retried before the first token (adds seconds)
    llm_request_id: str | None = None  # Anthropic's request id: what support asks for when a call was slow
    played_ms: float | None = None
    browser_receive_to_playback_ms: float | None = None  # measured inside the browser: no clock sync needed
    end_ns: int | None = None
    finalized: bool = False

    def mark(self, name: str, ns: int | None = None, once: bool = False) -> None:
        if once and name in self.t:
            return
        self.t[name] = _now_ns() if ns is None else ns


class MetricsHub:
    def __init__(self, settings=None) -> None:
        s = settings
        self.registry = Registry()
        r = self.registry.add
        # ---- counters
        self.turns_total = r(Counter("voice_turns_total", "Finished turns by status.", {"status": STATUSES}))
        self.turns_interrupted = r(Counter("voice_turns_interrupted_total", "Turns cut off by the user (barge-in)."))
        self.turns_failed = r(Counter("voice_turns_failed_total", "Failed turns by failing stage.", {"stage": STAGES}))
        self.task_events = r(Counter("voice_task_events_total", "Asyncio tasks started/finished.",
                                     {"kind": TASK_KINDS, "event": ("started", "completed", "cancelled", "failed")}))
        self.task_leaks = r(Counter("voice_task_leaks_total", "Tasks still alive after their session closed."))
        self.provider_events = r(Counter("voice_provider_events_total", "Provider connection problems.",
                                         {"provider": PROVIDERS, "event": PROVIDER_EVENTS}))
        self.ws_disconnects = r(Counter("voice_ws_disconnects_total", "WebSocket endings by reason.",
                                        {"reason": ("client", "idle_timeout", "max_session", "limit", "error")}))
        self.illegal_transitions = r(Counter("voice_illegal_transitions_total", "State machine events ignored as illegal."))
        self.stale_audio = r(Counter("voice_stale_audio_dropped_total", "Audio chunks of cancelled generations dropped.",
                                     {"where": ("server", "browser")}))
        self.audio_overflow = r(Counter("voice_audio_queue_overflow_total", "Mic frames dropped: the audio queue was full."))
        self.queue_drops = r(Counter("voice_queue_full_drops_total", "Items dropped because a bounded queue was full.",
                                     {"queue": QUEUES}))
        self.duplicate_turns = r(Counter("voice_duplicate_turns_total", "Duplicate turn completions/answers ignored."))
        self.stuck = r(Counter("voice_stuck_stage_total", "Watchdog detections of a stage that stopped draining.",
                               {"stage": STAGES}))
        self.db_dropped = r(Counter("voice_metrics_db_dropped_total", "Turn records not persisted (queue full)."))
        self.sessions_total = r(Counter("voice_sessions_total", "Sessions started."))
        # ---- histograms (seconds)
        self.h_stt = r(Histogram("voice_stt_latency_seconds", "VAD end-of-speech to settled transcript."))
        modes = ("quick", "balanced", "deep")
        tools = ("get_user_profile", "list_projects", "get_project_details", "get_experience_timeline", "get_skills", "search_knowledge", "search_github")
        self.agent_runs = r(Counter("agent_runs_total", "Agent runs by requested mode and outcome.", {"mode": modes, "outcome": ("ok", "fallback", "error", "cancelled")}))
        self.agent_tools = r(Counter("agent_tool_calls_total", "Agent tool calls by tool and outcome.",
                                     {"tool": tools, "outcome": ("ok", "rejected", "timeout", "error")}))
        self.agent_tokens = r(Counter("agent_tokens_total", "Model tokens used by agent runs.", {"mode": modes, "direction": ("input", "output")}))
        self.agent_first_token = r(Histogram("agent_first_token_seconds", "Agent run start to first generated word.", {"mode": modes}))
        self.agent_total = r(Histogram("agent_run_seconds", "Agent run duration.", {"mode": modes}, buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60)))
        self.h_knowledge = r(Histogram("voice_knowledge_retrieval_seconds", "Knowledge lookup before the LLM request (voice turns)."))
        self.h_llm = r(Histogram("voice_llm_first_token_seconds", "Turn end to first Claude token."))
        self.h_tts = r(Histogram("voice_tts_first_audio_seconds", "First text sent to TTS to first audio byte."))
        self.h_e2e = r(Histogram("voice_end_of_speech_to_playback_seconds",
                                 "End of user speech to first audible assistant audio (browser-confirmed)."))
        self.h_total = r(Histogram("voice_turn_total_seconds", "Speech onset to end of playback."))
        self.h_barge = r(Histogram("voice_barge_in_cancellation_seconds", "Barge-in detection to stop/cancel done.",
                                   {"phase": ("playback_stopped", "backend_cancelled")}))
        self.h_qdelay = r(Histogram("voice_queue_delay_seconds", "Time items wait in a queue before being processed.",
                                    {"queue": QUEUES}, buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2)))
        # ---- gauges
        self.active_sessions = r(Gauge("voice_active_sessions", "Open voice sessions."))
        self.active_tasks = r(Gauge("voice_active_tasks", "Running session tasks."))
        self.queue_depth = r(Gauge("voice_pipeline_queue_depth", "Items waiting in pipeline queues (all sessions).", {"queue": QUEUES}))
        self.queue_depth_max = r(Gauge("voice_pipeline_queue_depth_max", "Highest queue depth seen since start.", {"queue": QUEUES}))

        keep = getattr(s, "metrics_recent_turns", 500)
        self.recent: deque[dict] = deque(maxlen=keep)
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._sessions: dict[str, object] = {}
        self._owner_tasks: dict[str, dict[asyncio.Task, str]] = {}  # owner -> live task -> kind
        self.store: TurnStore | None = None
        self._store_path = getattr(s, "metrics_db_path", "") if s is not None else ""
        self._retention_days = getattr(s, "metrics_retention_days", 30)
        self._queue_max = getattr(s, "metrics_db_queue_max", 1000)
        self._started = False

    # ---- lifecycle ----
    async def ensure_started(self) -> None:
        """Open the SQLite store once (idempotent). Failure only disables persistence."""
        if self._started:
            return
        self._started = True
        if self._store_path:
            self.store = TurnStore(self._store_path, self._retention_days, self._queue_max,
                                   on_drop=lambda: self.db_dropped.inc())
            if not await self.store.start():
                self.store = None

    async def close(self) -> None:
        if self.store is not None:
            await self.store.close()
            self.store = None
        self._started = False

    # ---- sessions / tasks ----
    def register_session(self, session_id: str, session) -> None:
        self._sessions[session_id] = session
        self.active_sessions.set(len(self._sessions))
        self.sessions_total.inc()

    def unregister_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self.active_sessions.set(len(self._sessions))

    def track(self, task: asyncio.Task, kind: str, owner: str = "-") -> asyncio.Task:
        """Count a task's life: started -> completed / cancelled / failed. Retrieves the exception so a crashed
        task is never reported only by asyncio's 'exception was never retrieved' at garbage collection."""
        self.task_events.inc(kind=kind, event="started")
        self.active_tasks.inc()
        self._owner_tasks.setdefault(owner, {})[task] = kind

        def done(t: asyncio.Task) -> None:
            self.active_tasks.inc(-1)
            live = self._owner_tasks.get(owner)
            if live is not None:
                live.pop(t, None)
                if not live:
                    del self._owner_tasks[owner]
            if t.cancelled():
                self.task_events.inc(kind=kind, event="cancelled")
            elif t.exception() is not None:
                self.task_events.inc(kind=kind, event="failed")
            else:
                self.task_events.inc(kind=kind, event="completed")

        task.add_done_callback(done)
        return task

    def tasks_alive(self, owner: str) -> int:
        # A task that already finished counts as gone even if its done-callback has not run yet: callbacks are
        # scheduled with call_soon, and awaiting a finished task does not yield to the loop, so the book-keeping
        # can lag behind reality by one iteration. This was the source of the false `task_leak` warnings.
        return sum(1 for t in self._owner_tasks.get(owner, ()) if not t.done())

    def alive_detail(self, owner: str) -> list[dict]:
        """What is still running for an owner: kind, task name and where it is suspended (no user data)."""
        out = []
        for t, kind in self._owner_tasks.get(owner, {}).items():
            if t.done():
                continue
            frames = t.get_stack(limit=1)
            where = f"{frames[0].f_code.co_name}:{frames[0].f_lineno}" if frames else "?"
            out.append({"kind": kind, "name": (t.get_name() or "")[:60], "cancelling": bool(t.cancelling()), "at": where})
        return out

    def provider_event(self, provider: str, event: str) -> None:
        self.provider_events.inc(provider=provider, event=event)

    def observe_queue(self, queue: str, depth: int) -> None:
        if depth > self.queue_depth_max.get(queue=queue):
            self.queue_depth_max.set(depth, queue=queue)

    # ---- turns ----
    def record_turn(self, tm: TurnMetrics) -> dict | None:
        """Finish a turn exactly once: structured log, Prometheus, recent-turns ring, SQLite queue."""
        key = (tm.session_id, tm.turn_id)
        if tm.finalized or key in self._seen:
            self.duplicate_turns.inc()
            log.warning("duplicate_turn_completion", extra={"turn_id": tm.turn_id, "generation_id": tm.generation_id})
            return None
        tm.finalized = True
        self._seen[key] = None
        while len(self._seen) > 4000:
            self._seen.popitem(last=False)
        tm.completed_at = datetime.now(timezone.utc)
        lat = compute_latencies(tm.t, tm.rtt_ms, tm.end_ns)
        if tm.browser_receive_to_playback_ms is not None:
            lat["browser_receive_to_playback_ms"] = round(tm.browser_receive_to_playback_ms, 3)
        rec = {
            "session_id": tm.session_id, "turn_id": tm.turn_id, "generation_id": tm.generation_id,
            "status": tm.status, "interrupted": tm.interrupted, "error_type": tm.error_type,
            "started_at": tm.started_at.isoformat(timespec="milliseconds"),
            "completed_at": tm.completed_at.isoformat(timespec="milliseconds"),
            "browser_confirmed": "browser_playback_started" in tm.t, "rtt_ms": tm.rtt_ms,
            "barge_in_source": tm.barge_in_source, "chunks": tm.chunks,
            "avg_chunk_chars": round(tm.chunk_chars / tm.chunks, 1) if tm.chunks else None,
            "text_chars": tm.chunk_chars, "stale_audio_dropped": tm.stale_audio_dropped,
            "llm_attempts": tm.llm_attempts, "llm_request_id": tm.llm_request_id,
            "played_ms": tm.played_ms,
            "metrics": {k: v for k, v in lat.items() if v is not None},
        }
        self._observe(rec, lat)
        self.recent.append(rec)
        # One structured line per finished turn. No transcript text, no audio.
        level = log.warning if tm.status == "failed" else log.info
        level(f"turn_{tm.status}", extra={k: rec[k] for k in (
            "session_id", "turn_id", "generation_id", "status", "interrupted", "error_type", "browser_confirmed",
            "barge_in_source", "chunks", "avg_chunk_chars", "text_chars", "stale_audio_dropped", "played_ms",
            "llm_attempts", "llm_request_id", "metrics")})
        if self.store is not None:
            self.store.enqueue(row_from_record(rec))
        return rec

    def _observe(self, rec: dict, lat: dict) -> None:
        st = rec["status"]
        self.turns_total.inc(status=st)
        if rec["interrupted"]:
            self.turns_interrupted.inc()
        if st == "failed":
            self.turns_failed.inc(stage=rec["error_type"] or "other")
        sec = lambda v: None if v is None else v / 1000  # noqa: E731
        if st in ("completed", "interrupted", "failed"):
            for hist, name in ((self.h_stt, "stt_final_ms"), (self.h_llm, "llm_first_token_ms"),
                               (self.h_tts, "tts_first_audio_ms"), (self.h_e2e, "end_of_speech_to_first_audio_ms"),
                               (self.h_total, "total_turn_ms")):
                if lat.get(name) is not None:
                    hist.observe(sec(lat[name]))
            if lat.get("barge_in_to_playback_stopped_ms") is not None:
                self.h_barge.observe(sec(lat["barge_in_to_playback_stopped_ms"]), phase="playback_stopped")
            if lat.get("barge_in_to_cancel_done_ms") is not None:
                self.h_barge.observe(sec(lat["barge_in_to_cancel_done_ms"]), phase="backend_cancelled")

    # ---- reading ----
    def collect(self) -> None:
        """Refresh the gauges that are cheapest to compute at scrape time (not on the audio hot path)."""
        totals = {q: 0 for q in QUEUES}
        for s in list(self._sessions.values()):
            with contextlib.suppress(Exception):
                for q, d in s.queue_depths().items():
                    if q in totals:
                        totals[q] += d
        for q, d in totals.items():
            self.queue_depth.set(d, queue=q)
            self.observe_queue(q, d)

    def render(self) -> str:
        self.collect()
        return self.registry.render()

    def turns(self, status: str | None = None, limit: int = 20) -> list[dict]:
        rows = [r for r in reversed(self.recent) if status in (None, "", "all") or r["status"] == status]
        return rows[: max(1, min(limit, 200))]

    def summary(self, status: str | None = None) -> dict:
        self.collect()
        rows = [r for r in self.recent if status in (None, "", "all") or r["status"] == status]
        pct = {}
        for name in PERCENTILE_METRICS:
            vals = [r["metrics"][name] for r in rows if name in r["metrics"]]
            n = len(vals)
            pct[name] = {
                "n": n, "p50": _r(percentile(vals, 50)), "p95": _r(percentile(vals, 95)),
                "p99": _r(percentile(vals, 99)) if n >= 100 else None,  # not meaningful with fewer samples
            }
        return {
            "health": {
                "active_sessions": int(self.active_sessions.get()), "active_tasks": int(self.active_tasks.get()),
                "turns": {s: int(self.turns_total.get(status=s)) for s in STATUSES},
                "queue_depth": {q: int(self.queue_depth.get(queue=q)) for q in QUEUES},
                "queue_depth_max": {q: int(self.queue_depth_max.get(queue=q)) for q in QUEUES},
                "persistence": "sqlite" if self.store is not None and self.store.ready else "off",
            },
            "window": {"turns": len(rows), "status": status or "all"},
            "percentiles": pct,
        }


def _r(v):
    return None if v is None else round(v, 1)
