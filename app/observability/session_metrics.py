"""Per-session collector: gathers the events of the user's speech burst, then of one answer (generation)."""
import time

from app.observability.metrics import MetricsHub, TurnMetrics

BURST_EVENTS = ("speech_start", "speech_onset", "speech_end", "speech_offset", "last_audio_frame", "stt_interim", "stt_final")


class SessionMetrics:
    def __init__(self, hub: MetricsHub, session_id: str) -> None:
        self.hub, self.session_id = hub, session_id
        self.burst: dict[str, int] = {}
        self.turns: dict[int, TurnMetrics] = {}  # open turns by generation id (normally exactly one)
        self.seq = 0
        self.rtt_ms: float | None = None
        self.browser_stale_dropped = 0

    # ---- the user's speech, before any turn exists ----
    def burst_mark(self, name: str, ns: int | None = None, once: bool = False) -> None:
        if once and name in self.burst:
            return
        self.burst[name] = time.perf_counter_ns() if ns is None else ns

    def burst_reset(self) -> None:
        self.burst = {}

    # ---- turns ----
    def begin_turn(self, generation_id: int) -> TurnMetrics:
        for g in list(self.turns):  # a new answer supersedes any still-open turn
            self.finish(g, "cancelled", "superseded")
        self.seq += 1
        tm = TurnMetrics(self.session_id, f"t{self.seq}", generation_id, rtt_ms=self.rtt_ms)
        tm.t.update(self.burst)
        self.turns[generation_id] = tm
        return tm

    def rekey(self, old: int, new: int) -> None:
        """The same turn continues under a new generation (e.g. the spoken fallback after a timeout)."""
        tm = self.turns.pop(old, None)
        if tm is not None:
            tm.generation_id = new
            self.turns[new] = tm

    def get(self, generation_id: int | None) -> TurnMetrics | None:
        return self.turns.get(generation_id) if generation_id is not None else None

    def current(self) -> TurnMetrics | None:
        return self.turns[max(self.turns)] if self.turns else None

    def mark(self, generation_id: int | None, name: str, once: bool = False) -> None:
        tm = self.get(generation_id)
        if tm is not None:
            tm.mark(name, once=once)

    def finish(self, generation_id: int | None, status: str, error_type: str | None = None) -> dict | None:
        """Close a turn once. Safe to call repeatedly (a second call is counted as a duplicate and ignored)."""
        tm = self.turns.pop(generation_id, None) if generation_id is not None else None
        if tm is None:
            return None
        if status == "completed" and tm.error_type:  # it ended, but only via a fallback / after an error
            status = "failed"
        tm.status = status
        tm.error_type = error_type or tm.error_type
        tm.interrupted = tm.interrupted or status == "interrupted"
        tm.end_ns = time.perf_counter_ns()
        tm.rtt_ms = self.rtt_ms if self.rtt_ms is not None else tm.rtt_ms
        return self.hub.record_turn(tm)

    def finish_all(self, status: str, error_type: str | None = None) -> None:
        for g in list(self.turns):
            self.finish(g, status, error_type)
