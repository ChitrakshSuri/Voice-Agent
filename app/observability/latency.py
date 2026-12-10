"""Pure latency arithmetic. No I/O, no clocks: timestamps in, milliseconds out.

Input: `t` maps an event name to a time in nanoseconds on ONE monotonic clock (perf_counter_ns). Any event can be
missing; every metric that needs a missing event is None (never 0, never a guess).

Browser measurements: the browser's clock is not synchronised with the server's, so cross-machine intervals use the
server's receipt time of the browser's acknowledgement minus half of the browser's last measured round trip
(`rtt_ms`). That is an ESTIMATE (assumes a symmetric path) and it excludes the audio output device latency.
"""
from typing import Mapping

NS_PER_MS = 1_000_000


def _d(t: Mapping[str, int], later: str, earlier: str) -> float | None:
    a, b = t.get(later), t.get(earlier)
    if a is None or b is None:
        return None
    return round((a - b) / NS_PER_MS, 3)


def _ack_time(t: Mapping[str, int], name: str, rtt_ms: float | None) -> int | None:
    """When the browser event happened, in server clock terms: receipt time minus half the round trip."""
    ts = t.get(name)
    if ts is None:
        return None
    return ts - int((rtt_ms or 0.0) / 2 * NS_PER_MS)


def compute_latencies(t: Mapping[str, int], rtt_ms: float | None = None, end_ns: int | None = None) -> dict[str, float | None]:
    """All per-turn latency metrics, in milliseconds."""
    out: dict[str, float | None] = {}
    # --- user side
    out["speech_duration_ms"] = _d(t, "speech_offset", "speech_onset")
    out["vad_endpoint_ms"] = _d(t, "speech_end", "speech_offset")  # the silence the VAD waits for before firing
    out["stt_final_ms"] = _d(t, "turn_end", "speech_end")  # VAD end-of-speech -> transcript settled
    # --- model side
    out["llm_first_token_ms"] = _d(t, "llm_first_token", "turn_end")  # includes request setup and network
    out["llm_request_to_first_token_ms"] = _d(t, "llm_first_token", "llm_request")
    out["first_chunk_ms"] = _d(t, "first_chunk", "llm_first_token")
    out["llm_total_ms"] = _d(t, "llm_done", "llm_request")
    out["tts_first_audio_ms"] = _d(t, "tts_first_audio_rx", "tts_first_request")  # first text sent -> first audio byte
    out["llm_first_token_to_tts_first_audio_ms"] = _d(t, "tts_first_audio_rx", "llm_first_token")
    out["server_first_audio_ms"] = _d(t, "tts_first_audio_sent", "speech_offset")  # NOT browser-confirmed
    # --- browser truth
    sent = t.get("tts_first_audio_sent")
    started = _ack_time(t, "browser_playback_started", rtt_ms)
    out["browser_playback_ms"] = round((started - sent) / NS_PER_MS, 3) if started is not None and sent is not None else None
    off = t.get("speech_offset")
    out["end_of_speech_to_first_audio_ms"] = (
        round((started - off) / NS_PER_MS, 3) if started is not None and off is not None else None)  # THE user metric
    # --- whole turn
    ended = _ack_time(t, "browser_playback_ended", rtt_ms)
    finish = ended if ended is not None else end_ns
    onset = t.get("speech_onset", t.get("speech_start"))
    out["total_turn_ms"] = round((finish - onset) / NS_PER_MS, 3) if finish is not None and onset is not None else None
    # --- barge-in
    bi = t.get("barge_in")
    stopped = _ack_time(t, "playback_stopped", rtt_ms)
    out["barge_in_to_playback_stopped_ms"] = (
        round(max(0.0, (stopped - bi) / NS_PER_MS), 3) if stopped is not None and bi is not None else None)
    out["barge_in_to_cancel_done_ms"] = _d(t, "tts_cancel_done", "barge_in")
    return {k: (None if v is not None and v < 0 and not k.startswith("barge") else v) for k, v in out.items()}


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in 0..100); None for an empty list."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
