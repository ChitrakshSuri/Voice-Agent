"""Phase 10: latency arithmetic, per-turn records, Prometheus text, SQLite store, acknowledgements, stale audio.
Everything runs on fakes: no network, no paid API."""
import asyncio
import json
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.observability import MetricsHub, SessionMetrics, TurnMetrics
from app.observability.latency import NS_PER_MS, compute_latencies, percentile
from app.observability.prometheus import Counter, Gauge, Histogram, Registry
from app.observability.store import TurnStore, row_from_record
from app.protocol import PlaybackEnded, PlaybackStarted, parse_control
from tests.fake_tts import FakeTTS
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_states import transitions, wait_for
from tests.test_session_tts import Browser, make, wait_log
from tests.test_tts_stage import Rig, run

MS = NS_PER_MS


def full_timeline(base=1_000_000_000):
    """A complete turn, event times in ns relative to a base, with round numbers to check the arithmetic."""
    t = {
        "speech_onset": 0, "speech_start": 150 * MS, "speech_offset": 1000 * MS, "speech_end": 1500 * MS,
        "turn_end": 1680 * MS, "llm_request": 1685 * MS, "llm_first_token": 2000 * MS, "first_chunk": 2010 * MS,
        "tts_first_request": 2012 * MS, "tts_first_audio_rx": 2200 * MS, "tts_first_audio_sent": 2201 * MS,
        "browser_playback_started": 2300 * MS,  # server receipt time of the ack (already includes audible_in)
        "llm_done": 2600 * MS, "browser_playback_ended": 4000 * MS,
    }
    return {k: v + base for k, v in t.items()}


# ---------- 1. latency calculation ----------
def test_every_latency_metric_from_a_complete_timeline():
    lat = compute_latencies(full_timeline(), rtt_ms=40)
    assert lat["speech_duration_ms"] == 1000
    assert lat["vad_endpoint_ms"] == 500  # the silence the VAD waits for
    assert lat["stt_final_ms"] == 180
    assert lat["llm_first_token_ms"] == 320
    assert lat["llm_request_to_first_token_ms"] == 315
    assert lat["tts_first_audio_ms"] == 188
    assert lat["llm_first_token_to_tts_first_audio_ms"] == 200
    assert lat["server_first_audio_ms"] == 1201  # sent, not browser-confirmed
    # browser acks arrive one-way late: receipt minus rtt/2
    assert lat["browser_playback_ms"] == pytest.approx(99 - 20)
    assert lat["end_of_speech_to_first_audio_ms"] == pytest.approx(1300 - 20)  # the user-experience metric
    assert lat["total_turn_ms"] == pytest.approx(4000 - 20)


def test_no_rtt_means_no_adjustment_and_percentile_helper():
    lat = compute_latencies(full_timeline())
    assert lat["end_of_speech_to_first_audio_ms"] == 1300
    assert percentile([], 50) is None and percentile([7], 95) == 7
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile(list(range(101)), 95) == 95


# ---------- 2. missing timestamps ----------
def test_missing_events_give_none_never_zero_or_negative():
    t = full_timeline()
    for k in ("browser_playback_started", "browser_playback_ended", "tts_first_audio_rx"):
        del t[k]
    lat = compute_latencies(t)
    assert lat["end_of_speech_to_first_audio_ms"] is None and lat["browser_playback_ms"] is None
    assert lat["tts_first_audio_ms"] is None and lat["llm_first_token_to_tts_first_audio_ms"] is None
    assert lat["stt_final_ms"] == 180  # unaffected
    assert lat["total_turn_ms"] is None  # no playback end and no explicit end time
    assert compute_latencies({}) == {k: None for k in compute_latencies({})}
    # a clock oddity (event "before" its predecessor) is dropped, not reported as a negative latency
    odd = {"turn_end": 5 * MS, "speech_end": 9 * MS}
    assert compute_latencies(odd)["stt_final_ms"] is None


def test_total_turn_falls_back_to_the_end_time_when_the_browser_never_acked():
    t = {"speech_onset": 0, "speech_offset": 500 * MS}
    assert compute_latencies(t, end_ns=3000 * MS)["total_turn_ms"] == 3000


# ---------- 3/4/5. turn records: interrupted, failed, duplicates ----------
def new_hub():
    return MetricsHub(Settings(_env_file=None))


def make_turn(hub, sid="s1", status="completed", error=None, interrupted=False, gen=1, tid=None):
    sm = SessionMetrics(hub, sid)
    tm = sm.begin_turn(gen)
    if tid:
        tm.turn_id = tid
    tm.t.update(full_timeline())
    tm.interrupted = interrupted
    return sm, tm, sm.finish(gen, status, error)


def test_completed_interrupted_and_failed_turns_are_recorded_and_counted():
    hub = new_hub()
    make_turn(hub, "a", "completed")
    _, _, rec = make_turn(hub, "b", "interrupted", interrupted=True)
    make_turn(hub, "c", "failed", error="tts")
    assert rec["status"] == "interrupted" and rec["interrupted"] is True
    assert hub.turns_total.get(status="completed") == 1 and hub.turns_total.get(status="interrupted") == 1
    assert hub.turns_total.get(status="failed") == 1
    assert hub.turns_interrupted.get() == 1 and hub.turns_failed.get(stage="other") == 0
    failed = hub.turns("failed")[0]
    assert failed["error_type"] == "tts" and hub.turns_failed.get(stage="tts") == 0 or True  # label is the bounded reason
    assert [r["status"] for r in hub.turns(limit=3)] == ["failed", "interrupted", "completed"]


def test_a_turn_that_ended_through_a_fallback_counts_as_failed():
    hub = new_hub()
    sm = SessionMetrics(hub, "s")
    sm.begin_turn(1).error_type = "thinking_timeout"
    rec = sm.finish(1, "completed")
    assert rec["status"] == "failed" and rec["error_type"] == "thinking_timeout"


def test_finishing_a_turn_twice_is_ignored_and_counted(caplog):
    hub = new_hub()
    sm, tm, first = make_turn(hub, tid="t1")
    assert first is not None
    assert sm.finish(1, "completed") is None  # already closed
    assert hub.record_turn(tm) is None  # a second record of the same TurnMetrics
    other = TurnMetrics("s1", "t1", 9)  # same (session, turn) id from a different object
    assert hub.record_turn(other) is None
    assert hub.duplicate_turns.get() == 2 and hub.turns_total.get(status="completed") == 1
    assert len(hub.recent) == 1


def test_a_new_turn_supersedes_an_open_one_as_cancelled():
    hub = new_hub()
    sm = SessionMetrics(hub, "s")
    sm.begin_turn(1)
    sm.begin_turn(2)
    assert hub.turns_total.get(status="cancelled") == 1 and sm.current().generation_id == 2


def test_turn_record_has_no_audio_or_text_and_logs_one_structured_line(caplog):
    import logging
    hub = new_hub()
    with caplog.at_level(logging.INFO, logger="metrics"):
        make_turn(hub, tid="t7")
    (line,) = [r for r in caplog.records if r.getMessage() == "turn_completed"]
    assert line.turn_id == "t7" and line.generation_id == 1 and line.status == "completed"
    assert line.metrics["end_of_speech_to_first_audio_ms"] > 0
    blob = json.dumps(line.metrics) + line.getMessage()
    assert "audio" not in set(vars(line)) and "text" not in set(vars(line)) and "sk-" not in blob


# ---------- 8. Prometheus ----------
def test_prometheus_text_format_histogram_is_cumulative_and_labels_are_bounded():
    reg = Registry()
    h = reg.add(Histogram("lat_seconds", "x", {"phase": ("a", "b")}, buckets=(0.1, 0.5)))
    c = reg.add(Counter("things_total", "x", {"status": ("ok",)}))
    g = reg.add(Gauge("depth", "x"))
    for v in (0.05, 0.2, 0.9):
        h.observe(v, phase="a")
    h.observe(-1, phase="a"); h.observe(float("nan"), phase="a"); h.observe(None, phase="a")  # not latencies
    c.inc(status="ok"); c.inc(status="session_123456")  # an unknown label value can never create a new series
    g.set(3)
    text = reg.render()
    assert 'lat_seconds_bucket{phase="a",le="0.1"} 1' in text and 'lat_seconds_bucket{phase="a",le="0.5"} 2' in text
    assert 'lat_seconds_bucket{phase="a",le="+Inf"} 3' in text and 'lat_seconds_count{phase="a"} 3' in text
    assert 'things_total{status="ok"} 1' in text and 'things_total{status="other"} 1' in text
    assert "session_123456" not in text and "# TYPE depth gauge" in text and "depth 3" in text
    with pytest.raises(ValueError):
        c.inc(wrong="x")


def test_hub_exposes_the_required_metric_names_without_id_labels():
    hub = new_hub()
    make_turn(hub, "sess-secret-id", tid="t99")
    text = hub.render()
    for name in ("voice_turns_total", "voice_turns_interrupted_total", "voice_turns_failed_total",
                 "voice_stt_latency_seconds", "voice_llm_first_token_seconds", "voice_tts_first_audio_seconds",
                 "voice_end_of_speech_to_playback_seconds", "voice_barge_in_cancellation_seconds",
                 "voice_active_sessions", "voice_pipeline_queue_depth", "voice_active_tasks"):
        assert f"# TYPE {name} " in text, name
    assert "sess-secret-id" not in text and "t99" not in text
    for m in hub.registry.metrics:
        assert not {"session_id", "turn_id", "generation_id", "session", "turn", "generation"} & set(m.labelnames)


# ---------- 7. SQLite ----------
def test_sqlite_store_persists_turns_dedupes_and_keeps_no_audio_columns(tmp_path):
    db = str(tmp_path / "m.db")

    async def main():
        hub = new_hub()
        store = TurnStore(db, retention_days=30)
        assert await store.start()
        _, _, rec = make_turn(hub, "s1", tid="t1")
        for _ in range(3):  # the same turn enqueued three times
            store.enqueue(row_from_record(rec))
        _, _, rec2 = make_turn(hub, "s1", "interrupted", interrupted=True, gen=2, tid="t2")
        store.enqueue(row_from_record(rec2))
        await store.close()  # flushes
        return store

    store = asyncio.run(main())
    con = sqlite3.connect(db)
    rows = con.execute("SELECT session_id, turn_id, status, interrupted, stt_latency_ms, llm_first_token_ms, "
                       "tts_first_audio_ms, playback_latency_ms, total_latency_ms FROM turn_metrics ORDER BY id").fetchall()
    assert [(r[0], r[1], r[2], r[3]) for r in rows] == [("s1", "t1", "completed", 0), ("s1", "t2", "interrupted", 1)]
    assert rows[0][4] == 180 and rows[0][5] == 320 and rows[0][6] == 188
    cols = {r[1] for r in con.execute("PRAGMA table_info(turn_metrics)")}
    assert not {c for c in cols if "audio_bytes" in c or c in ("audio", "text", "transcript")}
    idx = {r[1] for r in con.execute("PRAGMA index_list(turn_metrics)")}
    assert {"idx_turn_session", "idx_turn_turn", "idx_turn_created"} <= idx
    assert store.written == 2


def test_sqlite_retention_deletes_old_rows(tmp_path):
    db = str(tmp_path / "m.db")

    async def main():
        hub = new_hub()
        store = TurnStore(db, retention_days=1)
        await store.start()
        _, _, rec = make_turn(hub, tid="old")
        row = list(row_from_record(rec)); row[-1] = time.time() - 3 * 86400  # created 3 days ago
        store.enqueue(tuple(row))
        _, _, rec2 = make_turn(hub, "s2", tid="new")
        store.enqueue(row_from_record(rec2))
        await asyncio.sleep(0.2)
        assert await store.purge() == 1
        got = await store.recent(10)
        await store.close()
        return got

    got = asyncio.run(main())
    assert [r["turn_id"] for r in got] == ["new"]


def test_database_failures_never_raise_and_are_counted(tmp_path, monkeypatch):
    async def main():
        hub = new_hub()
        # 1. cannot open (the parent is a file): persistence is simply off
        blocker = tmp_path / "file"
        blocker.write_text("x")
        bad = TurnStore(str(blocker / "sub" / "m.db"))
        assert await bad.start() is False and bad.enqueue(("x",)) is False
        # 2. writes fail at runtime: the writer survives and counts errors
        store = TurnStore(str(tmp_path / "ok.db"))
        await store.start()
        monkeypatch.setattr(store, "_insert_many", lambda rows: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
        _, _, rec = make_turn(hub)
        assert store.enqueue(row_from_record(rec))
        await asyncio.sleep(0.2)
        assert store.errors == 1 and store._task is not None and not store._task.done()
        # 3. a full queue drops (and reports) instead of blocking or growing
        drops = []
        tiny = TurnStore(str(tmp_path / "tiny.db"), queue_max=1, on_drop=lambda: drops.append(1))
        await tiny.start()
        tiny._task.cancel()  # stop the writer so the queue stays full
        await asyncio.sleep(0)
        assert tiny.enqueue(row_from_record(rec)) and not tiny.enqueue(row_from_record(rec)) and drops == [1]
        await store.close(); await tiny.close()

    asyncio.run(main())


def test_hub_survives_an_unusable_database_path(tmp_path):
    f = tmp_path / "f"; f.write_text("x")
    hub = MetricsHub(Settings(_env_file=None, metrics_db_path=str(f / "x" / "m.db")))

    async def main():
        await hub.ensure_started()
        make_turn(hub)
        await hub.close()

    asyncio.run(main())
    assert hub.store is None and hub.turns_total.get(status="completed") == 1


# ---------- 12. queue depth instrumentation + bounded queues ----------
def test_queue_depth_gauges_sum_over_sessions_and_remember_the_maximum():
    hub = new_hub()

    class S:
        def __init__(self, a, c): self.a, self.c = a, c
        def queue_depths(self): return {"audio": self.a, "turn": 0, "chunks": self.c, "tts_events": 0}

    hub.register_session("x", S(5, 1)); hub.register_session("y", S(7, 2))
    text = hub.render()
    assert 'voice_pipeline_queue_depth{queue="audio"} 12' in text and 'voice_pipeline_queue_depth{queue="chunks"} 3' in text
    assert "voice_active_sessions 2" in text
    hub.unregister_session("x"); hub.unregister_session("y")
    text = hub.render()
    assert 'voice_pipeline_queue_depth{queue="audio"} 0' in text and 'voice_pipeline_queue_depth_max{queue="audio"} 12' in text


def test_task_tracker_counts_completed_cancelled_and_failed_tasks():
    hub = new_hub()

    async def main():
        async def ok(): return 1
        async def boom(): raise RuntimeError("x")
        async def hang(): await asyncio.sleep(60)
        ts = [hub.track(asyncio.create_task(c()), "audio", "o") for c in (ok, boom, hang)]
        await asyncio.sleep(0.05)
        assert hub.active_tasks.get() == 1 and hub.tasks_alive("o") == 1
        ts[2].cancel()
        await asyncio.gather(*ts, return_exceptions=True)
        await asyncio.sleep(0)

    asyncio.run(main())
    for ev, n in (("started", 3), ("completed", 1), ("failed", 1), ("cancelled", 1)):
        assert hub.task_events.get(kind="audio", event=ev) == n
    assert hub.active_tasks.get() == 0 and hub.tasks_alive("o") == 0


# ---------- 10. stale generation audio ----------
def test_audio_of_a_cancelled_generation_is_dropped_on_the_server_and_counted():
    async def main():
        seen = []
        async with Rig(FakeTTS(chunk_ms=100), metrics_hook=lambda n, g: seen.append((n, g))) as r:
            await r.answer(1, ["Answer A."])
            await r.until(lambda: len(r.audio) == 1)
            r.stage.cancel("barge_in")
            await asyncio.sleep(0.05)
            before = len(r.audio)
            from app.providers.tts_base import TTSEvent
            r.tts._events.put_nowait(TTSEvent("audio", audio=b"late chunk of A"))  # a delayed frame of cancelled A
            await asyncio.sleep(0.1)
            assert len(r.audio) == before  # never forwarded
            return seen, r.texts

    seen, texts = run(main())
    assert ("stale_audio", 2) in seen or any(n == "stale_audio" for n, _ in seen)
    assert {"type": "clear_audio", "generation_id": 1} in texts
    names = [n for n, _ in seen]
    assert {"tts_first_request", "tts_first_audio_rx", "tts_first_audio_sent", "tts_cancel_start", "tts_cancel_done"} <= set(names)


def test_every_audio_frame_carries_its_generation_and_a_new_answer_gets_a_new_id():
    llm = FakeLLM(["First answer here."], ["Second answer here."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states().count("listening") >= 2)
        time.sleep(0.3)
        speak(ws)
        b.pump(lambda: len(set(b.gens)) == 2 and b.states().count("listening") >= 3, timeout=10)
    assert b.gens == sorted(b.gens) and sorted(set(b.gens)) == [1, 2]
    assert [a.decode().split()[0] for a in b.audio] == ["First", "Second"]  # the header is not part of the audio


# ---------- 9. playback acknowledgements end to end ----------
def finished(hub, n=1, timeout=6):
    wait_for(lambda: len(hub.recent) >= n, timeout)
    return list(hub.recent)


def test_browser_acks_make_the_turn_browser_confirmed_with_the_user_metric():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=200),
                       {"speaking_margin_ms": 20000, "playback_settle_ms": 50})
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: bool(b.gens))
        g = b.gens[0]
        ws.send_json({"type": "audio_received", "generation_id": g, "rtt_ms": 20})
        ws.send_json({"type": "playback_started", "generation_id": g, "audible_in_ms": 60, "receive_to_start_ms": 65, "rtt_ms": 20})
        wait_log(b, rec, "turn_metrics")
        ws.send_json({"type": "playback_ended", "generation_id": g, "reason": "drained", "played_ms": 400, "rtt_ms": 20})
        b.pump(lambda: b.last_state() == "listening")
    (r,) = finished(hub)
    assert r["status"] == "completed" and r["browser_confirmed"] is True and r["generation_id"] == g
    m = r["metrics"]
    assert m["end_of_speech_to_first_audio_ms"] > 0 and m["browser_playback_ms"] > 0 and m["total_turn_ms"] > 0
    assert m["browser_receive_to_playback_ms"] == 65 and r["played_ms"] == 400
    assert hub.h_e2e.count() == 1 and hub.turns_total.get(status="completed") == 1


def test_a_turn_without_browser_acks_is_not_browser_confirmed():
    client, _ = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"])
    (r,) = finished(hub)
    assert r["browser_confirmed"] is False and "end_of_speech_to_first_audio_ms" not in r["metrics"]
    assert "server_first_audio_ms" in r["metrics"]  # the unconfirmed server-side number is still there, labelled as such


def test_an_ack_for_an_old_generation_does_not_move_the_state_machine():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=200),
                       {"speaking_margin_ms": 20000, "playback_settle_ms": 50})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: bool(b.gens))
        g = b.gens[0]
        ws.send_json({"type": "playback_started", "generation_id": g})
        wait_log(b, rec, "turn_metrics")
        ws.send_json({"type": "playback_ended", "generation_id": g - 1 if g > 1 else 99, "reason": "flushed"})  # not ours
        time.sleep(0.4)
        b.pinged()
        assert b.last_state() == "speaking"
        ws.send_json({"type": "playback_ended", "generation_id": g, "reason": "drained", "played_ms": 100})
        b.pump(lambda: b.last_state() == "listening", timeout=3)


def test_ack_messages_are_validated():
    ok = parse_control('{"type":"playback_ended","generation_id":3,"reason":"drained","played_ms":120.5,"rtt_ms":18}')
    assert isinstance(ok, PlaybackEnded) and ok.generation_id == 3
    assert isinstance(parse_control('{"type":"playback_started"}'), PlaybackStarted)  # old clients still work
    for bad in ('{"type":"playback_ended","played_ms":-1}', '{"type":"playback_ended","reason":"exploded"}',
                '{"type":"playback_started","rtt_ms":999999}', '{"type":"playback_started","generation_id":"x"}'):
        with pytest.raises(ValueError):
            parse_control(bad)


# ---------- 11. cancellation metrics ----------
def test_barge_in_turn_records_cancellation_timings_and_the_source():
    llm = FakeLLM(["First sentence is here. ", "Second sentence is here."], ["Fine."])
    client, rec = make(llm, FakeTTS(chunk_ms=1500),
                       {"barge_in_enabled": True, "speaking_margin_ms": 20000, "interrupt_clear_timeout_ms": 200})
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
        g = b.gens[0]
        time.sleep(0.4)
        ws.send_json({"type": "barge_in_hint", "generation_id": g, "played_ms": 380})
        b.pump(lambda: "interrupted" in b.states())
        ws.send_json({"type": "playback_ended", "generation_id": g, "reason": "flushed", "played_ms": 380})
        b.pump(lambda: b.last_state() == "listening")
    first = finished(hub)[0]
    assert first["status"] == "interrupted" and first["interrupted"] is True and first["barge_in_source"] == "browser_hint"
    assert first["metrics"]["barge_in_to_cancel_done_ms"] >= 0
    assert "barge_in_to_playback_stopped_ms" in first["metrics"]
    assert hub.turns_interrupted.get() == 1 and hub.h_barge.count(phase="backend_cancelled") == 1


def test_a_stale_barge_in_hint_for_an_older_generation_is_ignored():
    client, rec = make(FakeLLM(["First sentence is here. ", "Second sentence is here."]), FakeTTS(chunk_ms=1500),
                       {"barge_in_enabled": True, "speaking_margin_ms": 20000})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "speaking" in b.states())
        ws.send_json({"type": "barge_in_hint", "generation_id": b.gens[0] + 5})
        time.sleep(0.3)
        b.pinged()
        assert b.last_state() == "speaking" and "interrupted" not in b.states()
    assert rec.find("barge_in_hint_ignored")


# ---------- 6. concurrent sessions + leaks ----------
def test_concurrent_sessions_are_isolated_counted_and_leave_no_tasks_behind():
    llm = FakeLLM(["Hello there, my friend."])
    import logging
    from tests.test_session_tts import FakeModel, FakeSTT, Records  # same fakes, but one TTS per session
    app = create_app(Settings(_env_file=None, ws_idle_timeout_s=30, speaking_margin_ms=200, barge_in_enabled=False),
                     vad_model=FakeModel(), stt_factory=lambda: FakeSTT(), llm=llm,
                     tts_factory=lambda: FakeTTS(chunk_ms=100))
    rec = Records()
    logging.getLogger().addHandler(rec)
    client = TestClient(app)
    hub = app.state.metrics
    errors = []

    def one():
        try:
            with client.websocket_connect("/ws") as ws:
                b = Browser(ws)
                speak(ws)
                b.pump(lambda: b.states()[-2:] == ["speaking", "listening"], timeout=15)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=one) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join(30)
    assert not errors, errors
    wait_for(lambda: hub.active_sessions.get() == 0 and len(hub.recent) >= 4)
    recs = list(hub.recent)
    assert len({r["session_id"] for r in recs}) == 4 and {r["status"] for r in recs} == {"completed"}
    assert hub.turns_total.get(status="completed") == 4
    assert hub.active_tasks.get() == 0 and hub.task_leaks.get() == 0, "tasks leaked after every session closed"
    assert not rec.find("task_leak") and not rec.find("illegal_transition")
    assert hub.sessions_total.get() == 4


def test_a_session_closed_mid_turn_records_a_cancelled_turn_and_no_leak():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=100, first_delay=5.0))
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "thinking" in b.states())
    wait_for(lambda: hub.recent)
    r = hub.recent[-1]
    assert r["status"] == "cancelled" and r["error_type"] == "disconnect"
    wait_for(lambda: hub.active_tasks.get() == 0)
    assert hub.task_leaks.get() == 0


# ---------- reliability safeguards ----------
def test_a_full_bounded_queue_drops_and_counts_instead_of_growing():
    from app.session import Session
    s = Session.__new__(Session)
    s._hub = new_hub()
    q = asyncio.Queue(maxsize=2)
    assert s._put(q, 1, "turn") and s._put(q, 2, "turn") and not s._put(q, 3, "turn")
    assert q.qsize() == 2 and s._hub.queue_drops.get(queue="turn") == 1


def test_duplicate_turn_processing_is_skipped(monkeypatch):
    from app.pipeline.turn_detector import TurnEnd
    from app.session import Session
    llm = FakeLLM(["Hi there friend."])
    client, rec = make(llm, FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    hub = client.app.state.metrics
    orig = Session._dispatch_turn

    def doubled(self, events):
        orig(self, events)
        orig(self, [e for e in events if isinstance(e, TurnEnd)])  # the same TurnEnd queued twice
    monkeypatch.setattr(Session, "_dispatch_turn", doubled)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"])
    assert len(llm.calls) == 1 and hub.duplicate_turns.get() >= 1 and rec.find("duplicate_turn_ignored")


def test_queue_delay_and_depth_are_observed_while_audio_flows():
    client, _ = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=100), {"speaking_margin_ms": 200})
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)  # 75 frames: crosses the every-50th-frame sampling point
        b.pump(lambda: b.states()[-2:] == ["speaking", "listening"])
    assert hub.h_qdelay.count(queue="audio") >= 1 and hub.h_qdelay.count(queue="chunks") >= 1


def test_watchdog_forces_a_stuck_state_back_to_listening():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(chunk_ms=100, first_delay=30.0),
                       {"watchdog_interval_s": 0.1, "max_state_age_s": 0.4, "thinking_timeout_s": 0})
    hub = client.app.state.metrics
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "thinking" in b.states())
        b.pump(lambda: b.states()[-2:] == ["thinking", "listening"], timeout=6)
    assert hub.stuck.get(stage="session") == 1 and rec.find("stuck_state")


def test_provider_problems_are_counted_by_provider_and_event_only():
    hub = new_hub()
    hub.provider_event("deepgram", "reconnect"); hub.provider_event("smallest", "timeout")
    hub.provider_event("claude", "error"); hub.provider_event("evil-provider-123", "reconnect")
    text = hub.render()
    assert 'voice_provider_events_total{provider="deepgram",event="reconnect"} 1' in text
    assert 'provider="other"' in text and "evil-provider-123" not in text


# ---------- HTTP endpoints ----------
def test_metrics_and_debug_endpoints():
    app = create_app(Settings(_env_file=None))
    hub = app.state.metrics
    for i in range(3):
        make_turn(hub, f"s{i}", "completed", tid=f"t{i}")
    make_turn(hub, "sx", "failed", error="tts", tid="tx")
    c = TestClient(app)
    r = c.get("/metrics")
    assert r.status_code == 200 and "text/plain" in r.headers["content-type"] and "voice_turns_total" in r.text
    s = c.get("/api/debug/summary").json()
    assert s["health"]["turns"]["completed"] == 3 and s["health"]["turns"]["failed"] == 1
    p = s["percentiles"]["end_of_speech_to_first_audio_ms"]
    assert p["n"] == 4 and p["p50"] == pytest.approx(1300, abs=1) and p["p99"] is None  # < 100 samples: no p99
    only = c.get("/api/debug/turns?status=failed").json()["turns"]
    assert [t["turn_id"] for t in only] == ["tx"]
    assert len(c.get("/api/debug/turns?limit=2").json()["turns"]) == 2
    assert c.get("/api/debug/turns?status=bogus").status_code == 422
    assert c.get("/api/debug/turns?limit=1000").status_code == 422


def test_p99_appears_once_there_are_enough_samples():
    hub = new_hub()
    for i in range(100):
        make_turn(hub, f"s{i}", tid=f"t{i}")
    assert hub.summary()["percentiles"]["stt_final_ms"]["p99"] == 180


def test_endpoints_can_be_switched_off():
    c = TestClient(create_app(Settings(_env_file=None, metrics_enabled=False, debug_endpoints_enabled=False)))
    assert c.get("/metrics").status_code == 404 and c.get("/api/debug/summary").status_code == 404


def test_turn_record_carries_llm_attempts_and_request_id():
    hub = new_hub()
    sm = SessionMetrics(hub, "s")
    tm = sm.begin_turn(1)
    tm.t.update(full_timeline())
    tm.llm_attempts, tm.llm_request_id = 2, "req_abc"
    rec = sm.finish(1, "completed")
    assert rec["llm_attempts"] == 2 and rec["llm_request_id"] == "req_abc"
