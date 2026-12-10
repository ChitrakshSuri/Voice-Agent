"""Phase 10.1: every task a session starts must be gone when the session is gone, in every way a call can end.
Mocked providers only: these tests prove lifecycle correctness, not real-world latency."""
import asyncio
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_tts import FakeTTS
from tests.test_session_llm import FakeLLM, speak
from tests.test_session_states import wait_for
from tests.test_session_stt import FakeSTT
from tests.test_session_tts import Browser, FakeModel, Records, make, wait_log

BARGE = {"barge_in_enabled": True, "speaking_margin_ms": 20000, "interrupt_clear_timeout_ms": 200}


def assert_clean(client, rec, sessions=1):
    hub = client.app.state.metrics
    wait_for(lambda: hub.active_sessions.get() == 0 and not rec.find("task_leak") is None, 5)
    wait_for(lambda: hub.active_tasks.get() == 0, 5)
    leaks = rec.find("task_leak")
    assert not leaks, [getattr(r, "tasks", None) for r in leaks]
    assert hub.task_leaks.get() == 0 and hub.active_tasks.get() == 0
    assert len(rec.find("session_closed")) == sessions


def test_normal_completion_and_several_turns_in_one_session():
    client, rec = make(FakeLLM(["First answer here."], ["Second answer here."], ["Third one."]), FakeTTS(chunk_ms=100),
                       {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        for n in range(1, 4):
            speak(ws)
            b.pump(lambda n=n: b.states().count("listening") >= n + 1 and b.states()[-1] == "listening", timeout=10)
            time.sleep(0.4)
    assert_clean(client, rec)


@pytest.mark.parametrize("where", ["thinking", "speaking"])
def test_disconnect_in_each_busy_state(where):
    tts = FakeTTS(chunk_ms=1500, first_delay=5.0 if where == "thinking" else 0.0)
    client, rec = make(FakeLLM(["First sentence is here. ", "Second sentence is here."]), tts,
                       {"speaking_margin_ms": 20000})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: where in b.states())
    assert_clean(client, rec)


def test_disconnect_while_listening():
    client, rec = make(FakeLLM(["Hi."]), FakeTTS())
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        b.pump(lambda: "listening" in b.states())
    assert_clean(client, rec)


@pytest.mark.parametrize("phase", ["llm", "tts", "playback"])
def test_barge_in_in_each_phase_then_the_next_turn_still_works(phase):
    llm = FakeLLM(["HANG"] if phase == "llm" else ["First sentence is here. ", "Second sentence is here."], ["Fine."])
    tts = FakeTTS(chunk_ms=1500, first_delay=3.0 if phase == "tts" else 0.0)
    client, rec = make(llm, tts, BARGE)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: ("thinking" if phase != "playback" else "speaking") in b.states())
        time.sleep(0.2)
        speak(ws)  # the user talks over it
        b.pump(lambda: len(llm.calls) == 2 or b.states().count("listening") >= 2, timeout=10)
        speak(ws)
        b.pump(lambda: len(llm.calls) >= 2, timeout=10)
    assert_clean(client, rec)


def test_repeated_interruptions_in_one_session():
    llm = FakeLLM(["First sentence is here. ", "Second sentence is here."])
    client, rec = make(llm, FakeTTS(chunk_ms=1500), BARGE)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        for n in range(4):
            speak(ws)
            b.pump(lambda n=n: len(llm.calls) >= n + 1, timeout=10)
            time.sleep(0.3)
    assert_clean(client, rec)


def test_stt_failure_mid_call_leaves_nothing_behind():
    FakeSTT.instances.clear()
    app = create_app(Settings(_env_file=None, ws_idle_timeout_s=10, barge_in_enabled=False),
                     vad_model=FakeModel(), stt_factory=lambda: FakeSTT(fatal_after_audio=True),
                     llm=FakeLLM(["Hi."]), tts_factory=lambda: FakeTTS())
    rec = Records()
    logging.getLogger().addHandler(rec)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: "stt_failed" in b.errors() or "stt_unavailable" in b.errors() or bool(b.errors()), timeout=8)
    assert_clean(client, rec)


def test_tts_failure_mid_call_leaves_nothing_behind():
    client, rec = make(FakeLLM(["Hello there, my friend."]), FakeTTS(fatal_on="Hello"), {"speaking_margin_ms": 200})
    with client.websocket_connect("/ws") as ws:
        b = Browser(ws)
        speak(ws)
        b.pump(lambda: b.states().count("listening") >= 2 or bool(b.errors()), timeout=8)
    assert_clean(client, rec)


def test_concurrent_sessions_each_clean_up_and_do_not_disturb_each_other():
    app = create_app(Settings(_env_file=None, ws_idle_timeout_s=30, speaking_margin_ms=200, barge_in_enabled=True),
                     vad_model=FakeModel(), stt_factory=lambda: FakeSTT(),
                     llm=FakeLLM(["First sentence is here. ", "Second sentence is here."]),
                     tts_factory=lambda: FakeTTS(chunk_ms=300))
    rec = Records()
    logging.getLogger().addHandler(rec)
    client = TestClient(app)
    errors = []

    def one(i):
        try:
            with client.websocket_connect("/ws") as ws:
                b = Browser(ws)
                speak(ws)
                b.pump(lambda: "speaking" in b.states(), timeout=15)
                if i % 2:  # half of them hang up mid-speech, half interrupt then hang up
                    speak(ws)
                    time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    ts = [threading.Thread(target=one, args=(i,)) for i in range(6)]
    for t in ts: t.start()
    for t in ts: t.join(40)
    assert not errors, errors
    assert_clean(client, rec, sessions=6)


def test_closing_twice_is_harmless():
    from app.session import Session
    client, rec = make(FakeLLM(["Hi there."]), FakeTTS(chunk_ms=100))
    seen = []
    orig = Session.close

    async def twice(self):
        await orig(self)
        await orig(self)  # the second call must be a no-op
        seen.append(1)
    Session.close = twice
    try:
        with client.websocket_connect("/ws") as ws:
            b = Browser(ws)
            b.pump(lambda: "listening" in b.states())
    finally:
        Session.close = orig
    assert_clean(client, rec)
    assert seen == [1] and len(rec.find("session_closed")) == 1


def test_a_finished_task_whose_callback_has_not_run_is_not_a_leak():
    """The real-world false positive: the TTS event loop ends by itself when its provider closes; awaiting a finished
    task does not yield, so the tracker's done-callback had not run yet when the session counted live tasks."""
    from app.observability import MetricsHub

    async def main():
        hub = MetricsHub(Settings(_env_file=None))

        async def quick():
            return 1

        t = hub.track(asyncio.create_task(quick()), "tts", "owner")
        await asyncio.sleep(0)  # the task runs to completion in this iteration; its done-callback is only scheduled
        assert t.done() and "owner" in hub._owner_tasks  # the exact window: finished, book-keeping not yet updated
        await t  # awaiting a finished task does not yield either
        assert hub.tasks_alive("owner") == 0 and hub.alive_detail("owner") == []

    asyncio.run(main())


def test_a_task_that_is_really_still_running_is_reported_with_its_kind_and_location():
    from app.observability import MetricsHub

    async def main():
        hub = MetricsHub(Settings(_env_file=None))

        async def forever():
            await asyncio.sleep(60)

        t = hub.track(asyncio.create_task(forever(), name="demo-task"), "llm", "owner")
        await asyncio.sleep(0)
        assert hub.tasks_alive("owner") == 1
        (d,) = hub.alive_detail("owner")
        assert d["kind"] == "llm" and d["name"] == "demo-task" and d["at"].startswith("forever:") and not d["cancelling"]
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        assert hub.tasks_alive("owner") == 0

    asyncio.run(main())


# ---- provider level: tasks the session hub does not track (supervisors, keepalives, senders, aborters) ----
def _own_tasks(baseline):
    return [t for t in asyncio.all_tasks() if t not in baseline and t is not asyncio.current_task() and not t.done()]


async def _settled(baseline, timeout=3.0):
    """Wait (polling, bounded) until every task the provider started is finished."""
    end = asyncio.get_running_loop().time() + timeout
    while _own_tasks(baseline):
        assert asyncio.get_running_loop().time() < end, f"tasks still alive after close: {_own_tasks(baseline)}"
        await asyncio.sleep(0.01)


def test_smallest_provider_leaves_no_tasks_after_cancel_reconnect_and_close():
    from tests.fake_smallest import FakeSmallest
    from tests.test_tts_smallest import Harness
    from tests.test_stt_deepgram import wait_for as poll

    async def main():
        async with FakeSmallest(chunks=1, chunk_gap=0.05, drop_on_request=2).running() as server:
            baseline = set(asyncio.all_tasks())
            async with Harness(server, retry_after_s=0.2) as h:
                await h.tts.speak("First answer.")
                await h.tts.cancel()                       # cancel while in flight: socket dropped on purpose
                await h.tts.speak("Second answer.")        # served by the reconnected socket (its 2nd request kills conn 1)
                await h.tts.end_of_answer()
                await poll(lambda: "done" in h.kinds() or "error" in h.kinds(), 5)
                await h.tts.cancel()
                await h.tts.speak("Third.")
                await h.tts.end_of_answer()
                await poll(lambda: h.kinds().count("done") + h.kinds().count("error") >= 2, 5)
            await _settled(baseline)

    asyncio.run(asyncio.wait_for(main(), 20))


def test_deepgram_provider_leaves_no_tasks_after_a_dropped_connection_and_close():
    from tests.fake_deepgram import FakeDeepgram
    from tests.test_stt_deepgram import FRAME, cfg, collect
    from app.providers.stt_deepgram import DeepgramSTT
    from tests.fake_deepgram import wait_for as poll

    async def main():
        fake = FakeDeepgram(drop_after_first_audio=True)
        async with fake.running():
            baseline = set(asyncio.all_tasks())
            p = DeepgramSTT(cfg(fake.url))
            events = []
            reader = asyncio.create_task(collect(p, events))
            await p.start()
            await p.send_audio(FRAME)
            await poll(lambda: not p._ready)           # the server dropped us
            await p.send_audio(FRAME)
            await poll(lambda: len(fake.conns) == 2 and p._ready)  # reconnected, backlog replayed
            await p.close()
            await asyncio.wait_for(reader, 5)
            await _settled(baseline)

    asyncio.run(asyncio.wait_for(main(), 20))
