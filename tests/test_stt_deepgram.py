"""DeepgramSTT against a fake local server: no network, no API key."""
import asyncio
import logging
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr

from app.providers.stt_deepgram import DeepgramConfig, DeepgramSTT
from tests.fake_deepgram import FakeDeepgram, results, wait_for

KEY = "dg-test-key-SECRET-123"
FRAME = bytes(range(256)) * 2 + bytes(128)  # 640 bytes = 20 ms


def cfg(url, **kw):
    kw.setdefault("reconnect_base_s", 0.02)
    kw.setdefault("keepalive_interval_s", 0.2)
    return DeepgramConfig(api_key=SecretStr(KEY), url=url, **kw)


def run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=20)
    return asyncio.run(guarded())


async def collect(provider, into: list):
    async for ev in provider.events():
        into.append(ev)


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        if record.name.startswith("websockets.server"):
            return  # the in-process FAKE server's own logs: not the code under test
        self.lines.append(f"{record.getMessage()} {record.__dict__}")


@pytest.fixture
def logs():
    h = LogCapture()
    root = logging.getLogger()
    root.addHandler(h)
    old = root.level
    root.setLevel(logging.DEBUG)
    yield h
    root.removeHandler(h)
    root.setLevel(old)


def test_connects_with_header_auth_and_documented_params_and_never_logs_key(logs):
    async def main():
        fake = FakeDeepgram()
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url, language_hints=("en", "hi")))
            await p.start()
            await wait_for(lambda: fake.conns)
            await p.close()
        return fake

    fake = run(main())
    assert fake.headers[0]["authorization"] == f"Token {KEY}"  # header auth
    q = parse_qs(urlsplit(fake.paths[0]).query)
    assert q["model"] == ["nova-3"] and q["language"] == ["multi"]
    assert q["encoding"] == ["linear16"] and q["sample_rate"] == ["16000"] and q["channels"] == ["1"]
    assert q["interim_results"] == ["true"] and q["endpointing"] == ["300"]
    assert q["utterance_end_ms"] == ["1000"] and q["language_hint"] == ["en", "hi"]
    assert KEY not in fake.paths[0]  # never in the URL
    assert KEY not in "\n".join(logs.lines)  # never in logs
    assert KEY not in repr(cfg(fake.url))  # never in repr


def test_language_hints_only_sent_for_multi_and_utterance_end_can_be_off():
    c = cfg("ws://x/v1/listen", language="en-IN", language_hints=("en", "hi"), utterance_end_ms=0)
    q = parse_qs(c.query())
    assert q["language"] == ["en-IN"] and "language_hint" not in q and "utterance_end_ms" not in q


def test_parses_interim_final_utterance_end_and_ignores_junk():
    async def script(ws):
        await ws.send(results("hel"))  # interim
        await ws.send(results(""))  # empty interim: dropped
        await ws.send("this is not json")  # junk: ignored, must not crash
        await ws.send('{"type":"Metadata","request_id":"r"}')  # ignored
        await ws.send(results("hello there", is_final=True, speech_final=True, start=1.0, duration=0.9))
        await ws.send(results("", is_final=True, from_finalize=True))  # empty final IS delivered
        await ws.send('{"type":"UtteranceEnd","last_word_end":2.0}')
        await ws.send('{"type":"Error","description":"boom"}')

    async def main():
        fake = FakeDeepgram(on_connect=script)
        events = []
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            collector = asyncio.create_task(collect(p, events))
            await p.start()
            await wait_for(lambda: len(events) >= 5)
            await p.close()
            await collector
        return events

    ev = run(main())
    kinds = [e.kind for e in ev]
    assert kinds == ["interim", "final", "final", "utterance_end", "error", "closed"]
    assert ev[0].text == "hel"
    assert (ev[1].text, ev[1].speech_final, ev[1].from_finalize) == ("hello there", True, False)
    assert (ev[1].start_s, ev[1].duration_s, ev[1].confidence) == (1.0, 0.9, 0.98)
    assert (ev[2].text, ev[2].from_finalize) == ("", True)
    assert ev[4].message == "boom" and not ev[4].fatal


def test_audio_sent_before_connection_is_buffered_then_delivered_in_order():
    frames = [bytes([i]) * 640 for i in range(10)]

    async def main():
        fake = FakeDeepgram()
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            await p.start()
            for f in frames[:5]:  # connection is not open yet
                await p.send_audio(f)
            await wait_for(lambda: p._ready)
            for f in frames[5:]:  # now live
                await p.send_audio(f)
            await wait_for(lambda: len(fake.all_audio()) == 6400)
            await p.close()
        return fake

    fake = run(main())
    assert fake.all_audio() == b"".join(frames)  # nothing lost, nothing reordered


def test_keepalive_sent_during_silence_but_not_while_audio_flows():
    async def main():
        fake = FakeDeepgram()
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url, keepalive_interval_s=0.2))
            await p.start()
            await wait_for(lambda: p._ready)
            for _ in range(20):  # 0.6 s of steady audio: no keepalive needed
                await p.send_audio(FRAME)
                await asyncio.sleep(0.03)
            during_audio = fake.control_types().count("KeepAlive")
            await asyncio.sleep(0.8)  # silence
            during_silence = fake.control_types().count("KeepAlive")
            await p.close()
        return during_audio, during_silence

    during_audio, during_silence = run(main())
    assert during_audio == 0
    assert during_silence >= 2


def test_finalize_sends_finalize_and_response_arrives_as_from_finalize_event():
    async def main():
        fake = FakeDeepgram()
        events = []
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            collector = asyncio.create_task(collect(p, events))
            await p.start()
            await wait_for(lambda: p._ready)
            await p.finalize()
            await wait_for(lambda: any(e.from_finalize for e in events))
            await p.close()
            await collector
        return fake, events

    fake, events = run(main())
    assert "Finalize" in fake.control_types()
    assert [e.text for e in events if e.from_finalize] == ["flushed words"]


def test_finalize_requested_while_offline_is_sent_after_the_backlog():
    async def main():
        fake = FakeDeepgram()
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            await p.start()
            await p.send_audio(FRAME)
            await p.finalize()  # not connected yet
            await wait_for(lambda: "Finalize" in fake.control_types())
            await p.close()
        return fake

    fake = run(main())
    assert fake.all_audio() == FRAME  # audio first, then Finalize


def test_reconnects_after_server_drop_and_replays_audio_sent_while_down():
    frames = [bytes([i + 1]) * 640 for i in range(8)]

    async def main():
        fake = FakeDeepgram(drop_after_first_audio=True)
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url, reconnect_base_s=0.1))
            await p.start()
            await wait_for(lambda: p._ready)
            await p.send_audio(frames[0])  # server kills the connection after this frame
            await wait_for(lambda: not p._ready)  # client noticed
            for f in frames[1:]:  # sent while disconnected -> buffered
                await p.send_audio(f)
            await wait_for(lambda: len(fake.conns) == 2 and len(fake.conns[1].audio) == 7)
            await p.close()
        return fake

    fake = run(main())
    assert fake.conns[0].audio == [frames[0]]
    assert fake.conns[1].audio == frames[1:]  # replayed in order on the new connection
    assert fake.attempts == 2


def test_backlog_is_bounded_and_keeps_newest_audio():
    async def main():
        # nothing listens on this port: the provider just keeps retrying
        p = DeepgramSTT(cfg("ws://127.0.0.1:9/v1/listen", buffer_max_s=0.1, max_reconnects=1000))
        await p.start()
        frames = [bytes([i]) * 640 for i in range(30)]
        for f in frames:
            await p.send_audio(f)
        info = (p._backlog_bytes, p.dropped_bytes, list(p._backlog)[-1], frames[-1])
        await p.close()
        return info

    held, dropped, newest, last = run(main())
    assert held <= 3200 + 640  # ~0.1 s (3200 bytes) bound
    assert dropped >= 30 * 640 - held
    assert newest == last


def test_rejected_api_key_is_fatal_and_not_retried(logs):
    async def main():
        fake = FakeDeepgram(reject_status=401)
        events = []
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            collector = asyncio.create_task(collect(p, events))
            await p.start()
            await asyncio.wait_for(collector, 5)
            await asyncio.sleep(0.3)  # would have retried by now if it were going to
        return fake, events

    fake, events = run(main())
    assert [(e.kind, e.fatal) for e in events] == [("error", True), ("closed", False)]
    assert "API key" in events[0].message
    assert fake.attempts == 1
    assert KEY not in "\n".join(logs.lines) and KEY not in events[0].message


def test_gives_up_after_max_reconnects_with_fatal_error():
    async def main():
        p = DeepgramSTT(cfg("ws://127.0.0.1:9/v1/listen", max_reconnects=2, reconnect_base_s=0.01))
        events = []
        collector = asyncio.create_task(collect(p, events))
        await p.start()
        await asyncio.wait_for(collector, 10)
        return events

    events = run(main())
    assert [(e.kind, e.fatal) for e in events] == [("error", True), ("closed", False)]


def test_close_sends_closestream_ends_event_stream_and_leaves_no_task_behind():
    async def main():
        fake = FakeDeepgram()
        events = []
        async with fake.running():
            p = DeepgramSTT(cfg(fake.url))
            collector = asyncio.create_task(collect(p, events))
            await p.start()
            await wait_for(lambda: p._ready)
            await p.close()
            await p.close()  # safe twice
            await asyncio.wait_for(collector, 2)
        return fake, events, p

    fake, events, p = run(main())
    assert "CloseStream" in fake.control_types()
    assert events[-1].kind == "closed"
    assert p._task.done()


def test_close_while_still_connecting_cancels_cleanly():
    async def main():
        p = DeepgramSTT(cfg("ws://127.0.0.1:9/v1/listen", reconnect_base_s=30, max_reconnects=100))
        events = []
        collector = asyncio.create_task(collect(p, events))
        await p.start()
        await asyncio.sleep(0.2)  # now sleeping in a long backoff
        await asyncio.wait_for(p.close(), 2)  # must not wait for the 30 s backoff
        await asyncio.wait_for(collector, 2)
        return events

    assert run(main())[-1].kind == "closed"


def _quiet():
    return bytes(640)


def _loud():
    import numpy as np
    return np.full(320, 8000, dtype="<i2").tobytes()


def test_offline_backlog_silence_is_trimmed_around_speech():
    p = DeepgramSTT(cfg("ws://127.0.0.1:9/v1/listen", replay_pad_chunks=2))
    chunks = [_quiet()] * 20 + [_loud()] * 5 + [_quiet()] * 20
    for c in chunks:
        p._buffer(c)
    dropped_ms = p._trim_backlog_silence()
    assert len(p._backlog) == 2 + 5 + 2  # speech plus a 2-chunk margin on each side
    assert dropped_ms == (40 - 4) * 20 and p._backlog_bytes == 9 * 640


def test_a_backlog_without_recognisable_speech_is_left_alone():
    p = DeepgramSTT(cfg("ws://127.0.0.1:9/v1/listen"))
    for _ in range(30):
        p._buffer(_quiet())
    assert p._trim_backlog_silence() == 0 and len(p._backlog) == 30
