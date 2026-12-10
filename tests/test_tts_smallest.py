"""SmallestTTS against a fake local server: no network, no API key."""
import asyncio
import logging

import pytest
from pydantic import SecretStr

from app.providers.tts_smallest import SmallestConfig, SmallestTTS
from tests.fake_deepgram import wait_for
from tests.fake_smallest import FakeSmallest, pcm_of

KEY = "sm-test-key-SECRET-123"


def cfg(url, **kw):
    kw.setdefault("reconnect_base_s", 0.02)
    kw.setdefault("keepalive_s", 0.1)
    return SmallestConfig(api_key=SecretStr(KEY), url=url, **kw)


def run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=20)
    return asyncio.run(guarded())


async def collect(provider, into: list):
    async for ev in provider.events():
        into.append(ev)


def audio_texts(events):
    """The request texts whose audio arrived, in order, one entry per audio frame."""
    return [e.audio.decode().strip() for e in events if e.kind == "audio"]


class Harness:
    """Start a provider against a fake server and collect its events."""
    def __init__(self, server, **cfg_kw):
        self.server, self.cfg_kw, self.events = server, cfg_kw, []

    async def __aenter__(self):
        self.tts = SmallestTTS(cfg(self.server.url, **self.cfg_kw))
        await self.tts.start()
        self.task = asyncio.create_task(collect(self.tts, self.events))
        return self

    async def __aexit__(self, *exc):
        await self.tts.close()
        await asyncio.wait_for(self.task, 5)

    def kinds(self):
        return [e.kind for e in self.events]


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


def test_chunks_are_sent_and_audio_comes_back_in_order_then_done():
    async def main():
        async with FakeSmallest(chunks=2).running() as server:
            async with Harness(server) as h:
                for t in ["First sentence.", "Second one.", "Third."]:
                    await h.tts.speak(t)
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return h.events, [r["text"] for r in server.requests()]
    events, sent = run(main())
    assert sent == ["First sentence.", "Second one.", "Third."]  # sent in order
    assert audio_texts(events) == ["First sentence."] * 2 + ["Second one."] * 2 + ["Third."] * 2
    assert [e.kind for e in events].count("done") == 1 and events[-1].kind in ("done", "closed")


def test_request_format_auth_and_url():
    async def main():
        async with FakeSmallest().running() as server:
            async with Harness(server, voice_id="kaustubh", sample_rate=24000, language="hi", speed=1.2) as h:
                await h.tts.speak("Hello.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return server.requests()[0], server.headers[0], server.paths[0]
    req, headers, path = run(main())
    assert headers["authorization"] == f"Bearer {KEY}"  # key only in the handshake header
    assert "timeout=180" in path
    assert req["voice_id"] == "kaustubh" and req["model"] == "lightning_v3.1_pro"
    assert req["sample_rate"] == 24000 and req["language"] == "hi" and req["speed"] == 1.2
    assert req["complete_backoff_ms"] == 250  # the server default of 4000 would delay "finished" by 4 s
    assert KEY not in str(req) and req["request_id"].count(".") == 2


def test_language_and_speed_are_omitted_by_default():
    async def main():
        async with FakeSmallest().running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Hi.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return server.requests()[0]
    req = run(main())
    assert "language" not in req and "speed" not in req


def test_done_waits_for_end_of_answer_and_for_every_request_to_complete():
    async def main():
        async with FakeSmallest(chunks=1).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("One.")
                await wait_for(lambda: "audio" in h.kinds())
                await asyncio.sleep(0.15)  # the first request's `complete` arrives meanwhile
                assert "done" not in h.kinds()  # the LLM is not finished: more text may follow
                await h.tts.speak("Two.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return audio_texts(h.events)
    assert run(main()) == ["One.", "Two."]


def test_end_of_answer_before_the_last_audio_still_ends_after_the_last_complete():
    async def main():
        async with FakeSmallest(chunks=3, chunk_gap=0.03).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Slow one.")
                await h.tts.end_of_answer()  # called while audio is still streaming
                await wait_for(lambda: "done" in h.kinds())
                kinds = h.kinds()
                return kinds.index("done"), len([k for k in kinds if k == "audio"])
    done_at, n_audio = run(main())
    assert n_audio == 3 and done_at == 3  # done comes after ALL audio, never before


def test_answer_with_no_text_is_done_immediately():
    async def main():
        async with FakeSmallest().running() as server:
            async with Harness(server) as h:
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
    run(main())


def test_two_answers_in_a_row_reuse_the_same_connection():
    async def main():
        async with FakeSmallest(chunks=1).running() as server:
            async with Harness(server) as h:
                for t in ["Answer one.", "Answer two."]:
                    await h.tts.speak(t)
                    await h.tts.end_of_answer()
                    await wait_for(lambda: h.kinds().count("done") >= (1 if t.endswith("one.") else 2))
                return len(server.conns), audio_texts(h.events)
    conns, texts = run(main())
    assert conns == 1 and texts == ["Answer one.", "Answer two."]  # pre-connected once, no reconnect


def test_text_queued_before_the_socket_is_ready_is_sent_after_connect():
    async def main():
        async with FakeSmallest(chunks=1).running() as server:
            tts = SmallestTTS(cfg(server.url))
            await tts.start()
            await tts.speak("Early text.")  # called immediately after start(): socket not open yet
            await tts.end_of_answer()
            events = []
            task = asyncio.create_task(collect(tts, events))
            await wait_for(lambda: any(e.kind == "done" for e in events))
            await tts.close()
            await task
            return audio_texts(events)
    assert run(main()) == ["Early text."]


def test_cancel_mid_speech_stops_audio_and_the_next_answer_is_clean():
    async def main():
        async with FakeSmallest(chunks=30, chunk_gap=0.03).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Long answer to be cancelled.")
                await wait_for(lambda: "audio" in h.kinds())
                await h.tts.cancel()
                await asyncio.sleep(0.05)
                n_after_cancel = len(h.events)
                await asyncio.sleep(0.4)  # the old answer must stay silent
                assert len(h.events) == n_after_cancel, "stale audio arrived after cancel"
                await h.tts.speak("Fresh.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds(), timeout=8)
                return audio_texts(h.events), len(server.conns)
    texts, conns = run(main())
    assert texts[-30:] == ["Fresh."] * 30 or set(texts[-30:]) == {"Fresh."}
    assert "Fresh." in texts and conns == 2  # a fresh connection: nothing stale can reach the new answer


def test_cancel_also_drops_audio_events_nobody_consumed_yet():
    async def main():
        async with FakeSmallest(chunks=20).running() as server:
            tts = SmallestTTS(cfg(server.url))
            await tts.start()
            await tts.speak("Old answer.")
            await wait_for(lambda: tts._events.qsize() >= 5)  # audio is queued but nobody is reading
            await tts.cancel()
            assert tts._events.empty()  # stale audio can never be mistaken for the next answer's
            await tts.speak("New.")
            await tts.end_of_answer()
            events = []
            task = asyncio.create_task(collect(tts, events))
            await wait_for(lambda: any(e.kind == "done" for e in events))
            await tts.close()
            await task
            return audio_texts(events)
    assert set(run(main())) == {"New."}


def test_cancel_drops_text_that_was_not_sent_yet():
    async def main():
        async with FakeSmallest(chunks=1).running() as server:
            tts = SmallestTTS(cfg(server.url))
            await tts.start()
            await tts.speak("Never sent.")
            await tts.cancel()  # before the socket even opened (or right after)
            await tts.speak("Sent.")
            await tts.end_of_answer()
            events = []
            task = asyncio.create_task(collect(tts, events))
            await wait_for(lambda: any(e.kind == "done" for e in events))
            sent = [r["text"] for r in server.requests()]
            await tts.close()
            await task
            return sent
    assert run(main()) == ["Sent."]


def test_cancel_with_nothing_in_flight_keeps_the_warm_connection():
    async def main():
        async with FakeSmallest(chunks=1).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Done answer.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                await h.tts.cancel()
                await h.tts.speak("Next.")
                await h.tts.end_of_answer()
                await wait_for(lambda: h.kinds().count("done") == 2, timeout=2)  # real audio, not a timer
                return len(server.conns), audio_texts(h.events)
    assert run(main()) == (1, ["Done answer.", "Next."])


def test_reconnects_after_the_connection_drops_and_reports_the_lost_answer():
    async def main():
        async with FakeSmallest(chunks=1, drop_on_request=1).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Lost answer.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "error" in h.kinds())
                err = next(e for e in h.events if e.kind == "error")
                await wait_for(lambda: len(server.conns) == 2)  # automatic reconnect
                await h.tts.speak("Recovered.")  # a new answer works on the new connection
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return err, audio_texts(h.events)
    err, texts = run(main())
    assert not err.fatal and "connection" in err.message.lower()
    assert texts == ["Recovered."]


def test_connect_failure_is_retried_with_backoff():
    async def main():
        async with FakeSmallest(chunks=1, reject_status=503, reject_first=2).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Hello.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return server.attempts, audio_texts(h.events)
    attempts, texts = run(main())
    assert attempts == 3 and texts == ["Hello."]


def test_rejected_key_is_fatal_and_not_retried():
    async def main():
        async with FakeSmallest(reject_status=401).running() as server:
            async with Harness(server) as h:
                await h.tts.speak("Hello.")
                await wait_for(lambda: "error" in h.kinds())
                await asyncio.sleep(0.2)
                await h.tts.speak("More.")  # dead: a no-op, must not raise
                return server.attempts, next(e for e in h.events if e.kind == "error")
    attempts, err = run(main())
    assert attempts == 1 and err.fatal and "API key" in err.message and KEY not in err.message


def test_unreachable_server_gives_up_with_a_fatal_error():
    async def main():
        tts = SmallestTTS(cfg("ws://127.0.0.1:1/waves/v1/tts/live", max_reconnects=2, open_timeout_s=1))
        await tts.start()
        events = []
        task = asyncio.create_task(collect(tts, events))
        await wait_for(lambda: any(e.kind == "error" for e in events), timeout=10)
        await tts.close()
        await task
        return events
    events = run(main())
    assert any(e.kind == "error" and e.fatal for e in events) and events[-1].kind == "closed"


def test_error_frame_fails_the_answer_but_not_the_session():
    async def main():
        async with FakeSmallest(chunks=1, error_on="BAD").running() as server:
            async with Harness(server) as h:
                await h.tts.speak("BAD text.")
                await wait_for(lambda: "error" in h.kinds())
                await h.tts.speak("More of the same answer.")  # dropped: the answer already failed
                await h.tts.end_of_answer()
                await h.tts.speak("Next answer.")  # the following answer starts clean
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return next(e for e in h.events if e.kind == "error"), audio_texts(h.events), [r["text"] for r in server.requests()]
    err, texts, sent = run(main())
    assert not err.fatal and "Invalid input data" in err.message
    assert texts == ["Next answer."] and "More of the same answer." not in sent


def test_no_audio_within_the_timeout_fails_the_answer_and_recovers():
    async def main():
        async with FakeSmallest(chunks=1, stall=True).running() as server:
            async with Harness(server, first_audio_timeout_s=0.25) as h:
                await h.tts.speak("Hello?")
                await wait_for(lambda: "error" in h.kinds(), timeout=5)
                err = next(e for e in h.events if e.kind == "error")
                server.stall = False  # the service recovers
                await wait_for(lambda: len(server.conns) == 2)  # wedged socket replaced
                await h.tts.end_of_answer()
                await h.tts.speak("Again.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds())
                return err, audio_texts(h.events)
    err, texts = run(main())
    assert "no audio" in err.message and texts == ["Again."]


def test_a_stalled_socket_is_replaced_and_the_answer_resent_once():
    async def main():
        async with FakeSmallest(chunks=1, stall_first_conn_only=True).running() as server:
            async with Harness(server, first_audio_timeout_s=3.0, retry_after_s=0.3) as h:
                await h.tts.speak("Hello there.")
                await h.tts.end_of_answer()
                await wait_for(lambda: len(server.conns) == 2, timeout=5)  # fresh socket after the stall
                await wait_for(lambda: "done" in h.kinds(), timeout=5)
                return h.kinds(), audio_texts(h.events)
    kinds, texts = run(main())
    assert "error" not in kinds and texts == ["Hello there."]


def test_missing_complete_does_not_hang_the_answer_forever():
    async def main():
        async with FakeSmallest(chunks=1, send_complete=False).running() as server:
            async with Harness(server, done_grace_s=0.3) as h:
                await h.tts.speak("Hi.")
                await h.tts.end_of_answer()
                await wait_for(lambda: "done" in h.kinds(), timeout=5)
    run(main())


def test_keepalive_pings_are_sent_on_the_open_connection():
    async def main():
        async with FakeSmallest().running() as server:
            async with Harness(server, keepalive_s=0.05):
                await wait_for(lambda: server.pings >= 2, timeout=3)
    run(main())


def test_close_is_idempotent_and_ends_the_event_stream():
    async def main():
        async with FakeSmallest().running() as server:
            tts = SmallestTTS(cfg(server.url))
            await tts.start()
            events = []
            task = asyncio.create_task(collect(tts, events))
            await tts.close()
            await tts.close()
            await asyncio.wait_for(task, 3)
            return events
    assert run(main())[-1].kind == "closed"


def test_api_key_is_never_logged_or_in_repr(logs):
    c = cfg("ws://127.0.0.1:1/x")
    assert KEY not in repr(c) and KEY not in str(c)

    async def main():
        async with FakeSmallest(chunks=1, error_on="BAD").running() as server:
            async with Harness(server) as h:
                await h.tts.speak("BAD one.")
                await wait_for(lambda: "error" in h.kinds())
                await h.tts.speak("Fine.")
                await h.tts.end_of_answer()
            async with FakeSmallest(reject_status=401).running() as bad:
                async with Harness(bad) as h2:
                    await h2.tts.speak("x")
                    await wait_for(lambda: "error" in h2.kinds())
    run(main())
    assert KEY not in "\n".join(logs.lines)


def test_pcm_roundtrip_helper_is_consistent():
    assert pcm_of("ab") == b"ab" and pcm_of("abc") == b"abc "
