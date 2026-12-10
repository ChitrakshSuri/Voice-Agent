"""TTSStage with an in-memory fake provider: ordering, states, metrics, char budget, failure, cancel."""
import asyncio
import json
import logging
import time

from app.pipeline.tts_stage import TTSStage, _now_ms
from tests.fake_tts import FakeTTS


class Rec(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def find(self, event):
        return [r for r in self.records if r.getMessage() == event]


class Rig:
    def __init__(self, tts=None, **stage_kw):
        self.tts = tts or FakeTTS()
        self.audio, self.texts, self.states, self.state_times = [], [], [], []
        self.stage = TTSStage(self.tts, self._audio, self._text, self._speaking, self._listening, **stage_kw)

    async def _audio(self, b): self.audio.append(b)
    async def _text(self, t): self.texts.append(json.loads(t))
    async def _speaking(self): self._st("speaking")
    async def _listening(self): self._st("listening")

    def _st(self, s):
        self.states.append(s)
        self.state_times.append(time.monotonic())

    async def __aenter__(self):
        self.rec = Rec()
        logging.getLogger().addHandler(self.rec)
        logging.getLogger().setLevel(logging.INFO)
        await self.stage.start()
        return self

    async def __aexit__(self, *exc):
        logging.getLogger().removeHandler(self.rec)
        await self.stage.close()

    async def until(self, pred, timeout=5.0):
        end = time.monotonic() + timeout
        while not pred():
            assert time.monotonic() < end, "timed out"
            await asyncio.sleep(0.005)

    async def answer(self, aid, texts, turn_end=None):
        self.stage.begin_answer(aid, turn_end if turn_end is not None else _now_ms())
        self.stage.note_first_delta(aid)
        for t in texts:
            await self.stage.speak(aid, t)
        await self.stage.end_of_answer(aid)


def run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=15)
    return asyncio.run(guarded())


def test_audio_is_forwarded_in_order_speaking_then_listening_after_playback():
    async def main():
        async with Rig(FakeTTS(chunk_ms=200)) as r:
            await r.answer(1, ["One.", "Two.", "Three."])
            await r.until(lambda: r.states == ["speaking"])
            t_speaking = r.state_times[0]
            assert r.stage.is_speaking()
            await r.until(lambda: r.states == ["speaking", "listening"])
            return [a.decode().strip() for a in r.audio], r.state_times[1] - t_speaking
    order, gap = run(main())
    assert order == ["One.", "Two.", "Three."]
    assert gap >= 0.45  # 3 x 200 ms of audio were queued in the browser: listening only after it played


def test_is_speaking_until_estimated_playback_end_plus_margin_then_false():
    async def main():
        async with Rig(FakeTTS(chunk_ms=150)) as r:
            assert not r.stage.is_speaking()
            await r.answer(1, ["Hi."])
            await r.until(lambda: r.states == ["speaking"])
            assert r.stage.is_speaking()
            await r.until(lambda: "listening" in r.states)
            await asyncio.sleep(0.4)  # past the safety margin
            return r.stage.is_speaking()
    assert run(main()) is False


def test_turn_metrics_are_logged_with_the_key_number():
    async def main():
        async with Rig(FakeTTS(chunk_ms=100, first_delay=0.05)) as r:
            await r.answer(1, ["Hello."], turn_end=_now_ms() - 40)
            await r.until(lambda: "listening" in r.states)
            return r.rec.find("turn_metrics")
    (m,) = run(main())
    assert m.outcome == "completed" and m.tts_chars == 6 and m.chunks == 1
    assert m.turn_end_to_first_llm_delta_ms >= 40
    assert m.first_chunk_to_first_audio_ms >= 40  # the fake's 50 ms synthesis delay
    assert m.turn_end_to_first_audio_sent_ms >= m.turn_end_to_first_llm_delta_ms + m.first_chunk_to_first_audio_ms - 5
    assert abs(m.audio_s - 0.1) < 0.01


def test_char_budget_stops_speaking_tells_the_browser_and_finishes_the_answer():
    async def main():
        async with Rig(FakeTTS(chunk_ms=50), max_chars=20) as r:
            await r.answer(1, ["Ten chars.", "Ten chars!", "Over limit."])
            await r.until(lambda: "listening" in r.states)
            await r.answer(2, ["Next answer."])  # the budget is gone for the rest of the session
            await r.until(lambda: r.states.count("listening") == 2)
            return r
    r = run(main())
    assert r.tts.spoken == ["Ten chars.", "Ten chars!"] and r.stage.chars_total == 20 and r.stage.dead
    assert [m["code"] for m in r.texts if m["type"] == "error"] == ["tts_char_limit"]  # told once


def test_tts_failure_shows_error_and_the_next_answer_still_speaks():
    async def main():
        async with Rig(FakeTTS(chunk_ms=50, fail_on="BAD")) as r:
            await r.answer(1, ["BAD one.", "More."])
            await r.until(lambda: "listening" in r.states)
            await r.answer(2, ["Good one."])
            await r.until(lambda: r.states.count("listening") == 2)
            return r
    r = run(main())
    assert [m["code"] for m in r.texts if m["type"] == "error"] == ["tts_failed"]
    assert r.states == ["listening", "speaking", "listening"]  # answer 1: text only; answer 2: spoken
    assert not r.stage.dead and r.tts.spoken[-1] == "Good one."


def test_fatal_tts_error_means_text_only_for_the_rest_of_the_session():
    async def main():
        async with Rig(FakeTTS(chunk_ms=50, fatal_on="DOWN")) as r:
            await r.answer(1, ["DOWN now."])
            await r.until(lambda: "listening" in r.states)
            await r.answer(2, ["Text only."])
            await r.until(lambda: r.states.count("listening") == 2)
            return r
    r = run(main())
    assert r.stage.dead and "Text only." not in r.tts.spoken
    assert [m["code"] for m in r.texts if m["type"] == "error"] == ["tts_unavailable"]


def test_cancel_while_still_generating_clears_the_browser_and_stops_the_provider():
    async def main():
        async with Rig(FakeTTS(chunk_ms=300)) as r:
            r.stage.begin_answer(1, _now_ms())
            await r.stage.speak(1, "Long answer.")
            await r.stage.speak(1, "Second part.")  # the LLM has not finished: no end_of_answer yet
            await r.until(lambda: r.audio)
            r.stage.cancel("new_speech")
            assert not r.stage.is_speaking()  # state is invalidated synchronously
            await r.until(lambda: r.tts.cancelled == 1)
            n = len(r.audio)
            await asyncio.sleep(0.3)
            return r, n
    r, n = run(main())
    assert {"type": "clear_audio", "generation_id": 1} in r.texts and len(r.audio) == n  # tagged with the cancelled generation  # no stale audio afterwards
    assert [m.outcome for m in r.rec.find("turn_metrics")] == ["cancelled"]
    assert r.states == ["speaking"]  # never flipped to listening by the cancelled answer


def test_cancel_while_the_browser_is_still_playing_a_finished_answer_flushes_it():
    async def main():
        async with Rig(FakeTTS(chunk_ms=600)) as r:
            await r.answer(1, ["Fully generated."])
            await r.until(lambda: r.audio)
            await asyncio.sleep(0.05)  # generation is done, 600 ms of audio sit in the browser queue
            r.stage.cancel("user_speech")
            await r.until(lambda: r.tts.cancelled == 1)
            await asyncio.sleep(0.8)  # the scheduled `listening` must not fire for the cancelled answer
            return r
    r = run(main())
    assert {"type": "clear_audio", "generation_id": 1} in r.texts and r.states == ["speaking"]


def test_cancel_before_any_audio_sends_no_clear_audio():
    async def main():
        async with Rig(FakeTTS(first_delay=0.3)) as r:
            await r.answer(1, ["Slow start."])
            await asyncio.sleep(0.05)
            r.stage.cancel("new_speech")
            await r.until(lambda: r.tts.cancelled == 1)
            await asyncio.sleep(0.4)
            return r
    r = run(main())
    assert not any(m.get("type") == "clear_audio" for m in r.texts) and r.audio == []


def test_cancel_is_idempotent_and_a_noop_when_idle():
    async def main():
        async with Rig() as r:
            r.stage.cancel("x")  # idle
            await r.answer(1, ["Hi."])
            await r.until(lambda: "listening" in r.states)
            await asyncio.sleep(0.5)  # playback over
            r.stage.cancel("x")  # finished and played: nothing to do
            await asyncio.sleep(0.05)
            return r
    r = run(main())
    assert r.tts.cancelled == 0 and r.texts == []


def test_text_for_a_cancelled_or_superseded_answer_is_not_spoken():
    async def main():
        async with Rig(FakeTTS(chunk_ms=50)) as r:
            r.stage.begin_answer(1, _now_ms())
            await r.stage.speak(1, "Old one.")
            r.stage.begin_answer(2, _now_ms())  # answer 1 unfinished: superseded (cancelled)
            await r.stage.speak(1, "Stale chunk of answer one.")  # a late chunk of the old answer
            await r.stage.speak(2, "New one.")
            await r.stage.end_of_answer(2)
            await r.until(lambda: "listening" in r.states)
            return r
    r = run(main())
    assert r.tts.spoken == ["Old one.", "New one."] and r.tts.cancelled >= 1


def test_answer_without_chunks_just_returns_to_listening():
    async def main():
        async with Rig() as r:
            await r.answer(1, [])
            await r.until(lambda: r.states == ["listening"])
            return r
    assert run(main()).tts.ended == 0  # the provider was never involved
