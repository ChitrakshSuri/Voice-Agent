"""OPTIONAL live test: streams tests/fixtures/speech_test.wav to the real Deepgram API.

Runs ONLY when RUN_LIVE_TESTS=1 (and DEEPGRAM_API_KEY is set): it spends a little of your credit.
Run:  docker compose run --rm -e RUN_LIVE_TESTS=1 app pytest -q -s tests/test_stt_live.py
Env:  LIVE_SECONDS=20 (how much of the WAV to send), DEEPGRAM_LANGUAGE=multi|en-IN|hi ...
"""
import asyncio
import os
import wave

import pytest

from app.config import Settings
from app.providers.stt_deepgram import DeepgramConfig, DeepgramSTT
from tests.conftest import ROOT

WAV = ROOT / "tests" / "fixtures" / "speech_test.wav"

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1" or not os.environ.get("DEEPGRAM_API_KEY"),
    reason="live test skipped: set RUN_LIVE_TESTS=1 (and DEEPGRAM_API_KEY) to run it",
)


def test_live_transcription_of_fixture():
    if not WAV.exists():
        pytest.skip(f"Missing {WAV}")
    seconds = float(os.environ.get("LIVE_SECONDS", "20"))
    with wave.open(str(WAV), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        pcm = w.readframes(int(seconds * 16000))

    cfg = DeepgramConfig.from_settings(Settings())
    print(f"\nmodel={cfg.model} language={cfg.language} hints={cfg.language_hints} "
          f"endpointing={cfg.endpointing_ms}ms, sending {len(pcm) / 32000:.1f}s of audio")

    async def main():
        p = DeepgramSTT(cfg)
        finals, errors = [], []

        async def collect():
            async for ev in p.events():
                if ev.kind == "final" and ev.text:
                    finals.append(ev)
                    print(f"  final [{ev.start_s:6.2f}s +{ev.duration_s:4.2f}s conf={ev.confidence:.2f}]: {ev.text}")
                elif ev.kind == "error":
                    errors.append(ev)

        collector = asyncio.create_task(collect())
        await p.start()
        for i in range(0, len(pcm), 640):  # 20 ms frames at ~real time
            await p.send_audio(pcm[i : i + 640])
            await asyncio.sleep(0.02 / 1.2)
        await p.finalize()
        await asyncio.sleep(2)
        await p.close()
        await asyncio.wait_for(collector, 5)
        return finals, errors

    finals, errors = asyncio.run(main())
    assert not errors, [e.message for e in errors]
    assert finals, "Deepgram returned no transcript"
    print("\nFULL TRANSCRIPT:", " ".join(e.text for e in finals))
