"""LIVE Smallest AI test: runs ONLY with RUN_LIVE_TESTS=1 and SMALLEST_API_KEY set.

Costs about 250 characters of TTS (a fraction of a cent). It synthesizes a Hinglish sentence plus a Hindi
sentence with the configured voice, SAVES A WAV so you can listen to it (tests/output/), and prints the real
latency numbers: first audio on the pre-connected socket, on a warm socket, and after a cancel.

  RUN_LIVE_TESTS=1 docker compose run --rm -e RUN_LIVE_TESTS=1 app pytest -q -s tests/test_tts_live.py
Env: TTS_VOICE_ID (default kaustubh), TTS_SAMPLE_RATE (default 24000), LIVE_TTS_TEXT.
"""
import array
import asyncio
import math
import os
import time
import wave
from pathlib import Path

import pytest
from pydantic import SecretStr

from app.providers.tts_smallest import SmallestConfig, SmallestTTS

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1" or not os.environ.get("SMALLEST_API_KEY"),
    reason="live test skipped: set RUN_LIVE_TESTS=1 (and SMALLEST_API_KEY) to run it",
)

OUT = Path(__file__).resolve().parent / "output"
HINGLISH = os.environ.get("LIVE_TTS_TEXT", "Namaste! Aaj ka mausam bahut accha hai, toh chalo bahar chalte hain.")
HINDI = "मैं आपकी मदद के लिए यहाँ हूँ, बताइए आज क्या जानना चाहते हैं?"


async def speak_answer(tts, texts, timeout=25):
    """Speak one answer; return (pcm bytes, first_audio_ms, total_ms)."""
    pcm, first, t0 = bytearray(), None, time.monotonic()
    speak_answer.first_abs = None
    for t in texts:
        await tts.speak(t)
    await tts.end_of_answer()
    async with asyncio.timeout(timeout):
        async for ev in tts.events():
            if ev.kind == "audio":
                if first is None:
                    first = (time.monotonic() - t0) * 1000
                    speak_answer.first_abs = time.monotonic()
                pcm += ev.audio
            elif ev.kind == "done":
                break
            elif ev.kind == "error":
                raise AssertionError(f"TTS error: {ev.message}")
    return bytes(pcm), first, (time.monotonic() - t0) * 1000


def rms(pcm: bytes) -> float:
    samples = array.array("h", pcm[: len(pcm) // 2 * 2])
    return math.sqrt(sum(x * x for x in samples) / max(1, len(samples)))


def test_live_hinglish_synthesis_saves_a_wav_and_reports_latency():
    rate = int(os.environ.get("TTS_SAMPLE_RATE", "24000"))
    voice = os.environ.get("TTS_VOICE_ID", "kaustubh")
    cfg = SmallestConfig(api_key=SecretStr(os.environ["SMALLEST_API_KEY"]), voice_id=voice, sample_rate=rate)

    async def go():
        tts = SmallestTTS(cfg)
        t_start = time.monotonic()
        await tts.start()
        for _ in range(100):  # wait for the pre-connect to finish (what happens while the user is silent)
            if tts._ws is not None:
                break
            await asyncio.sleep(0.02)
        connect_ms = (time.monotonic() - t_start) * 1000
        try:
            a1 = await speak_answer(tts, [HINGLISH, HINDI])  # first answer: pre-connected socket
            a2 = await speak_answer(tts, [HINGLISH])  # second answer: warm socket
            await tts.speak("Yeh ek bahut lamba vaakya hai jisko hum beech mein hi rok denge. " * 3)
            async for ev in tts.events():  # cancel mid-speech
                if ev.kind == "audio":
                    break
            t_cancel = time.monotonic()
            await tts.cancel()
            a3 = await speak_answer(tts, ["Theek hai."])  # right after the cancel: fresh socket
            cancel_to_audio_ms = (speak_answer.first_abs - t_cancel) * 1000
            return connect_ms, a1, a2, a3, cancel_to_audio_ms
        finally:
            await tts.close()

    connect_ms, a1, a2, a3, cancel_to_audio_ms = asyncio.run(go())
    OUT.mkdir(exist_ok=True)
    path = OUT / f"hinglish_{voice}_{rate}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a1[0])
    secs = len(a1[0]) / 2 / rate
    print(f"\nLIVE voice={voice} rate={rate}Hz wav={path} audio={secs:.1f}s ({len(a1[0]) / secs / 1024:.0f} KiB/s)"
          f"\n  pre-connect: {connect_ms:.0f} ms (done before the user finishes speaking)"
          f"\n  first audio, pre-connected socket: {a1[1]:.0f} ms | warm socket: {a2[1]:.0f} ms"
          f"\n  answer fully generated in {a1[2]:.0f} ms for {secs:.1f} s of audio ({secs / (a1[2] / 1000):.1f}x realtime)"
          f"\n  cancel -> first audio of the next answer (new connection included): {cancel_to_audio_ms:.0f} ms")
    assert secs > 3 and rms(a1[0]) > 200, "audio is empty or silent"
    assert a1[1] < 3000 and a2[1] < 3000
    assert 0.3 < len(a3[0]) / 2 / rate < 3, "the answer after a cancel is silent, or stale audio of the cancelled one leaked in"
