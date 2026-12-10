"""Drive a running server like a browser would: stream WAV speech at real time, ack playback, record timings.

REAL providers when pointed at the real server (costs a few cents of STT/LLM/TTS); nothing here is mocked.
Usage: python scripts/ws_driver.py [--url ws://localhost:8000/ws] [--wav tests/fixtures/speech_test.wav]
           [--turns 3] [--slice-s 4] [--hangup listening|speaking|thinking|none]
It sends no audio the user did not provide and prints only numbers (no transcripts).
"""
import argparse
import asyncio
import json
import time
import wave

import websockets

FRAME_BYTES = 640  # 20 ms of 16 kHz mono PCM16


def load(path):
    w = wave.open(path)
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
    return w.readframes(w.getnframes())


async def run_session(url, pcm, turns, slice_s, hangup):
    out = {"turns": [], "events": []}
    async with websockets.connect(url, max_size=None) as ws:
        st = {"state": None, "gen": None, "audio_bytes": 0, "rate": 24000, "t_first": None, "last_audio": 0.0}
        cond = asyncio.Condition()

        async def reader():
            async for msg in ws:
                now = time.monotonic()
                if isinstance(msg, bytes):
                    gen = int.from_bytes(msg[:4], "little")
                    if st["gen"] != gen:
                        st.update(gen=gen, audio_bytes=0, t_first=now)
                        await ws.send(json.dumps({"type": "audio_received", "generation_id": gen}))
                        await ws.send(json.dumps({"type": "playback_started", "generation_id": gen, "audible_in_ms": 0}))
                        out["events"].append(("audio_first", gen, now))
                    st["audio_bytes"] += len(msg) - 4
                    st["last_audio"] = now
                    continue
                m = json.loads(msg)
                if m["type"] == "audio_format":
                    st["rate"] = m["sample_rate"]
                if m["type"] == "state":
                    st["state"] = m["state"]
                    out["events"].append(("state", m["state"], now))
                if m["type"] == "error":
                    out["events"].append(("error", m.get("code"), now))
                async with cond:
                    cond.notify_all()

        async def player():  # a browser plays audio in real time, then reports it drained
            while True:
                await asyncio.sleep(0.05)
                if st["state"] == "speaking" and st["t_first"] and st["gen"] is not None:
                    dur = st["audio_bytes"] / 2 / st["rate"]
                    if time.monotonic() - st["t_first"] >= dur and time.monotonic() - st["last_audio"] > 0.3:
                        await ws.send(json.dumps({"type": "playback_ended", "generation_id": st["gen"],
                                                  "reason": "drained", "played_ms": dur * 1000}))
                        st["t_first"] = None

        tasks = [asyncio.create_task(reader()), asyncio.create_task(player())]

        async def wait_state(name, timeout):
            async with cond:
                await asyncio.wait_for(cond.wait_for(lambda: st["state"] == name), timeout)

        try:
            await wait_state("listening", 10)
            per = int(slice_s * 16000) * 2
            for i in range(turns):
                chunk = pcm[(i * per) % max(1, len(pcm) - per):][:per]
                frames = [chunk[j:j + FRAME_BYTES] for j in range(0, len(chunk), FRAME_BYTES)]
                frames += [bytes(FRAME_BYTES)] * 75  # 1.5 s of silence ends the turn
                t0 = time.monotonic()
                for k, f in enumerate(frames):
                    await ws.send(f)
                    await asyncio.sleep(max(0, t0 + (k + 1) * 0.02 - time.monotonic()))
                out["turns"].append({"speech_end_at": t0 + len(chunk) / FRAME_BYTES * 0.02})
                if i == turns - 1 and hangup in ("thinking", "speaking"):
                    await wait_state(hangup, 20)
                    break
                await wait_state("thinking", 15)
                await wait_state("speaking", 20)
                await wait_state("listening", 40)
        finally:
            for t in tasks:
                t.cancel()
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--wav", default="tests/fixtures/speech_test.wav")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--slice-s", type=float, default=4.0)
    ap.add_argument("--hangup", default="listening")
    a = ap.parse_args()
    t = time.monotonic()
    out = await run_session(a.url, load(a.wav), a.turns, a.slice_s, a.hangup)
    print(f"done in {time.monotonic() - t:.1f}s, turns driven: {len(out['turns'])}, errors: "
          f"{[e for e in out['events'] if e[0] == 'error']}")


if __name__ == "__main__":
    asyncio.run(main())
