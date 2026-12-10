"""REAL-provider latency probe (costs a few cents). Prints only numbers, never keys or text.
  llm  : time-to-first-token of the configured Claude model, cold (new client) vs warm (reused client), plus after idle
  tts  : Smallest AI time-to-first-audio on a warm socket vs a fresh socket, by text length
Run inside the app container:  docker compose exec -T app python - llm < scripts/probe_providers.py
"""
import asyncio
import statistics as st
import sys
import time

from app.config import Settings
from app.providers.llm_base import LLMStats
from app.providers.llm_claude import ClaudeConfig, ClaudeLLM


def summary(name, xs):
    xs = sorted(xs)
    p = lambda q: xs[min(len(xs) - 1, round(q / 100 * (len(xs) - 1)))]
    print(f"{name:34s} n={len(xs):2d} min={xs[0]:6.0f} p50={st.median(xs):6.0f} max={xs[-1]:6.0f} ms  {[round(x) for x in xs]}")


async def ttft(llm, system, text):
    stats = LLMStats()
    t0 = time.monotonic()
    async for _ in llm.stream(system, [{"role": "user", "content": text}], stats):
        break  # first token is all we need; closing the generator cancels the request
    return (time.monotonic() - t0) * 1000, stats


async def probe_llm():
    s = Settings()
    system = open(s.llm_system_prompt_path, encoding="utf-8").read()
    cfg = ClaudeConfig.from_settings(s)
    print(f"model={cfg.model} effort={cfg.effort} thinking={cfg.thinking} system_prompt_chars={len(system)}")
    cold, warm, idle, attempts = [], [], [], []
    for i in range(3):  # a brand-new client each time = new TCP+TLS connection
        llm = ClaudeLLM(cfg)
        ms, stats = await ttft(llm, system, "Hello, how are you today?")
        cold.append(ms); attempts.append(stats.attempts)
    llm = ClaudeLLM(cfg)
    await ttft(llm, system, "Hi there.")
    for q in ["What can you help me with?", "Tell me a short fact.", "How is the weather usually in March?", "Thanks, that is helpful.",
              "Can you repeat that more simply?", "What is two plus two?", "Okay, goodbye for now.", "Hello again."]:
        ms, stats = await ttft(llm, system, q)
        warm.append(ms); attempts.append(stats.attempts)
        await asyncio.sleep(1.0)
    await asyncio.sleep(25)  # idle: does an unused pooled connection get slower?
    for q in ["Are you still there?", "One more question please."]:
        ms, stats = await ttft(llm, system, q)
        idle.append(ms); attempts.append(stats.attempts)
    summary("cold (new client/connection)", cold)
    summary("warm (reused client)", warm)
    summary("after 25 s idle", idle)
    print("attempts per call (1 = no retry):", attempts)


async def probe_llm_prompt_size():
    s = Settings()
    full = open(s.llm_system_prompt_path, encoding="utf-8").read()
    llm = ClaudeLLM(ClaudeConfig.from_settings(s))
    await ttft(llm, full, "Hi.")
    qs = ["What can you help me with?", "Tell me a short fact.", "Thanks, that is helpful.", "What is two plus two?",
          "Hello again.", "Okay, goodbye."]
    a, b = [], []
    for q in qs:  # interleaved so network drift hits both equally
        a.append((await ttft(llm, full, q))[0]); await asyncio.sleep(0.5)
        b.append((await ttft(llm, "You are a friendly voice assistant. Reply in one or two short sentences.", q))[0]); await asyncio.sleep(0.5)
    summary(f"full prompt ({len(full)} chars)", a)
    summary("tiny prompt (80 chars)", b)


async def probe_tts():
    from app.providers.tts_smallest import SmallestConfig, SmallestTTS
    s = Settings()
    texts = {"short": "Sure, I can help.", "medium": "Sure, I can help with that. What would you like to know first?",
             "long": "Sure, I can help with that. There are a few things we could look at, so tell me what matters most to you and we can start there."}

    async def first_audio(tts, text):
        t0 = time.monotonic()
        await tts.speak(text)
        await tts.end_of_answer()
        async for ev in tts.events():
            if ev.kind == "audio":
                ms = (time.monotonic() - t0) * 1000
                break
        async for ev in tts.events():  # drain to done so the socket is reusable
            if ev.kind in ("done", "error"):
                break
        return ms

    warm = {k: [] for k in texts}
    tts = SmallestTTS(SmallestConfig.from_settings(s))
    await tts.start(); await asyncio.sleep(2.0)
    for _ in range(4):
        for k, t in texts.items():
            warm[k].append(await first_audio(tts, t)); await asyncio.sleep(0.5)
    await tts.close()
    for k in texts:
        summary(f"warm socket, {k} ({len(texts[k])} chars)", warm[k])
    fresh = []
    for _ in range(4):  # a new provider = new websocket: connect + first audio, measured from start()
        tts = SmallestTTS(SmallestConfig.from_settings(s))
        t0 = time.monotonic()
        await tts.start()
        fresh.append(await first_audio(tts, texts["short"]))
        await tts.close()
    summary("fresh socket incl. connect, short", [x for x in fresh if x is not None])


async def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "llm"
    if which == "llm":
        await probe_llm()
    elif which == "prompt":
        await probe_llm_prompt_size()
    elif which == "tts":
        await probe_tts()


asyncio.run(main())
