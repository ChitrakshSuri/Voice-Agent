"""In-memory fake TTS provider for stage/session tests (no network)."""
import asyncio

from app.providers.tts_base import TTSEvent, TTSProvider


class FakeTTS(TTSProvider):
    """Each speak(text) produces ONE audio event of `chunk_ms` milliseconds whose bytes start with the text
    (so tests can see which text it came from). `done` follows end_of_answer once all audio was emitted."""

    def __init__(self, sample_rate=24000, chunk_ms=200, first_delay=0.0, fail_on=None, fatal_on=None, hold=False):
        self.sample_rate, self.chunk_ms, self.first_delay = sample_rate, chunk_ms, first_delay
        self.fail_on, self.fatal_on, self.hold = fail_on, fatal_on, hold
        self.spoken: list[str] = []
        self.ended = 0
        self.cancelled = 0
        self.started = self.closed = False
        self._events: asyncio.Queue = asyncio.Queue()
        self._work: asyncio.Queue = asyncio.Queue()
        self._gen = 0
        self._worker: asyncio.Task | None = None

    async def start(self):
        self.started = True
        self._worker = asyncio.create_task(self._loop())

    async def speak(self, text):
        self.spoken.append(text)
        self._work.put_nowait((self._gen, "speak", text))

    async def end_of_answer(self):
        self.ended += 1
        self._work.put_nowait((self._gen, "end", ""))

    async def cancel(self):
        self.cancelled += 1
        self._gen += 1
        while not self._work.empty():
            self._work.get_nowait()

    async def close(self):
        self.closed = True
        if self._worker:
            self._worker.cancel()
        self._events.put_nowait(TTSEvent("closed"))

    async def events(self):
        while True:
            ev = await self._events.get()
            yield ev
            if ev.kind == "closed":
                return

    async def _loop(self):
        while True:
            gen, kind, text = await self._work.get()
            if kind == "speak":
                await asyncio.sleep(self.first_delay)
                if gen != self._gen or self.hold:
                    continue
                if self.fatal_on and self.fatal_on in text:
                    self._events.put_nowait(TTSEvent("error", message="boom (fatal)", fatal=True))
                elif self.fail_on and self.fail_on in text:
                    self._events.put_nowait(TTSEvent("error", message="boom"))
                else:
                    n = int(self.chunk_ms * self.sample_rate * 2 / 1000)
                    self._events.put_nowait(TTSEvent("audio", audio=text.encode().ljust(n, b" ")[:n] if len(text) <= n else text.encode()[:n]))
            elif gen == self._gen and not self.hold:
                self._events.put_nowait(TTSEvent("done"))
