"""Deepgram live speech-to-text over its WebSocket API (Nova-3, endpoint /v1/listen).

Docs used (developers.deepgram.com, read 2026-12-08): "Getting started" live streaming,
Finalize, Audio Keep Alive, Close Stream, Utterance End, Endpointing, Interim results,
Multilingual Codeswitching, Nova-3 language prompting, "Recovering from connection errors".
We speak the raw protocol with the async `websockets` library instead of Deepgram's SDK,
whose live client is thread-based and would not fit our asyncio pipeline.

Protocol facts this code relies on:
  * Auth: header `Authorization: Token <key>` (the key is never put in the URL or logs).
  * Audio: raw binary frames; we declare encoding=linear16, sample_rate=16000, channels=1.
  * Control (JSON text frames): {"type":"KeepAlive"} every 3-5 s (server closes after ~12 s of
    silence), {"type":"Finalize"} flush now, {"type":"CloseStream"} finish and close.
  * Results: {"type":"Results","is_final":..,"speech_final":..,"from_finalize":..,
    "channel":{"alternatives":[{"transcript":..,"confidence":..}]},"start":..,"duration":..}
  * {"type":"UtteranceEnd"} when a >= utterance_end_ms gap follows the last final word.
  * Audio may be sent at most ~1.25x real time, so replaying a backlog is paced.
"""
import asyncio
from array import array
import contextlib
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import AsyncIterator
from urllib.parse import urlencode

from pydantic import SecretStr
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

from app.config import Settings
from app.providers.stt_base import STTEvent, STTProvider
from app.observability import get_hub
from app.utils.logging import get_logger

log = get_logger("stt.deepgram")

# The websockets library logs EVERY request header at DEBUG level, including our
# `Authorization: Token <key>`. Give its traffic a dedicated logger pinned to WARNING so the
# API key cannot reach the logs even when the app runs with LOG_LEVEL=DEBUG.
_wire_log = logging.getLogger("stt.deepgram.wire")
_wire_log.setLevel(logging.WARNING)

BYTES_PER_SECOND = 32_000  # 16 kHz * 2 bytes


@dataclass
class DeepgramConfig:
    api_key: SecretStr = field(repr=False)  # repr=False: never printed, even by accident
    url: str = "wss://api.deepgram.com/v1/listen"
    model: str = "nova-3"
    language: str = "multi"
    language_hints: tuple[str, ...] = ()
    endpointing_ms: int = 300
    utterance_end_ms: int = 1000
    smart_format: bool = True
    sample_rate: int = 16000
    keepalive_interval_s: float = 3.0
    reconnect_base_s: float = 0.5
    reconnect_max_s: float = 5.0
    max_reconnects: int = 5
    buffer_max_s: float = 10.0
    open_timeout_s: float = 4.0  # measured handshake: 0.9-1.8 s; one attempt hung the full 10 s, stalling the first turn
    replay_silence_rms: int = 120  # backlog chunks quieter than this (and not near speech) are not replayed
    replay_pad_chunks: int = 15  # keep this many chunks around speech (~300 ms of 20 ms frames)
    ping_interval_s: float = 2.0
    ping_timeout_s: float = 5.0
    replay_speed: float = 1.2  # backlog replay speed vs real time (API limit is 1.25)
    replay_burst_s: float = 1.0  # this much backlog may be sent instantly

    @classmethod
    def from_settings(cls, s: Settings) -> "DeepgramConfig":
        return cls(
            api_key=s.deepgram_api_key,
            url=s.deepgram_url,
            model=s.deepgram_model,
            language=s.deepgram_language,
            language_hints=tuple(h.strip() for h in s.deepgram_language_hints.split(",") if h.strip()),
            endpointing_ms=s.deepgram_endpointing_ms,
            utterance_end_ms=s.deepgram_utterance_end_ms,
            smart_format=s.deepgram_smart_format,
            buffer_max_s=s.stt_buffer_max_s,
            max_reconnects=s.stt_max_reconnects,
        )

    def query(self) -> str:
        params: list[tuple[str, str]] = [
            ("model", self.model),
            ("language", self.language),
            ("encoding", "linear16"),
            ("sample_rate", str(self.sample_rate)),
            ("channels", "1"),
            ("interim_results", "true"),
            ("endpointing", str(self.endpointing_ms)),
            ("smart_format", "true" if self.smart_format else "false"),
        ]
        if self.utterance_end_ms > 0:  # Deepgram needs >= 1000 and interim_results=true
            params.append(("utterance_end_ms", str(max(1000, self.utterance_end_ms))))
        if self.language == "multi":  # hints bias language detection; ignored otherwise
            params += [("language_hint", h) for h in self.language_hints]
        return urlencode(params)


class DeepgramSTT(STTProvider):
    def __init__(self, cfg: DeepgramConfig) -> None:
        self.cfg = cfg
        self._events: asyncio.Queue[STTEvent] = asyncio.Queue()
        self._overflow = 0
        self._backlog: deque[bytes] = deque()  # audio waiting for a ready connection
        self._backlog_bytes = 0
        self.dropped_bytes = 0
        self._ws: ClientConnection | None = None
        self._ready = False  # connected AND backlog drained: safe to send directly
        self._finalize_pending = False
        self._closing = False
        self._task: asyncio.Task | None = None
        self._last_send = time.monotonic()

    # ---------------- public interface ----------------
    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="deepgram-stt")

    async def send_audio(self, pcm16: bytes) -> None:
        if self._closing or not pcm16:
            return
        if self._ready and self._ws is not None:
            try:
                await self._send(pcm16)
                return
            except ConnectionClosed:
                self._ready = False  # the run loop will notice and reconnect; keep this audio
        self._buffer(pcm16)

    async def finalize(self) -> None:
        if self._ready and self._ws is not None:
            try:
                await self._send(json.dumps({"type": "Finalize"}))
                return
            except ConnectionClosed:
                self._ready = False
        self._finalize_pending = True  # sent right after the backlog is replayed

    def events(self) -> AsyncIterator[STTEvent]:
        return self._iter_events()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        task = self._task
        if task is None:
            return
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(Exception):  # ask the server to flush and hang up
                await ws.send(json.dumps({"type": "CloseStream"}))
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
        task.cancel()  # no-op if it already finished
        with contextlib.suppress(asyncio.CancelledError):
            await task

    # ---------------- internals ----------------
    async def _iter_events(self) -> AsyncIterator[STTEvent]:
        while True:
            ev = await self._events.get()
            yield ev
            if ev.kind == "closed":
                return

    EVENTS_MAX = 500  # waiting for the session to read them; only reached if the consumer stalls

    def _emit(self, ev: STTEvent) -> None:
        if ev.kind == "interim" and self._events.qsize() >= self.EVENTS_MAX:  # interims are superseded anyway; finals / errors are kept
            self._overflow += 1
            if self._overflow == 1 or self._overflow % 500 == 0:
                log.warning("stt_events_overflow", extra={"dropped": self._overflow})
            return
        self._events.put_nowait(ev)

    def _buffer(self, pcm16: bytes) -> None:
        self._backlog.append(pcm16)
        self._backlog_bytes += len(pcm16)
        limit = int(self.cfg.buffer_max_s * BYTES_PER_SECOND)
        while self._backlog_bytes > limit and len(self._backlog) > 1:
            dropped = self._backlog.popleft()  # bounded: keep the newest audio
            self._backlog_bytes -= len(dropped)
            self.dropped_bytes += len(dropped)

    async def _send(self, data: bytes | str) -> None:
        assert self._ws is not None
        await self._ws.send(data)
        self._last_send = time.monotonic()

    async def _run(self) -> None:
        attempt = 0
        try:
            while not self._closing:
                try:
                    t_connect = time.monotonic()
                    log.info("stt_connecting", extra={"attempt": attempt, "url": f"{self.cfg.url}?{self.cfg.query()}"})
                    async with connect(
                        f"{self.cfg.url}?{self.cfg.query()}",
                        additional_headers={"Authorization": f"Token {self.cfg.api_key.get_secret_value()}"},
                        open_timeout=self.cfg.open_timeout_s,
                        ping_interval=self.cfg.ping_interval_s,
                        ping_timeout=self.cfg.ping_timeout_s,
                        compression=None,  # raw audio does not compress
                        logger=_wire_log,
                    ) as ws:
                        self._ws = ws
                        self._handshake_ms = round((time.monotonic() - t_connect) * 1000)
                        await self._replay_backlog(ws)
                        attempt = 0
                        keepalive = asyncio.create_task(self._keepalive_loop())
                        try:
                            async for raw in ws:
                                self._handle(raw)
                        finally:
                            keepalive.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await keepalive
                    log.info("stt_disconnected", extra={"closing": self._closing})
                except asyncio.CancelledError:
                    raise
                except InvalidStatus as e:
                    status = e.response.status_code
                    if status in (401, 403):  # wrong/expired key: retrying cannot help
                        self._emit(STTEvent("error", message=f"Deepgram rejected the API key (HTTP {status})", fatal=True))
                        return
                    log.warning("stt_connect_failed", extra={"http_status": status})
                    get_hub().provider_event("deepgram", "connect_failure")
                except (OSError, ConnectionClosed, InvalidHandshake, TimeoutError) as e:
                    rcvd = getattr(e, "rcvd", None)
                    log.warning("stt_connection_error", extra={
                        "error": type(e).__name__, "detail": str(e)[:200],
                        "close_code": getattr(rcvd, "code", None), "close_reason": (getattr(rcvd, "reason", "") or "")[:200],
                        "backlog_ms": round(self._backlog_bytes / 32)})
                    get_hub().provider_event("deepgram", "timeout" if isinstance(e, TimeoutError) else "connect_failure")
                finally:
                    self._ready = False
                    self._ws = None

                if self._closing:
                    return
                attempt += 1
                if attempt > self.cfg.max_reconnects:
                    self._emit(STTEvent("error", message="Deepgram unreachable after retries", fatal=True))
                    return
                delay = min(self.cfg.reconnect_max_s, self.cfg.reconnect_base_s * 2 ** (attempt - 1))
                log.warning("stt_reconnecting", extra={"attempt": attempt, "delay_s": delay})
                get_hub().provider_event("deepgram", "reconnect")
                await asyncio.sleep(delay)
        finally:
            self._emit(STTEvent("closed"))

    def _trim_backlog_silence(self) -> int:
        """Drop quiet chunks from the offline backlog (keeping a margin around speech): replay runs at only
        ~1.2x real time, so every second of silence replayed is a second the transcript arrives late.
        Returns the milliseconds dropped."""
        chunks = list(self._backlog)
        if not chunks:
            return 0
        loud = []
        for c in chunks:
            samples = array("h", c[: len(c) // 2 * 2])
            loud.append(bool(samples) and (sum(x * x for x in samples) / len(samples)) ** 0.5 >= self.cfg.replay_silence_rms)
        if not any(loud):
            return 0  # nothing recognisable as speech: leave it alone (a quiet voice must not be thrown away)
        keep = [False] * len(chunks)
        pad = self.cfg.replay_pad_chunks
        for i, is_loud in enumerate(loud):
            if is_loud:
                for j in range(max(0, i - pad), min(len(chunks), i + pad + 1)):
                    keep[j] = True
        dropped = 0
        self._backlog = deque(c for c, k in zip(chunks, keep) if k)
        for c, k in zip(chunks, keep):
            if not k:
                dropped += len(c)
        self._backlog_bytes -= dropped
        return round(dropped / 32)

    async def _replay_backlog(self, ws: ClientConnection) -> None:
        """Send audio buffered while we were offline, paced to <= replay_speed x real time."""
        silence_dropped_ms = self._trim_backlog_silence()
        sent_s = 0.0
        t0 = time.monotonic()
        replayed = 0
        while self._backlog:  # frames added meanwhile by send_audio() are drained too
            chunk = self._backlog[0]
            ahead = sent_s - (time.monotonic() - t0) * self.cfg.replay_speed
            if ahead > self.cfg.replay_burst_s:
                await asyncio.sleep(ahead - self.cfg.replay_burst_s)
            await ws.send(chunk)  # only forget the chunk once it was sent
            self._backlog.popleft()
            self._backlog_bytes -= len(chunk)
            sent_s += len(chunk) / BYTES_PER_SECOND
            replayed += len(chunk)
        self._last_send = time.monotonic()
        if self._finalize_pending:
            self._finalize_pending = False
            await ws.send(json.dumps({"type": "Finalize"}))
        self._ready = True  # no await between the empty-check and this line: nothing can slip in
        log.info("stt_connected", extra={
            "handshake_ms": getattr(self, "_handshake_ms", None), "replay_took_ms": round((time.monotonic() - t0) * 1000),
            "replayed_ms": round(replayed / 32), "silence_trimmed_ms": silence_dropped_ms, "dropped_ms": round(self.dropped_bytes / 32)})

    async def _keepalive_loop(self) -> None:
        interval = self.cfg.keepalive_interval_s
        while True:
            await asyncio.sleep(interval / 2)
            if self._ready and time.monotonic() - self._last_send >= interval:
                try:
                    await self._send(json.dumps({"type": "KeepAlive"}))
                except ConnectionClosed:
                    return

    def _handle(self, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            return
        try:
            msg = json.loads(raw)
        except ValueError:
            log.warning("stt_bad_json")
            return
        kind = msg.get("type")
        if kind == "Results":
            alt = (msg.get("channel", {}).get("alternatives") or [{}])[0]
            text = alt.get("transcript", "") or ""
            is_final = bool(msg.get("is_final"))
            if not text and not is_final:
                return  # empty interim: nothing to show
            self._emit(STTEvent(
                "final" if is_final else "interim", text,
                speech_final=bool(msg.get("speech_final")),
                from_finalize=bool(msg.get("from_finalize")),
                confidence=float(alt.get("confidence", 0.0) or 0.0),
                start_s=float(msg.get("start", 0.0) or 0.0),
                duration_s=float(msg.get("duration", 0.0) or 0.0),
            ))
        elif kind == "UtteranceEnd":
            self._emit(STTEvent("utterance_end"))
        elif kind in ("Error", "Warning"):
            self._emit(STTEvent("error", message=str(msg.get("description") or msg.get("message") or kind)))
        # Metadata / SpeechStarted: nothing to do
