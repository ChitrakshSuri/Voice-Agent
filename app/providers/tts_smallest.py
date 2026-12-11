"""Smallest AI Lightning streaming TTS over one persistent WebSocket.

Docs used (read 2026-12-08, https://docs.smallest.ai/models/text-to-speech/streaming and
/api-reference/models/text-to-speech/tts), plus live measurements against the real API:

  endpoint   wss://api.smallest.ai/waves/v1/tts/live  (+ ?timeout=N idle timeout, default 60 s, max 180)
  auth       `Authorization: Bearer <key>` header on the handshake (server-side only)
  request    one JSON text frame per piece of text:
             {"text", "voice_id", "model", "sample_rate", "complete_backoff_ms", "speed"?, "language"?,
              "session_id", "request_id"}
  response   JSON frames: {"status":"chunk","data":{"audio":<base64 raw PCM16 LE mono>}, request_id, ...}
             {"status":"complete"}  and  {"status":"error","message":...,"errors":[...]}
  rates      8000 / 16000 / 24000 / 44100 Hz (22050 is rejected). We default to 24000.
  end/cancel there is no per-request "end" flag for plain requests: each request gets its own
             `complete` frame `complete_backoff_ms` after its last audio chunk (default 4000 ms, far too
             slow for a voice agent: we send 250). Cancel = close the socket (a fresh one is opened at once):
             the only way that guarantees no stale audio of the old answer reaches the next one.

Design decisions measured on the live API (not in the docs):
  * Several plain requests on ONE socket are synthesized strictly in the order sent, each with its own
    `complete`. Context mode (`context_id`) was ~100 ms slower to first audio (250 vs 143 ms), so we do
    not use it.
  * PCM output has no WAV header: the first bytes are raw samples.
  * `cancel_request` stops generation but a frame or two can still arrive after it, and `context_close`
    does not stop audio at all, so cancel() closes the socket instead.

The API key is only ever in the Authorization header. The websockets library logs request headers at
DEBUG, so its traffic goes to a dedicated logger pinned to WARNING.
"""
import asyncio
import base64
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
from app.providers.tts_base import TTSEvent, TTSProvider
from app.observability import get_hub
from app.utils.logging import get_logger, session_id_var

log = get_logger("tts.smallest")

_wire_log = logging.getLogger("tts.smallest.wire")
_wire_log.setLevel(logging.WARNING)

MAX_OUTBOX = 200  # chunks held while (re)connecting; an answer is a handful, so this is a runaway guard


@dataclass
class SmallestConfig:
    api_key: SecretStr = field(repr=False)
    url: str = "wss://api.smallest.ai/waves/v1/tts/live"
    model: str = "lightning_v3.1_pro"
    voice_id: str = "kaustubh"
    sample_rate: int = 24000
    language: str = ""  # "" = omit: Smallest then speaks English + Hindi code-switching
    speed: float = 1.0
    complete_backoff_ms: int = 250  # server default is 4000: that would delay "answer finished" by 4 s
    idle_timeout_s: int = 180  # server-side idle timeout (max 180)
    keepalive_s: float = 30.0
    open_timeout_s: float = 10.0
    first_audio_timeout_s: float = 6.0  # text sent but no audio this long: give up on this answer
    retry_after_s: float = 2.5  # no first audio this long: the socket is probably half-dead, resend once on a fresh one
    done_grace_s: float = 3.0  # after end_of_answer: no frame for this long -> treat the answer as finished
    max_reconnects: int = 5
    reconnect_base_s: float = 0.5
    reconnect_max_s: float = 8.0

    @classmethod
    def from_settings(cls, s: Settings) -> "SmallestConfig":
        return cls(
            api_key=s.smallest_api_key, url=s.smallest_tts_url, model=s.tts_model, voice_id=s.tts_voice_id,
            sample_rate=s.tts_sample_rate, language=s.tts_language, speed=s.tts_speed,
            first_audio_timeout_s=s.tts_first_audio_timeout_s, max_reconnects=s.tts_max_reconnects,
        )

    def full_url(self) -> str:
        return f"{self.url}?{urlencode({'timeout': self.idle_timeout_s})}"


class SmallestTTS(TTSProvider):
    def __init__(self, cfg: SmallestConfig) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._events: asyncio.Queue[TTSEvent] = asyncio.Queue()
        self._overflow = 0
        self._task: asyncio.Task | None = None
        self._ws: ClientConnection | None = None
        self._wake = asyncio.Event()  # set when the outbox has something to send
        self._outbox: deque[str] = deque()
        self._closing = False
        self._dead = False  # gave up for good (bad key / unreachable): later speak() calls are no-ops
        self._closed_emitted = False
        self._deliberate_drop = False  # we closed the socket on purpose (cancel): reconnect without backoff
        self._gen = 0  # bumped by cancel(): frames from an older connection are dropped
        self._session_id = ""
        self._answer_no = 0
        self._reset_answer()

    # ---- public API ----
    async def start(self) -> None:
        self._session_id = session_id_var.get() or "-"
        self._task = asyncio.create_task(self._run(), name="tts-smallest")

    async def speak(self, text: str) -> None:
        if self._ended:  # the previous answer was finished: this text starts a new one
            self._reset_answer()
        if self._dead or self._closing or self._failed or not text.strip():
            return
        if len(self._outbox) >= MAX_OUTBOX:
            log.warning("tts_outbox_full")
            return
        if self._sent == 0:
            self._arm_first_audio_timer()
        self._sent += 1
        self._texts.append(text)
        self._outbox.append(text)
        self._wake.set()

    async def end_of_answer(self) -> None:
        if self._ended:
            return
        self._ended = True
        self._check_done()
        self._arm_done_timer()

    async def cancel(self) -> None:
        in_flight = self._sent > 0 and not self._done
        if in_flight:
            # Only an answer in flight can have stale frames coming. Bumping the generation while the connection is
            # kept would make the reader ignore EVERY later frame from the warm socket: the next answer would be silent.
            self._gen += 1
        self._reset_answer()
        self._outbox.clear()
        self._drop_pending_events()  # audio of the cancelled answer not yet consumed must never reach the next one
        ws, self._ws = self._ws, None
        if ws is not None and in_flight:  # nothing in flight: keep the warm connection
            self._deliberate_drop = True
            asyncio.get_running_loop().create_task(self._abort(ws))
        elif ws is not None:
            self._ws = ws

    def events(self) -> AsyncIterator[TTSEvent]:
        return self._iter_events()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._reset_answer()
        self._wake.set()
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(), 1.0)
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._emit_closed()  # also when the supervisor was cancelled before it ever ran

    # ---- per-answer state ----
    def _reset_answer(self) -> None:
        self._answer_no += 1
        self._sent = 0  # requests queued for this answer
        self._req_no = 0  # numbering of requests actually sent (for request_id)
        self._completes = 0  # `complete` frames received for it
        self._ended = False
        self._done = False
        self._failed = False
        self._got_audio = False
        self._ttfb_seen = 0
        self._retried = False
        self._texts: list[str] = []  # everything queued for this answer (to resend after a stalled connection)
        self._cur_req = ""  # server request_id of the request whose audio is arriving
        self._send_times: deque[float] = deque()
        for timer in (getattr(self, "_first_timer", None), getattr(self, "_done_timer", None)):
            if timer is not None:
                timer.cancel()
        self._first_timer: asyncio.TimerHandle | None = None
        self._done_timer: asyncio.TimerHandle | None = None

    def _drop_pending_events(self) -> None:
        keep = []
        while not self._events.empty():
            ev = self._events.get_nowait()
            if ev.kind in ("error", "closed"):  # not answer-specific
                keep.append(ev)
        for ev in keep:
            self._events.put_nowait(ev)

    EVENTS_MAX = 1000  # audio frames waiting for the session to forward them; ~minutes of speech, only reached if the consumer stalls

    def _emit(self, ev: TTSEvent) -> None:
        if ev.kind == "audio" and self._events.qsize() >= self.EVENTS_MAX:  # done / error / closed are never dropped
            self._overflow += 1
            if self._overflow == 1 or self._overflow % 500 == 0:
                log.warning("tts_events_overflow", extra={"dropped": self._overflow})
            return
        self._events.put_nowait(ev)

    def _emit_closed(self) -> None:
        if not self._closed_emitted:
            self._closed_emitted = True
            self._emit(TTSEvent("closed"))

    def _fail(self, message: str, fatal: bool = False) -> None:
        """This answer cannot be spoken. The session shows the text and keeps going."""
        if fatal:
            self._dead = True
        if self._failed:
            return
        self._failed = True
        self._outbox.clear()
        for timer in (self._first_timer, self._done_timer):
            if timer is not None:
                timer.cancel()
        log.warning("tts_failed", extra={"detail": message, "fatal": fatal})
        self._emit(TTSEvent("error", message=message, fatal=fatal))

    def _check_done(self) -> None:
        if self._ended and not self._done and not self._failed and self._completes >= self._sent and not self._outbox:
            self._done = True
            for timer in (self._first_timer, self._done_timer):
                if timer is not None:
                    timer.cancel()
            self._emit(TTSEvent("done"))

    def _arm_first_audio_timer(self, delay: float | None = None) -> None:
        loop = asyncio.get_running_loop()
        gen = self._gen
        answer = self._answer_no
        if self._first_timer is not None:
            self._first_timer.cancel()

        def fire() -> None:
            if answer != self._answer_no or self._got_audio or self._failed or self._done or self._dead:
                return
            get_hub().provider_event("smallest", "timeout")
            if (not self._retried and self._ws is not None and self._texts
                    and self.cfg.retry_after_s < self.cfg.first_audio_timeout_s):
                # a socket that went quiet (seen after idle periods): resend this answer once on a fresh connection
                self._retried = True
                log.warning("tts_stalled_retry", extra={"chars": sum(map(len, self._texts)), "chunks": len(self._texts)})
                self._outbox.clear()
                self._outbox.extend(self._texts)
                self._sent = len(self._texts)
                self._completes = 0
                self._req_no = 0
                self._send_times.clear()
                self._drop_connection()
                self._arm_first_audio_timer(max(self.cfg.first_audio_timeout_s - self.cfg.retry_after_s, 1.0))
                return
            self._fail(f"no audio from the TTS service within {self.cfg.first_audio_timeout_s:g}s")
            self._drop_connection()  # the socket may be wedged: start over with a fresh one

        first = delay if delay is not None else min(self.cfg.retry_after_s, self.cfg.first_audio_timeout_s)  # retry point, or the final timeout if retry is off
        self._first_timer = loop.call_later(first, fire)

    def _arm_done_timer(self) -> None:
        """After end_of_answer: if the final `complete` never comes, do not hang the conversation."""
        if self._done_timer is not None:
            self._done_timer.cancel()
        gen = self._gen

        def fire() -> None:
            if gen == self._gen and self._ended and not self._done and not self._failed and self._got_audio:
                log.warning("tts_done_timeout", extra={"sent": self._sent, "completes": self._completes})
                self._done = True
                self._emit(TTSEvent("done"))

        self._done_timer = asyncio.get_running_loop().call_later(self.cfg.done_grace_s, fire)

    def _drop_connection(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            self._gen += 1  # the old connection's sender/reader must not touch what comes next
            self._deliberate_drop = True
            asyncio.get_running_loop().create_task(self._abort(ws))

    @staticmethod
    async def _abort(ws: ClientConnection) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), 1.0)

    async def _iter_events(self) -> AsyncIterator[TTSEvent]:
        while True:
            ev = await self._events.get()
            yield ev
            if ev.kind == "closed":
                return

    # ---- connection supervisor ----
    async def _run(self) -> None:
        attempt = 0
        try:
            while not self._closing:
                connected_at = None
                try:
                    t0 = time.monotonic()
                    async with connect(
                        self.cfg.full_url(),
                        additional_headers={"Authorization": f"Bearer {self.cfg.api_key.get_secret_value()}"},
                        open_timeout=self.cfg.open_timeout_s,
                        ping_interval=None,  # we send the API's own {"type":"ping"} instead
                        compression=None,
                        max_size=None,
                        logger=_wire_log,
                    ) as ws:
                        connected_at = time.monotonic()
                        self._ws = ws
                        attempt = 0
                        log.info("tts_connected", extra={"connect_ms": round((connected_at - t0) * 1000)})
                        sender = asyncio.create_task(self._sender(ws, self._gen))
                        keepalive = asyncio.create_task(self._keepalive(ws))
                        conn_gen = self._gen
                        try:
                            async for raw in ws:
                                if conn_gen == self._gen:  # frames of a cancelled answer are dropped
                                    self._handle(raw)
                        finally:
                            for t in (sender, keepalive):
                                t.cancel()
                            for t in (sender, keepalive):
                                with contextlib.suppress(asyncio.CancelledError, Exception):
                                    await t
                    log.info("tts_disconnected", extra={"closing": self._closing, "deliberate": self._deliberate_drop})
                except asyncio.CancelledError:
                    raise
                except InvalidStatus as e:
                    status = e.response.status_code
                    if status in (401, 403):  # wrong/expired key: retrying cannot help
                        self._fail(f"Smallest AI rejected the API key (HTTP {status})", fatal=True)
                        return
                    log.warning("tts_connect_failed", extra={"http_status": status})
                    get_hub().provider_event("smallest", "connect_failure")
                except (OSError, ConnectionClosed, InvalidHandshake, TimeoutError) as e:
                    log.warning("tts_connection_error", extra={"error": type(e).__name__})
                    get_hub().provider_event("smallest", "timeout" if isinstance(e, TimeoutError) else "connect_failure")
                finally:
                    if self._ws is not None and not self._deliberate_drop:
                        # the connection died by itself: an answer in flight is lost
                        if self._sent > 0 and not self._done and not self._failed:
                            self._fail("TTS connection lost")
                    self._ws = None

                if self._closing:
                    return
                if self._deliberate_drop:  # we cancelled on purpose: reconnect right away
                    self._deliberate_drop = False
                    attempt = 0 if connected_at else attempt
                    if connected_at:
                        continue
                attempt += 1
                if attempt > self.cfg.max_reconnects:
                    self._fail("Smallest AI unreachable after retries", fatal=True)
                    return
                delay = min(self.cfg.reconnect_max_s, self.cfg.reconnect_base_s * 2 ** (attempt - 1))
                log.warning("tts_reconnecting", extra={"attempt": attempt, "delay_s": delay})
                get_hub().provider_event("smallest", "reconnect")
                await asyncio.sleep(delay)
        finally:
            self._emit_closed()

    async def _sender(self, ws: ClientConnection, gen: int) -> None:
        """Send queued chunks in order. Chunks queued while disconnected go out on (re)connect."""
        if self._outbox:
            self._wake.set()  # text queued while we were (re)connecting
        while True:
            await self._wake.wait()
            if gen != self._gen:
                return  # this connection was cancelled: its successor sends the new answer's text
            self._wake.clear()
            while self._outbox:
                if gen != self._gen:
                    return
                text = self._outbox.popleft()
                payload = self._payload(text)
                try:
                    await ws.send(json.dumps(payload))
                except ConnectionClosed:
                    return  # the supervisor handles the lost connection
                self._send_times.append(time.monotonic())
                log.info("tts_request_sent", extra={"request_id": payload["request_id"], "chars": len(text)})

    async def _keepalive(self, ws: ClientConnection) -> None:
        while True:
            await asyncio.sleep(self.cfg.keepalive_s)
            with contextlib.suppress(ConnectionClosed):
                await ws.send('{"type": "ping"}')

    def _payload(self, text: str) -> dict:
        n = self._answer_no
        payload = {
            "text": text,
            "voice_id": self.cfg.voice_id,
            "model": self.cfg.model,
            "sample_rate": self.cfg.sample_rate,
            "complete_backoff_ms": self.cfg.complete_backoff_ms,
            "session_id": self._session_id,
            "request_id": f"{self._session_id}.{n}.{self._req_no}",
        }
        self._req_no += 1
        if self.cfg.language:
            payload["language"] = self.cfg.language
        if self.cfg.speed != 1.0:
            payload["speed"] = self.cfg.speed
        return payload

    # ---- incoming frames ----
    def _handle(self, raw: str | bytes) -> None:
        try:
            frame = json.loads(raw)
            status = frame.get("status")
            if self._ended and status in ("chunk", "complete", "word_timestamp"):
                self._arm_done_timer()  # still receiving audio: the answer is not stuck (pongs do not count)
            if status == "chunk":
                audio = base64.b64decode(frame["data"]["audio"])
                rid = frame.get("request_id", "")
                if rid and rid != self._cur_req:  # the next request's audio starts
                    self._cur_req = rid
                    if self._send_times:
                        ttfb = (time.monotonic() - self._send_times.popleft()) * 1000
                        self._ttfb_seen += 1
                        # request #1 of an answer measures the service; #2, #3... also wait for the earlier requests'
                        # audio (the service renders one request at a time per connection)
                        log.info("tts_ttfb", extra={"ttfb_ms": round(ttfb), "request_no": self._ttfb_seen, "server_request_id": rid,
                                                    "server_session_id": frame.get("session_id", "")})
                if audio and not self._failed:
                    if not self._got_audio:
                        self._got_audio = True
                        if self._first_timer is not None:
                            self._first_timer.cancel()
                    self._emit(TTSEvent("audio", audio=audio))
            elif status == "complete":
                self._completes += 1
                self._check_done()
            elif status == "error" or "status_code" in frame:
                detail = frame.get("message") or f"status_code {frame.get('status_code')}"
                codes = [e.get("code") for e in frame.get("errors", []) if isinstance(e, dict)]
                self._fail(f"{detail}{' ' + str(codes) if codes else ''}")
            # "pong", "word_timestamp": nothing to do
        except (ValueError, KeyError, TypeError, AttributeError):
            log.warning("tts_bad_frame")
