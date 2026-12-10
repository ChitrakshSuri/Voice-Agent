"""A tiny fake Smallest AI TTS WebSocket server for tests: no network, no API key.

Behaves like the measured real API: requests on one connection are answered strictly in order; each
request gets `chunks` audio frames (base64 PCM) and then its own `complete` frame. The PCM payload of every
chunk is the request text (padded to even length), so a test can tell WHICH text produced which audio.
"""
import asyncio
import base64
import json
from contextlib import asynccontextmanager
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


def pcm_of(text: str) -> bytes:
    b = text.encode()
    return b if len(b) % 2 == 0 else b + b" "


class FakeSmallest:
    def __init__(self, chunks=3, chunk_gap=0.0, first_delay=0.0, complete_delay=0.02, stall=False,
                 error_on=None, drop_on_request=None, reject_status=None, reject_first=0, send_complete=True, stall_first_conn_only=False):
        self.chunks, self.chunk_gap, self.first_delay, self.complete_delay = chunks, chunk_gap, first_delay, complete_delay
        self.stall = stall  # accept requests but never answer (no audio, no complete)
        self.error_on = error_on  # text substring that triggers an error frame instead of audio
        self.drop_on_request = drop_on_request  # kill the connection when its Nth request arrives (1-based)
        self.reject_status = reject_status
        self.reject_first = reject_first  # reject only the first N handshakes
        self.send_complete = send_complete
        self.stall_first_conn_only = stall_first_conn_only  # first connection goes quiet, later ones are fine
        self.attempts = 0
        self.conns: list[list[dict]] = []  # per connection: parsed request messages
        self.pings = 0
        self.headers: list[dict] = []
        self.paths: list[str] = []
        self.port = 0

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/waves/v1/tts/live"

    def requests(self) -> list[dict]:
        return [r for c in self.conns for r in c]

    async def _process_request(self, connection, request):
        self.attempts += 1
        if self.reject_status and (not self.reject_first or self.attempts <= self.reject_first):
            return connection.respond(HTTPStatus(self.reject_status), "rejected\n")
        return None

    async def _handler(self, ws):
        reqs: list[dict] = []
        self.conns.append(reqs)
        self.headers.append({k.lower(): v for k, v in ws.request.headers.raw_items()})
        self.paths.append(ws.request.path)
        n = 0
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "ping":
                    self.pings += 1
                    await ws.send(json.dumps({"type": "pong"}))
                    continue
                reqs.append(msg)
                n += 1
                if self.drop_on_request == n and len(self.conns) == 1:  # only the first connection misbehaves
                    await ws.close(code=1011)
                    return
                if self.stall or (self.stall_first_conn_only and len(self.conns) == 1):
                    continue
                rid = f"srv-{len(self.conns)}-{n}"
                if self.error_on and self.error_on in msg["text"]:
                    await ws.send(json.dumps({"request_id": rid, "status": "error", "message": "Invalid input data",
                                              "errors": [{"code": "custom", "path": ["voice_id"]}]}))
                    continue
                await asyncio.sleep(self.first_delay)
                for _ in range(self.chunks):
                    audio = base64.b64encode(pcm_of(msg["text"])).decode()
                    await ws.send(json.dumps({"session_id": "s", "request_id": rid, "status": "chunk",
                                              "data": {"audio": audio}}))
                    if self.chunk_gap:
                        await asyncio.sleep(self.chunk_gap)
                if self.send_complete:
                    await asyncio.sleep(self.complete_delay)
                    await ws.send(json.dumps({"session_id": "s", "request_id": rid, "status": "complete"}))
        except ConnectionClosed:
            pass

    @asynccontextmanager
    async def running(self):
        async with serve(self._handler, "127.0.0.1", 0, process_request=self._process_request) as server:
            self.port = server.sockets[0].getsockname()[1]
            yield self
