"""A tiny fake Deepgram live server for tests: no network, no API key."""
import asyncio
import json
from contextlib import asynccontextmanager
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


def results(text, is_final=False, speech_final=False, from_finalize=False, start=0.0, duration=1.0):
    return json.dumps({
        "type": "Results", "is_final": is_final, "speech_final": speech_final,
        "from_finalize": from_finalize, "start": start, "duration": duration,
        "channel": {"alternatives": [{"transcript": text, "confidence": 0.98}]},
    })


class Conn:
    def __init__(self, ws):
        self.ws = ws
        self.audio = []  # binary frames in arrival order
        self.text = []  # JSON control messages (parsed)


class FakeDeepgram:
    def __init__(self, on_connect=None, drop_after_first_audio=False, reject_status=None):
        self.conns: list[Conn] = []
        self.attempts = 0  # including rejected handshakes
        self.headers: list[dict] = []
        self.paths: list[str] = []
        self.on_connect = on_connect  # async fn(ws) run right after a connection opens
        self.drop_after_first_audio = drop_after_first_audio  # kill the 1st connection after 1 frame
        self.reject_status = reject_status
        self.port = 0

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/listen"

    def all_audio(self) -> bytes:
        return b"".join(b"".join(c.audio) for c in self.conns)

    def control_types(self) -> list[str]:
        return [m["type"] for c in self.conns for m in c.text]

    async def _process_request(self, connection, request):
        self.attempts += 1
        if self.reject_status:
            return connection.respond(HTTPStatus(self.reject_status), "rejected\n")
        return None

    async def _handler(self, ws):
        conn = Conn(ws)
        self.conns.append(conn)
        self.headers.append({k.lower(): v for k, v in ws.request.headers.raw_items()})
        self.paths.append(ws.request.path)
        try:
            if self.on_connect:
                await self.on_connect(ws)
            async for msg in ws:
                if isinstance(msg, bytes):
                    conn.audio.append(msg)
                    if self.drop_after_first_audio and len(self.conns) == 1 and len(conn.audio) == 1:
                        await ws.close(code=1011)  # abrupt server-side drop
                        return
                else:
                    obj = json.loads(msg)
                    conn.text.append(obj)
                    if obj["type"] == "Finalize":
                        await ws.send(results("flushed words", is_final=True, from_finalize=True))
                    elif obj["type"] == "CloseStream":
                        await ws.send(json.dumps({"type": "Metadata", "request_id": "x"}))
                        await ws.close()
                        return
        except ConnectionClosed:
            pass

    @asynccontextmanager
    async def running(self):
        async with serve(self._handler, "127.0.0.1", 0, process_request=self._process_request) as server:
            self.port = server.sockets[0].getsockname()[1]
            yield self


async def wait_for(predicate, timeout=5.0, interval=0.01):
    """Poll until predicate() is truthy or fail with a clear message."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(interval)
