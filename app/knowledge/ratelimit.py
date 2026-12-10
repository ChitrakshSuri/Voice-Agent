"""Per-client sliding-window rate limiter for the anonymous knowledge API. In-memory (one process); memory is bounded."""
import time
from collections import OrderedDict, deque

MAX_KEYS = 10_000


class RateLimiter:
    def __init__(self, clock=time.monotonic) -> None:
        self._hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._clock = clock

    def check(self, client: str, bucket: str, limit: int, window_s: float = 60.0) -> float:
        """0.0 when allowed (and counted); otherwise the seconds until the client may retry."""
        now, key = self._clock(), (client, bucket)
        q = self._hits.pop(key, None) or deque()
        while q and now - q[0] >= window_s:
            q.popleft()
        retry = 0.0
        if len(q) >= limit:
            retry = window_s - (now - q[0])
        else:
            q.append(now)
        self._hits[key] = q  # most recently used last
        while len(self._hits) > MAX_KEYS:
            self._hits.popitem(last=False)
        return retry


def client_ip(request, trust_proxy: bool) -> str:
    if trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
