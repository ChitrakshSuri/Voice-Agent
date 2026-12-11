"""Per-client daily quotas and a global daily cost budget for the PUBLIC assistant. Everything here runs on the server: the browser only shows
what the server says. In memory and per process (a restart resets the day's counters, so also set a spend limit with the model provider).

Costs are ESTIMATES charged when a request is accepted (configurable per mode); they are a guard rail, not an invoice.
The day is the UTC day. The admin token is exempt (decided by the caller)."""
import time
from collections import OrderedDict
from dataclasses import dataclass

MAX_KEYS = 20_000


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""  # "client_quota" | "global_budget" | ""
    retry_after_s: int = 0
    message: str = ""


class UsageBudget:
    def __init__(self, settings, clock=time.time) -> None:
        self.s, self._clock = settings, clock
        self._day = self._today()
        self._counts: OrderedDict[tuple[str, str], int] = OrderedDict()
        self.spent_usd = 0.0

    def _today(self) -> int:
        return int(self._clock() // 86400)

    def _roll(self) -> None:
        if self._today() != self._day:
            self._day, self.spent_usd = self._today(), 0.0
            self._counts.clear()

    def _until_midnight(self) -> int:
        return int(86400 - (self._clock() % 86400)) + 1

    def _limit(self, kind: str) -> int:
        s = self.s
        return {"quick": s.quota_ask_quick_per_day, "balanced": s.quota_ask_balanced_per_day, "deep": s.quota_ask_deep_per_day,
                "voice": s.quota_voice_sessions_per_day}[kind]

    def _cost(self, kind: str) -> float:
        s = self.s
        return {"quick": s.budget_cost_quick_usd, "balanced": s.budget_cost_balanced_usd, "deep": s.budget_cost_deep_usd,
                "voice": s.budget_cost_voice_session_usd}[kind]

    def charge(self, client: str, kind: str) -> Decision:
        """Check and, when allowed, count one request of `kind` (quick|balanced|deep|voice) for `client`."""
        if not self.s.budget_enabled:
            return Decision(True)
        self._roll()
        limit, cost = self._limit(kind), self._cost(kind)
        key = (client, kind)
        used = self._counts.pop(key, 0)
        if limit > 0 and used >= limit:
            self._counts[key] = used
            label = "voice calls" if kind == "voice" else f"{kind.capitalize()}-mode answers"
            return Decision(False, "client_quota", self._until_midnight(),
                            f"You have reached today's limit of {limit} {label}. It resets at 00:00 UTC.")
        cap = self.s.budget_global_daily_usd
        if cap > 0 and self.spent_usd + cost > cap:
            self._counts[key] = used
            return Decision(False, "global_budget", self._until_midnight(),
                            "The assistant has reached its usage limit for today. Please try again tomorrow, or contact him directly.")
        self._counts[key] = used + 1
        self.spent_usd += cost
        while len(self._counts) > MAX_KEYS:
            self._counts.popitem(last=False)
        return Decision(True)

    def snapshot(self) -> dict:
        self._roll()
        return {"spent_usd_estimate": round(self.spent_usd, 4), "budget_usd": self.s.budget_global_daily_usd, "clients_tracked": len(self._counts)}


class ConcurrencyCap:
    """At most N simultaneous sessions per client (voice WebSockets)."""

    def __init__(self) -> None:
        self._active: dict[str, int] = {}

    def acquire(self, client: str, limit: int) -> bool:
        if limit > 0 and self._active.get(client, 0) >= limit:
            return False
        self._active[client] = self._active.get(client, 0) + 1
        return True

    def release(self, client: str) -> None:
        n = self._active.get(client, 0) - 1
        if n > 0:
            self._active[client] = n
        else:
            self._active.pop(client, None)
