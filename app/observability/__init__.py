"""Observability: per-turn latency metrics, Prometheus exposition, SQLite persistence, task/queue instrumentation."""
from app.observability.metrics import MetricsHub, TurnMetrics
from app.observability.session_metrics import SessionMetrics

_hub: MetricsHub | None = None


def set_hub(hub: MetricsHub) -> None:
    global _hub
    _hub = hub


def get_hub() -> MetricsHub:
    """The process-wide hub (created lazily so providers and tests can always call it)."""
    global _hub
    if _hub is None:
        _hub = MetricsHub()
    return _hub


__all__ = ["MetricsHub", "TurnMetrics", "SessionMetrics", "get_hub", "set_hub"]
