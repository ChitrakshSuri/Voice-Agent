"""A tiny Prometheus registry (text exposition format 0.0.4): counters, gauges, histograms.

Written in-house to avoid a new dependency; it is single-threaded by design (everything runs on the event loop).
Cardinality guard: every labelled metric declares the ALLOWED values of each label. An unknown value is
recorded as "other", so a bug (or an attacker) can never create unbounded series. Never label by session,
turn or generation id.
"""
import math
from typing import Iterable

LATENCY_BUCKETS_S = (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def _fmt(v: float) -> str:
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    return repr(float(v)) if v != int(v) else str(int(v))


class _Metric:
    kind = ""

    def __init__(self, name: str, help_: str, labels: dict[str, Iterable[str]] | None = None) -> None:
        self.name, self.help = name, help_
        self.allowed = {k: frozenset(v) for k, v in (labels or {}).items()}
        self.labelnames = tuple(self.allowed)

    def _key(self, labels: dict[str, str]) -> tuple[str, ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"{self.name}: labels must be exactly {self.labelnames}")
        return tuple(labels[n] if labels[n] in self.allowed[n] else "other" for n in self.labelnames)

    def _lbl(self, key: tuple[str, ...], extra: str = "") -> str:
        parts = [f'{n}="{v}"' for n, v in zip(self.labelnames, key)] + ([extra] if extra else [])
        return "{" + ",".join(parts) + "}" if parts else ""

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, name, help_, labels=None):
        super().__init__(name, help_, labels)
        self.values: dict[tuple[str, ...], float] = {}
        if not self.labelnames:
            self.values[()] = 0.0

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        k = self._key(labels)
        self.values[k] = self.values.get(k, 0.0) + amount

    def get(self, **labels: str) -> float:
        return self.values.get(self._key(labels), 0.0)

    def render(self) -> list[str]:
        return self.header() + [f"{self.name}{self._lbl(k)} {_fmt(v)}" for k, v in sorted(self.values.items())]


class Gauge(_Metric):
    kind = "gauge"

    def __init__(self, name, help_, labels=None):
        super().__init__(name, help_, labels)
        self.values: dict[tuple[str, ...], float] = {}
        if not self.labelnames:
            self.values[()] = 0.0

    def set(self, value: float, **labels: str) -> None:
        self.values[self._key(labels)] = float(value)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        k = self._key(labels)
        self.values[k] = self.values.get(k, 0.0) + amount

    def get(self, **labels: str) -> float:
        return self.values.get(self._key(labels), 0.0)

    def render(self) -> list[str]:
        return self.header() + [f"{self.name}{self._lbl(k)} {_fmt(v)}" for k, v in sorted(self.values.items())]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name, help_, labels=None, buckets: Iterable[float] = LATENCY_BUCKETS_S):
        super().__init__(name, help_, labels)
        self.buckets = tuple(sorted(buckets))
        self.data: dict[tuple[str, ...], list] = {}  # key -> [bucket counts..., +Inf count, sum]

    def observe(self, value: float, **labels: str) -> None:
        if value is None or value != value or value < 0:  # NaN / negative / missing: not a latency
            return
        k = self._key(labels)
        row = self.data.get(k)
        if row is None:
            row = self.data[k] = [0] * (len(self.buckets) + 1) + [0.0]
        for i, b in enumerate(self.buckets):
            if value <= b:
                row[i] += 1
        row[len(self.buckets)] += 1  # +Inf (also the total count)
        row[-1] += value

    def count(self, **labels: str) -> int:
        row = self.data.get(self._key(labels))
        return int(row[len(self.buckets)]) if row else 0

    def render(self) -> list[str]:
        out = self.header()
        for k, row in sorted(self.data.items()):
            for i, b in enumerate(self.buckets):
                le = 'le="' + _fmt(b) + '"'
                out.append(f"{self.name}_bucket{self._lbl(k, le)} {int(row[i])}")
            inf = 'le="+Inf"'
            out.append(f"{self.name}_bucket{self._lbl(k, inf)} {int(row[len(self.buckets)])}")
            out.append(f"{self.name}_sum{self._lbl(k)} {_fmt(row[-1])}")
            out.append(f"{self.name}_count{self._lbl(k)} {int(row[len(self.buckets)])}")
        return out


class Registry:
    def __init__(self) -> None:
        self.metrics: list[_Metric] = []

    def add(self, m):
        self.metrics.append(m)
        return m

    def render(self) -> str:
        lines: list[str] = []
        for m in self.metrics:
            lines += m.render()
        return "\n".join(lines) + "\n"
