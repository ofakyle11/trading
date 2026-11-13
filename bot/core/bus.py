"""In-memory pub/sub bus.

``publish`` is synchronous, never awaits and never runs subscriber code. Each
subscription owns its buffer:

* ``QUEUE``  - FIFO in global publish order across every topic it matches.
* ``LATEST`` - one slot per topic (last writer wins); subscribing LATEST to
  ``md.book.*`` therefore coalesces per coin for free.

Overflow policy per subscription: DROP_OLDEST (sets a gap flag), DROP_NEWEST,
or HALT (enqueue anyway and raise an incident; the Supervisor flattens).
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterable, Sequence


class Mode(Enum):
    QUEUE = "queue"
    LATEST = "latest"


class Overflow(Enum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    HALT = "halt"


@dataclass(slots=True, frozen=True)
class Envelope:
    topic: str
    msg: Any
    seq: int
    pub_ns: int


def _matches(pattern: str, topic: str) -> bool:
    if pattern.endswith(".*"):
        return topic.startswith(pattern[:-1])
    if pattern == "*":
        return True
    return pattern == topic


class Subscription:
    def __init__(self, bus: "Bus", patterns: tuple[str, ...], name: str, mode: Mode,
                 maxsize: int, overflow: Overflow, critical: bool):
        self.bus = bus
        self.patterns = patterns
        self.name = name
        self.mode = mode
        self.maxsize = maxsize
        self.overflow = overflow
        self.critical = critical
        self._q: deque[Envelope] = deque()
        self._latest: dict[str, Envelope] = {}
        self._event = asyncio.Event()
        self.delivered = 0
        self.dropped = 0
        self.hwm = 0
        self.gap = False
        self.closed = False

    # -- producer side (called by Bus.publish) --
    def _push(self, env: Envelope) -> None:
        if self.mode is Mode.LATEST:
            # re-insert to keep first-dirtied order stable only for new keys
            self._latest[env.topic] = env
            depth = len(self._latest)
        else:
            if len(self._q) >= self.maxsize:
                if self.overflow is Overflow.DROP_OLDEST:
                    self._q.popleft()
                    self.dropped += 1
                    self.gap = True
                elif self.overflow is Overflow.DROP_NEWEST:
                    self.dropped += 1
                    self.gap = True
                    return
                else:  # HALT: keep it, but tell the world
                    self.bus._overflow_incident(self)
            self._q.append(env)
            depth = len(self._q)
        if depth > self.hwm:
            self.hwm = depth
        self._event.set()

    # -- consumer side --
    @property
    def depth(self) -> int:
        return len(self._latest) if self.mode is Mode.LATEST else len(self._q)

    def head_lag_ms(self) -> float:
        if self.mode is Mode.LATEST:
            if not self._latest:
                return 0.0
            first = next(iter(self._latest.values()))
        else:
            if not self._q:
                return 0.0
            first = self._q[0]
        return (time.perf_counter_ns() - first.pub_ns) / 1e6

    def drain_nowait(self, max_n: int = 1_000_000) -> list[Envelope]:
        if self.mode is Mode.LATEST:
            out = list(self._latest.values())[:max_n]
            if len(out) == len(self._latest):
                self._latest.clear()
            else:
                for e in out:
                    self._latest.pop(e.topic, None)
        else:
            n = min(max_n, len(self._q))
            out = [self._q.popleft() for _ in range(n)]
        if not self.depth:
            self._event.clear()
        self.delivered += len(out)
        return out

    async def get_batch(self, max_n: int = 512, max_wait_ms: float | None = None) -> list[Envelope]:
        while not self.depth:
            self._event.clear()
            if max_wait_ms is None:
                await self._event.wait()
            else:
                try:
                    await asyncio.wait_for(self._event.wait(), max_wait_ms / 1000.0)
                except asyncio.TimeoutError:
                    return []
        return self.drain_nowait(max_n)

    async def get(self) -> Envelope:
        return (await self.get_batch(1))[0]

    def ack_gap(self) -> None:
        self.gap = False

    def stats(self) -> dict[str, Any]:
        return {"name": self.name, "depth": self.depth, "hwm": self.hwm,
                "delivered": self.delivered, "dropped": self.dropped,
                "head_lag_ms": round(self.head_lag_ms(), 2), "critical": self.critical}


class Bus:
    def __init__(self, retained: Iterable[str] = ()):
        self._subs: list[Subscription] = []
        self._route: dict[str, tuple[Subscription, ...]] = {}
        self._retained_patterns = tuple(retained)
        self._last: dict[str, Any] = {}
        self._seq = 0
        self.on_incident: Callable[[str, dict], None] | None = None
        self._incident_reported: set[str] = set()
        self.published = 0

    def subscribe(self, patterns: str | Sequence[str], *, name: str, mode: Mode = Mode.QUEUE,
                  maxsize: int = 4096, overflow: Overflow = Overflow.DROP_OLDEST,
                  critical: bool = False) -> Subscription:
        pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        sub = Subscription(self, pats, name, mode, maxsize, overflow, critical)
        self._subs.append(sub)
        self._route.clear()
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        sub.closed = True
        if sub in self._subs:
            self._subs.remove(sub)
        self._route.clear()

    def publish(self, topic: str, msg: Any) -> int:
        self._seq += 1
        self.published += 1
        env = Envelope(topic, msg, self._seq, time.perf_counter_ns())
        targets = self._route.get(topic)
        if targets is None:
            targets = tuple(s for s in self._subs if any(_matches(p, topic) for p in s.patterns))
            self._route[topic] = targets
        if self._retained_patterns and any(_matches(p, topic) for p in self._retained_patterns):
            self._last[topic] = msg
        for s in targets:
            s._push(env)
        return len(targets)

    def last(self, topic: str, default: Any = None) -> Any:
        return self._last.get(topic, default)

    def last_matching(self, pattern: str) -> dict[str, Any]:
        return {t: m for t, m in self._last.items() if _matches(pattern, t)}

    def critical_backlog(self) -> int:
        return sum(s.depth for s in self._subs if s.critical)

    def stats(self) -> list[dict[str, Any]]:
        return [s.stats() for s in self._subs]

    def _overflow_incident(self, sub: Subscription) -> None:
        key = sub.name
        if key in self._incident_reported:
            return
        self._incident_reported.add(key)
        if self.on_incident:
            self.on_incident("BUS_OVERFLOW", {"subscription": sub.name, "depth": sub.depth})
