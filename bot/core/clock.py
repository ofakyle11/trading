"""Clock abstraction. No agent may call time.time / asyncio.sleep directly.

``LiveClock`` uses wall time and perf_counter. ``ReplayClock`` keeps virtual
time: sleepers are released in deadline order when the replay driver advances.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from typing import Callable, Protocol


class Clock(Protocol):
    def now_ms(self) -> int: ...
    def mono_ns(self) -> int: ...
    async def sleep(self, seconds: float) -> None: ...


_OFFSET_NS = 0          # true time minus this PC's clock, measured by sync_offset()


def wall_ns() -> int:
    """Wall time corrected for the measured error of the local clock."""
    return time.time_ns() + _OFFSET_NS


def offset_ms() -> float:
    return _OFFSET_NS / 1e6


async def sync_offset(url: str = "https://fapi.binance.com/fapi/v1/time", samples: int = 5) -> float | None:
    """Measure the local clock error against an exchange time server (best of
    ``samples`` round trips). Returns the offset in ms, or None if unreachable."""
    global _OFFSET_NS
    import httpx
    best = None
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            for _ in range(samples):
                t0 = time.time_ns()
                r = await c.get(url)
                t1 = time.time_ns()
                srv = int(r.json()["serverTime"]) * 1_000_000
                rtt = t1 - t0
                if best is None or rtt < best[0]:
                    best = (rtt, srv - (t0 + t1) // 2)
                await asyncio.sleep(0.2)
    except Exception:
        if best is None:
            return None
    if best[0] > 1_000_000_000:      # round trip over 1 s: too noisy to trust
        return None
    _OFFSET_NS = best[1]
    return best[1] / 1e6


class LiveClock:
    def now_ms(self) -> int:
        return wall_ns() // 1_000_000

    def mono_ns(self) -> int:
        return time.perf_counter_ns()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


class ReplayClock:
    def __init__(self, start_ms: int = 0):
        self._now = start_ms
        self._heap: list[tuple[int, int, asyncio.Future]] = []
        self._ctr = itertools.count()

    def now_ms(self) -> int:
        return self._now

    def mono_ns(self) -> int:
        return self._now * 1_000_000

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (self._now + int(seconds * 1000), next(self._ctr), fut))
        await fut

    def advance_to(self, wall_ms: int) -> None:
        if wall_ms < self._now:
            raise ValueError("ReplayClock cannot move backwards")
        while self._heap and self._heap[0][0] <= wall_ms:
            due, _, fut = heapq.heappop(self._heap)
            self._now = max(self._now, due)
            if not fut.done():
                fut.set_result(None)
        self._now = wall_ms

    def next_deadline(self) -> int | None:
        return self._heap[0][0] if self._heap else None

    async def run_until_idle(self, rounds: int = 20) -> None:
        for _ in range(rounds):
            await asyncio.sleep(0)


class ExchTime:
    """Estimate of exchange time: high-water mark of exchange timestamps seen,
    never behind local wall time minus configured skew."""

    def __init__(self, clock: Clock, skew_ms: int = 0):
        self.clock = clock
        self.skew_ms = skew_ms
        self.hwm = 0

    def observe(self, exch_ts: int) -> None:
        if exch_ts > self.hwm:
            self.hwm = exch_ts

    def now(self) -> int:
        return max(self.hwm, self.clock.now_ms() - self.skew_ms)


def every(clock: Clock, interval_s: float, fn: Callable[[], None]) -> Callable[[], "asyncio.Task"]:
    async def loop() -> None:
        while True:
            await clock.sleep(interval_s)
            fn()
    return lambda: asyncio.create_task(loop())
