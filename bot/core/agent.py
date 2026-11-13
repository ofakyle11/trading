"""BaseAgent: lifecycle, heartbeat, error budget, metrics."""
from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, ClassVar

from .bus import Bus
from .clock import Clock
from .config import Cfg
from .models import Health


class AgentState(Enum):
    INIT = "INIT"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"
    DISABLED = "DISABLED"


class AgentFailed(Exception):
    pass


@dataclass
class AgentContext:
    bus: Bus
    clock: Clock
    cfg: Cfg
    market: Any            # MarketStore
    run_id: str = "dev"
    session: int = 1
    services: dict = field(default_factory=dict)   # broker, recorder, ... by name


class BaseAgent:
    name: ClassVar[str] = "agent"
    critical: ClassVar[bool] = False
    heartbeat_s: ClassVar[float] = 5.0
    start_timeout_s: ClassVar[float] = 30.0
    error_budget: ClassVar[int] = 10

    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.bus = ctx.bus
        self.clock = ctx.clock
        self.cfg = ctx.cfg
        self.log = logging.getLogger(f"bot.{self.name}")
        self.state = AgentState.INIT
        self._tasks: list[asyncio.Task] = []
        self._last_beat_ns = time.perf_counter_ns()
        self._errors: deque[float] = deque()
        self._last_err_log: dict[str, float] = {}
        self.msgs_in = 0
        self.msgs_out = 0
        self.errors = 0
        self.restarts = 0
        self._lat: deque[float] = deque(maxlen=512)
        self.gauges: dict[str, float] = {}

    # ---------------------------------------------------------- overridables
    async def on_start(self) -> None:
        pass

    async def run(self) -> None:
        """Main loop. Timer-only agents may leave this empty."""
        return None

    async def on_stop(self) -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {}

    # ---------------------------------------------------------- framework
    async def start(self) -> None:
        self.state = AgentState.STARTING
        try:
            await asyncio.wait_for(self.on_start(), self.start_timeout_s)
        except Exception as e:
            self.state = AgentState.FAILED
            self.log.error("start failed: %s", e, exc_info=True)
            raise
        self.state = AgentState.RUNNING
        self.beat()
        self.spawn(self._run_wrapper(), "run")
        self.spawn(self._heartbeat(), "heartbeat")

    async def stop(self) -> None:
        if self.state in (AgentState.STOPPED, AgentState.STOPPING):
            return
        self.state = AgentState.STOPPING
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        try:
            await asyncio.wait_for(self.on_stop(), 10)
        except Exception as e:  # pragma: no cover - best effort
            self.log.warning("on_stop error: %s", e)
        self.state = AgentState.STOPPED

    def spawn(self, coro: Awaitable, name: str) -> asyncio.Task:
        t = asyncio.create_task(coro, name=f"{self.name}:{name}")
        self._tasks.append(t)
        return t

    def every(self, interval_s: float, fn: Callable[[], Any], name: str = "timer",
              initial_delay_s: float | None = None) -> asyncio.Task:
        async def loop() -> None:
            await self.clock.sleep(interval_s if initial_delay_s is None else initial_delay_s)
            while True:
                t0 = time.perf_counter_ns()
                try:
                    r = fn()
                    if asyncio.iscoroutine(r):
                        await r
                    self.beat()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self.record_error(e, f"timer:{name}")
                self._lat.append((time.perf_counter_ns() - t0) / 1e6)
                await self.clock.sleep(interval_s)
        return self.spawn(loop(), name)

    def beat(self) -> None:
        self._last_beat_ns = time.perf_counter_ns()

    def publish(self, topic: str, msg: Any) -> None:
        self.msgs_out += 1
        self.bus.publish(topic, msg)

    def record_error(self, e: BaseException, where: str = "") -> None:
        self.errors += 1
        now = time.monotonic()
        self._errors.append(now)
        while self._errors and now - self._errors[0] > 60:
            self._errors.popleft()
        key = f"{where}:{type(e).__name__}"
        if now - self._last_err_log.get(key, 0) > 10:
            self._last_err_log[key] = now
            self.log.error("%s error in %s: %s\n%s", self.name, where, e,
                           "".join(traceback.format_exception(e))[-2000:])
        if len(self._errors) >= self.error_budget:
            self.state = AgentState.FAILED
            raise AgentFailed(f"{self.name}: {len(self._errors)} errors in 60 s")

    def timed(self, t0_ns: int) -> None:
        self._lat.append((time.perf_counter_ns() - t0_ns) / 1e6)

    async def _run_wrapper(self) -> None:
        try:
            await self.run()
        except asyncio.CancelledError:
            raise
        except AgentFailed:
            self.state = AgentState.FAILED
        except Exception as e:
            self.state = AgentState.FAILED
            self.log.error("%s run() crashed: %s", self.name, e, exc_info=True)

    def p99(self) -> float:
        if not self._lat:
            return 0.0
        s = sorted(self._lat)
        return s[min(len(s) - 1, int(0.99 * len(s)))]

    def health(self) -> Health:
        return Health(
            ts=self.clock.now_ms(), agent=self.name, state=self.state.value, critical=self.critical,
            progress_age_ms=int((time.perf_counter_ns() - self._last_beat_ns) / 1e6),
            msgs_in=self.msgs_in, msgs_out=self.msgs_out, errors=self.errors, restarts=self.restarts,
            handler_p99_ms=round(self.p99(), 3), detail={**self.gauges, **self.status()})

    async def _heartbeat(self) -> None:
        while True:
            await self.clock.sleep(self.heartbeat_s)
            try:
                self.bus.publish("health", self.health())
            except Exception as e:  # pragma: no cover
                self.log.warning("heartbeat failed: %s", e)


class LoopAgent(BaseAgent):
    """Agent that consumes one subscription in batches and calls handle()."""

    batch_max: ClassVar[int] = 512

    def subscriptions(self):  # -> Subscription
        raise NotImplementedError

    def handle(self, topic: str, msg: Any) -> None:
        raise NotImplementedError

    async def run(self) -> None:
        sub = self.subscriptions()
        while True:
            batch = await sub.get_batch(self.batch_max, max_wait_ms=1000)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                t0 = time.perf_counter_ns()
                try:
                    self.handle(env.topic, env.msg)
                except AgentFailed:
                    raise
                except Exception as e:
                    self.record_error(e, f"handle:{env.topic}")
                self._lat.append((time.perf_counter_ns() - t0) / 1e6)
            if len(batch) >= 64:
                await asyncio.sleep(0)
