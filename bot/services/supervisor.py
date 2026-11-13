"""Supervisor: liveness, restarts, flatten-all, loop-block watchdog, shutdown."""
from __future__ import annotations

import asyncio
import faulthandler
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

from ..core.agent import AgentState, BaseAgent
from ..core.bus import Overflow
from ..core.models import ControlMsg, OrderRequest


class Watchdog(threading.Thread):
    """Detects a blocked event loop from outside it."""

    def __init__(self, stamp_ref: list[float], dump_dir: Path, dump_s: float, exit_s: float, heartbeat_file: Path):
        super().__init__(name="watchdog", daemon=True)
        self.stamp = stamp_ref
        self.dump_dir = dump_dir
        self.dump_s = dump_s
        self.exit_s = exit_s
        self.hb = heartbeat_file
        self.dumped = False
        self.stop_evt = threading.Event()

    def run(self) -> None:
        last_hb = 0.0
        while not self.stop_evt.wait(1.0):
            blocked = time.monotonic() - self.stamp[0]
            if blocked < 5 and time.time() - last_hb > 10:
                try:
                    self.hb.write_text(str(int(time.time())))
                    last_hb = time.time()
                except OSError:
                    pass
            if blocked > self.dump_s and not self.dumped:
                self.dumped = True
                try:
                    with open(self.dump_dir / f"stall-{int(time.time())}.txt", "w") as f:
                        faulthandler.dump_traceback(file=f, all_threads=True)
                except OSError:
                    pass
            if blocked < self.dump_s:
                self.dumped = False
            if blocked > self.exit_s:
                os._exit(3)


class Supervisor(BaseAgent):
    name = "Supervisor"
    critical = True

    def __init__(self, ctx, agents: dict[str, BaseAgent], factories: dict[str, Callable[[], BaseAgent]],
                 run_dir: Path, shutdown_event: asyncio.Event):
        super().__init__(ctx)
        self.c = self.cfg.supervisor
        self.agents = agents
        self.factories = factories
        self.run_dir = run_dir
        self.shutdown_event = shutdown_event
        self.last_health: dict[str, float] = {}
        self.restarts: dict[str, deque] = defaultdict(deque)
        self.disabled: set[str] = set()
        self.flatten_lock = asyncio.Lock()
        self.stamp = [time.monotonic()]
        self.exit_code = 0
        self.incidents = 0
        self.watchdog = Watchdog(self.stamp, run_dir, self.c.loop_block_dump_s, self.c.loop_block_exit_s,
                                 run_dir / "heartbeat.txt")
        self.flattens = 0

    async def on_start(self) -> None:
        self.hsub = self.bus.subscribe("health", name="supervisor.health", maxsize=4096)
        self.csub = self.bus.subscribe("control", name="supervisor.control", maxsize=1024, critical=True,
                                       overflow=Overflow.HALT)
        self.bus.on_incident = lambda code, d: self.bus.publish(
            "control", ControlMsg(int(time.time() * 1000), "INCIDENT", "bus", code, {**d, "severity": "critical"}))
        now = time.monotonic()
        for n in self.agents:
            self.last_health[n] = now
        self.watchdog.start()
        self.every(0.25, self._stamp, "stamp")
        self.every(1.0, self._liveness, "liveness")
        self.every(2.0, self._stop_file, "stopfile")

    def _stamp(self) -> None:
        self.stamp[0] = time.monotonic()

    async def run(self) -> None:
        while True:
            for env in self.hsub.drain_nowait():
                self.last_health[env.msg.agent] = time.monotonic()
            batch = await self.csub.get_batch(64, max_wait_ms=500)
            self.beat()
            for env in batch:
                m: ControlMsg = env.msg
                if m.kind == "INCIDENT":
                    self.incidents += 1
                    if (m.payload or {}).get("severity") == "critical":
                        self.log.error("critical incident from %s: %s %s", m.source, m.reason, m.payload)
                        self.spawn(self.flatten_all(f"incident:{m.reason}"), "flatten")
                elif m.kind == "FLATTEN":
                    coin = (m.payload or {}).get("coin")
                    self.spawn(self.flatten_all(m.reason, coin), "flatten")
                elif m.kind == "SHUTDOWN":
                    self.exit_code = 0
                    self.shutdown_event.set()

    def _stop_file(self) -> None:
        from ..core.config import data_dir
        p = data_dir(self.cfg) / "STOP"
        if p.exists():
            self.log.warning("STOP file found; shutting down")
            try:
                p.unlink()
            except OSError:
                pass
            self.exit_code = 0
            self.shutdown_event.set()

    def _liveness(self) -> None:
        if self.shutdown_event.is_set():      # agents stopped by App.stop() must not be restarted
            return
        now = time.monotonic()
        for name, a in list(self.agents.items()):
            if name in self.disabled or a is self:
                continue
            h_age = now - self.last_health.get(name, now)
            prog = a.health().progress_age_ms / 1000
            dead = a.state == AgentState.FAILED or h_age > self.c.heartbeat_miss_s or \
                (a.critical and prog > self.c.progress_stale_s and a.state == AgentState.RUNNING)
            if dead:
                self.spawn(self._restart(name, f"state={a.state.value} hb_age={h_age:.0f}s progress={prog:.0f}s"),
                           f"restart:{name}")
                self.last_health[name] = now + 60     # avoid double restarts while restarting

    async def _restart(self, name: str, why: str) -> None:
        dq = self.restarts[name]
        now = time.monotonic()
        while dq and now - dq[0] > self.c.restart_window_s:
            dq.popleft()
        old = self.agents[name]
        self.publish("control", ControlMsg(int(time.time() * 1000), "INCIDENT", self.name, f"restart:{name}",
                                           {"why": why, "severity": "warn"}))
        if len(dq) >= self.c.max_restarts or name == "PaperBroker":
            if old.critical:
                self.log.error("critical agent %s failed repeatedly (%s); flattening and exiting", name, why)
                await self.flatten_all(f"critical_failure:{name}")
                self.exit_code = 3
                self.shutdown_event.set()
            else:
                self.log.error("disabling %s after %d restarts", name, len(dq))
                self.disabled.add(name)
                await old.stop()
                old.state = AgentState.DISABLED
            return
        backoff = list(self.c.restart_backoff_s)
        delay = backoff[min(len(dq), len(backoff) - 1)]
        dq.append(now)
        self.log.warning("restarting %s in %ss: %s", name, delay, why)
        await old.stop()
        await asyncio.sleep(delay)
        if self.shutdown_event.is_set():
            return
        fresh = self.factories[name]()
        fresh.restarts = old.restarts + 1
        self.agents[name] = fresh
        try:
            await fresh.start()
        except Exception as e:
            self.log.error("restart of %s failed: %s", name, e)
        self.last_health[name] = time.monotonic()

    async def flatten_all(self, reason: str, coin: str | None = None) -> None:
        broker = self.ctx.services.get("broker")
        if broker is None:
            return
        async with self.flatten_lock:
            self.flattens += 1
            self.log.warning("FLATTEN %s (%s)", coin or "ALL", reason)
            if coin is None:
                self.publish("control", ControlMsg(int(time.time() * 1000), "MODE", self.name, "halting",
                                                   {"mode": "HALTING"}))
            for cloid, (c, side, rem, px, role, status) in list(broker.snapshot()["orders"].items()):
                if coin is None or c == coin:
                    self.publish("order.request", OrderRequest("CANCEL", cloid + ":fx", c, 0, 0.0, None, "ALO", False,
                                                               self.clock.now_ms(), "", "CANCEL", None, cloid))
            await asyncio.sleep(2.0)
            for attempt in range(self.c.flatten_attempts):
                pos = {c: s for c, (s, _) in broker.snapshot()["positions"].items() if coin is None or c == coin}
                if not pos:
                    break
                for c, szi in pos.items():
                    st = self.ctx.market.states.get(c)
                    if st is None or st.status == "STALE":
                        continue
                    self.publish("order.request", OrderRequest(
                        "NEW", f"FLAT-{c}-{int(time.time() * 1000)}-{attempt}:F:{attempt}", c, -1 if szi > 0 else 1,
                        abs(szi), None, "IOC", True, self.clock.now_ms(), "", "FLATTEN",
                        self.cfg.broker.taker.flatten_max_slippage_bps))
                await asyncio.sleep(self.c.flatten_wait_s)
            left = broker.snapshot()["positions"]
            self.publish("control", ControlMsg(int(time.time() * 1000), "INCIDENT", self.name, f"flatten_done:{reason}",
                                               {"remaining": {c: s for c, (s, _) in left.items()}, "severity": "info"}))

    async def on_stop(self) -> None:
        self.watchdog.stop_evt.set()

    def status(self) -> dict[str, Any]:
        return {"disabled": sorted(self.disabled), "incidents": self.incidents, "flattens": self.flattens,
                "restarts": {k: len(v) for k, v in self.restarts.items() if v}}
