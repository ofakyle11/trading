"""Wires the 29 agents and services together and runs them."""
from __future__ import annotations

import asyncio
import ctypes
import importlib
import json
import logging
import os
import signal
import sqlite3
import sys
import time
from pathlib import Path
from typing import Callable

from .core.agent import AgentContext, BaseAgent
from .core.bus import Bus
from .core.clock import LiveClock
from .core.config import Cfg, data_dir, load_dotenv, PROJECT_DIR
from .core.ids import set_session
from .core.logsetup import setup_logging, stop_logging
from .core.scheduler import ScanScheduler
from .data.derivatives import DerivativesAgent
from .data.market_data import MarketDataAgent
from .data.market_state import MarketStore
from .data.reference_feed import ReferenceFeedAgent
from .data.universe import UniverseAgent
from .exec.paper_broker import PaperBroker
from .scanners.registry import build_scanners
from .services.recorder import Recorder
from .services.supervisor import Supervisor
from .trade.aggregator import SignalAggregator
from .trade.execution import ExecutionAgent
from .trade.positions import PositionManager
from .trade.risk import RiskManager

log = logging.getLogger("bot.app")

RETAINED = ["universe", "regime", "perf.weights", "risk.state", "account", "md.ctx.*", "md.status.*", "control.mode",
            "intel.calendar", "intel.score", "exec.stats", "md.quality"]

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040

# agents whose learned state lives in the brain: agent name -> brain key
LEARN_AGENTS = {"Aggregator": "aggregator", "Performance": "performance", "Execution": "execution"}


def keep_awake(on: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


class SingleInstance:
    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def acquire(self) -> bool:
        self.fh = open(self.path, "a+")
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def recover_positions(db_path: Path) -> dict[str, float]:
    """Positions implied by the recorded fill ledger of a previous session."""
    if not db_path.exists():
        return {}
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute("SELECT coin, SUM(side*qty) FROM fills WHERE kind='TRADE' GROUP BY coin").fetchall()
    finally:
        con.close()
    return {c: s for c, s in rows if s and abs(s) > 1e-9}


class App:
    def __init__(self, cfg: Cfg, cfg_hash: str, run_id: str | None = None, resume: bool = False):
        self.cfg = cfg
        self.cfg_hash = cfg_hash
        self.root = data_dir(cfg)
        cur = self.root / "current_run.json"
        prev = json.loads(cur.read_text()) if cur.exists() else None
        if resume and prev and prev.get("status") == "RUNNING":
            self.run_id = prev["run_id"]
            self.session = int(prev.get("session", 1)) + 1
            self.started_ms = int(prev.get("started_ms", time.time() * 1000))
        else:
            self.run_id = run_id or time.strftime("run-%Y%m%d-%H%M%S")
            self.session = 1
            self.started_ms = int(time.time() * 1000)
        set_session(self.session)
        self.run_dir = self.root / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "bot.sqlite"
        self.cur_path = cur
        self.shutdown = asyncio.Event()
        self.exit_code = 0
        self.brain = None
        self.lab = None
        self.tracker = None            # one MarkoutTracker for the whole run, kept across scheduler restarts
        self.restored: list[str] = []
        self._outcome_errs = 0
        self._learn_tasks: list[asyncio.Task] = []

    def _write_current(self, status: str) -> None:
        self.cur_path.write_text(json.dumps({"run_id": self.run_id, "session": self.session, "status": status,
                                             "started_ms": self.started_ms, "config_hash": self.cfg_hash}))

    def build(self) -> None:
        cfg = self.cfg
        self.bus = Bus(retained=RETAINED)
        self.clock = LiveClock()
        self.store = MarketStore(cfg.md.state)
        self.ctx = AgentContext(self.bus, self.clock, cfg, self.store, self.run_id, self.session)
        from .llm.budget import BudgetGuard
        from .llm.client import LLMClient
        budget = BudgetGuard(cfg.llm, self.clock)
        self.llm = LLMClient(cfg, self.bus, self.clock, budget)
        self.ctx.services.update({"llm": self.llm, "budget": budget, "run_dir": self.run_dir})
        from .intel.calendar import CalendarAgent
        from .intel.headline import HeadlineAgent
        from .intel.listings import ListingsAgent
        from .intel.regime import RegimeAnalyst
        from .intel.sentiment import SentimentAnalyst
        from .intel.whale import WhaleAgent
        from .intel.xfeed import XFeedAgent
        from .trade.performance import PerformanceAnalyst
        ctx = self.ctx
        f: dict[str, Callable[[], BaseAgent]] = {
            "Recorder": lambda: Recorder(ctx, self.db_path),
            "Universe": lambda: UniverseAgent(ctx),
            "MarketData": lambda: MarketDataAgent(ctx),
            "ReferenceFeed": lambda: ReferenceFeedAgent(ctx),
            "Derivatives": lambda: DerivativesAgent(ctx),
            "PaperBroker": lambda: PaperBroker(ctx),
            "Risk": lambda: RiskManager(ctx),
            "PositionManager": lambda: PositionManager(ctx),
            "Execution": lambda: ExecutionAgent(ctx),
            "Aggregator": lambda: SignalAggregator(ctx),
            "ScanScheduler": self._make_scheduler,
            "Headline": lambda: HeadlineAgent(ctx),
            "Listings": lambda: ListingsAgent(ctx),
            "Whale": lambda: WhaleAgent(ctx),
            "XFeed": lambda: XFeedAgent(ctx),
            "Calendar": lambda: CalendarAgent(ctx),
            "Sentiment": lambda: SentimentAnalyst(ctx, llm=self.llm),
            "Regime": lambda: RegimeAnalyst(ctx, llm=self.llm),
            "Performance": lambda: PerformanceAnalyst(ctx),
        }
        self.agents: dict[str, BaseAgent] = {}
        self._build_learning()
        if cfg.learn.enabled and cfg.learn.strategist.enabled:
            try:
                from .learn.strategist import StrategistAgent
                f["Strategist"] = lambda: StrategistAgent(ctx)
            except Exception as e:
                log.warning("learn: strategist unavailable: %s", e)
        if self.brain is not None:
            for name, key in LEARN_AGENTS.items():
                f[name] = self._restoring(name, key, f[name])
        self.factories = f

    # ------------------------------------------------------------------ learning layer
    def _build_learning(self) -> None:
        """Brain plus the stateless-to-construct learners. Any failure only disables that piece."""
        cfg = self.cfg
        if not cfg.learn.enabled:
            return
        try:
            from .learn.brain import open_brain
            self.brain = open_brain(cfg)
            self.ctx.services["brain"] = self.brain
        except Exception as e:
            log.warning("learn: brain unavailable, learning state will not persist: %s", e)
        makers = (("edgebook", "edgebook", "EdgeBook"), ("allocator", "allocator", "Allocator"),
                  ("exits", "exits", "ExitProfiles"))
        for key, mod, cls in makers:
            try:
                obj = getattr(importlib.import_module(f".learn.{mod}", __package__), cls)(cfg)
            except Exception as e:
                log.warning("learn: %s unavailable: %s", key, e)
                continue
            self.ctx.services[key] = obj
            self._register(key, obj.export_state, obj.import_state)
            self._restore(key, obj.import_state)

    def _register(self, key: str, export_fn: Callable, import_fn: Callable) -> None:
        if self.brain is not None:
            self.brain.register(key, export_fn, import_fn)

    def _restore(self, key: str, import_fn: Callable, state=None) -> None:
        """Import saved state (``state`` or the brain's copy); a failure leaves the learner fresh."""
        try:
            if state is None and self.brain is not None:
                state = self.brain.load(key)
            if state is None:
                return
            import_fn(state)
            if key not in self.restored:
                self.restored.append(key)
            log.info("learn: restored %s", key)
        except Exception as e:
            log.warning("learn: restoring %s failed, starting fresh: %s", key, e)

    def _restoring(self, name: str, key: str, make: Callable[[], BaseAgent]) -> Callable[[], BaseAgent]:
        """Factory wrapper: a new instance (first start or Supervisor restart) gets the latest state,
        from the instance it replaces when that still exports, else from the brain."""
        def build() -> BaseAgent:
            prev = self.agents.get(name)
            a = make()
            if not (hasattr(a, "export_state") and hasattr(a, "import_state")):
                return a
            self._register(key, lambda: self._agent(name).export_state(),
                           lambda d: self._agent(name).import_state(d))
            state = None
            if prev is not None and hasattr(prev, "export_state"):
                try:
                    state = prev.export_state()
                except Exception:
                    state = None
            self._restore(key, a.import_state, state)
            return a
        return build

    def _agent(self, name: str) -> BaseAgent:
        a = self.agents.get(name)
        if a is None:
            raise LookupError(f"agent {name} not running")
        return a

    def _make_scheduler(self) -> ScanScheduler:
        """Builds the live scanners; on the first call also the VariantLab (it needs the tracker)."""
        scanners = build_scanners(self.cfg, self.store, self.clock.now_ms())
        if scanners:
            if self.tracker is None:
                self.tracker = scanners[0].tracker
                self._attach_listener(self.tracker)
            for s in scanners:
                s.tracker = self.tracker
        lc = self.cfg.learn
        if self.lab is None and lc.enabled and lc.lab.enabled and self.tracker is not None:
            try:
                from .learn.lab import VariantLab
                from .scanners.registry import scanner_classes
                self.lab = VariantLab(self.cfg, self.store, self.tracker, scanner_classes(), self.brain)
                self.ctx.services["lab"] = self.lab
                self._register("lab", self.lab.export_state, self.lab.import_state)
                self._restore("lab", self.lab.import_state)
            except Exception as e:
                self.lab = None
                log.warning("learn: variant lab unavailable: %s", e)
        if self.lab is not None:
            try:
                self.lab.set_live_scanners(scanners)
            except Exception as e:
                log.warning("learn: lab.set_live_scanners failed: %s", e)
        return ScanScheduler(self.ctx, scanners)

    def _attach_listener(self, tracker) -> None:
        ls = getattr(tracker, "listeners", None)
        if ls is None:
            ls = []
            tracker.listeners = ls
        ls.append(self._on_outcome)

    def _on_outcome(self, o: dict) -> None:
        """MarkoutTracker listener: feed the learners, then publish. Never raises into the tracker."""
        try:
            now = self.clock.now_ms()
            coin = o.get("coin", "")
            if not o.get("regime"):
                rs = self.bus.last("regime")
                cr = rs.coins.get(coin) if rs is not None and getattr(rs, "coins", None) else None
                o["regime"] = getattr(cr, "regime", "") or ""
            trend = o.get("trend", "")
            if isinstance(trend, (int, float)) and not isinstance(trend, bool):
                from .learn.edgebook import trend_rel
                trend = o["trend"] = trend_rel(int(o.get("side", 0)), float(trend))
            rb = o.get("realised_bps")
            if rb is not None:
                eb = self.ctx.services.get("edgebook")
                if eb is not None and not o.get("shadow"):
                    eb.observe_signal(o.get("strategy", ""), o.get("mode", ""), o.get("family", ""), coin,
                                      o["regime"], trend or "", float(o.get("claimed_bps") or 0.0), float(rb), now)
                if self.lab is not None:
                    # shadows score their own variant; live outcomes ("live") feed the champion record
                    self.lab.observe(o.get("variant") or "live", float(rb) - float(self.cfg.learn.lab.cost_bps),
                                     now, (now // 600_000) % 2, strategy=o.get("strategy"))
        except Exception as e:
            self._outcome_errs += 1
            if self._outcome_errs <= 5 or self._outcome_errs % 1000 == 0:
                log.warning("learn: outcome listener failed (%d): %s", self._outcome_errs, e)
        try:
            self.bus.publish("signal.outcome", o)
        except Exception as e:
            log.warning("learn: publishing signal.outcome failed: %s", e)

    def lab_cycle(self, now_ms: int) -> list[dict]:
        """One lab cycle (it gates itself on cycle_s; rollback checks run every call). The lab already
        writes each change to brain.log_change, so here they are only published."""
        if self.lab is None:
            return []
        changes = self.lab.cycle(now_ms)
        for ch in changes:
            self.bus.publish("learn.change", ch)
            log.info("learn: %s %s %s", ch.get("kind"), ch.get("subject"), ch.get("after"))
        return changes

    def save_brain(self) -> None:
        if self.brain is not None:
            try:
                self.brain.save_all(self.clock.now_ms())
            except Exception as e:
                log.warning("learn: brain save failed: %s", e)

    async def _lab_loop(self) -> None:
        tick = max(5.0, min(60.0, float(self.cfg.learn.lab.cycle_s)))
        while True:
            await self.clock.sleep(tick)
            try:
                self.lab_cycle(self.clock.now_ms())
            except Exception as e:
                log.warning("learn: lab cycle failed: %s", e, exc_info=True)

    async def _save_loop(self) -> None:
        while True:
            await self.clock.sleep(max(5.0, float(self.cfg.learn.save_s)))
            self.save_brain()

    async def _clock_sync(self, first: bool = False) -> None:
        from .core.clock import sync_offset
        off = await sync_offset()
        if off is None:
            log.warning("clock sync failed; keeping offset")
        elif first or abs(off) > 250:
            log.warning("clock sync: this PC's clock is off by %+.0f ms; correcting inside the bot", -off)

    async def _clock_sync_loop(self) -> None:
        while True:
            await asyncio.sleep(600)
            await self._clock_sync()

    async def start(self) -> None:
        await self._clock_sync(first=True)
        self._clock_task = asyncio.create_task(self._clock_sync_loop())
        order = ["Recorder", "Universe", "MarketData", "ReferenceFeed", "Derivatives", "PaperBroker", "Risk",
                 "PositionManager", "Execution", "Aggregator", "Calendar", "Sentiment", "Regime", "Headline",
                 "Listings", "Whale", "XFeed", "Performance", "Strategist", "ScanScheduler"]
        order = [n for n in order if n in self.factories]
        for name in order:
            a = self.factories[name]()
            t0 = time.monotonic()
            await a.start()
            self.agents[name] = a
            log.info("started %-16s (%.1fs)", name, time.monotonic() - t0)
        self.sup = Supervisor(self.ctx, self.agents, self.factories, self.run_dir, self.shutdown)
        await self.sup.start()
        self.agents_all = dict(self.agents)
        if self.cfg.learn.enabled:
            log.info("learn: services %s; registered %s; restored %s",
                     [k for k in ("brain", "edgebook", "allocator", "exits", "lab")
                      if self.ctx.services.get(k) is not None],
                     sorted(getattr(self.brain, "_learners", {}) or {}),
                     self.restored or "nothing (fresh brain)")
            if self.brain is not None:
                self._learn_tasks.append(asyncio.create_task(self._save_loop()))
            if self.lab is not None:
                self._learn_tasks.append(asyncio.create_task(self._lab_loop()))
        if self.cfg.dashboard.enabled:
            from .services.dashboard import Dashboard
            self.dash = Dashboard(self.ctx, self)
            await self.dash.start()
        # crash recovery: positions from a previous session of this run are closed at market
        if self.session > 1:
            left = recover_positions(self.db_path)
            if left:
                log.warning("recovering positions from previous session: %s", left)
                broker = self.ctx.services["broker"]
                for coin, szi in left.items():
                    broker.ledger.pos(coin).szi = szi
                    broker.ledger.fill_sum[coin] = szi
                asyncio.get_running_loop().create_task(self._recovery_flatten())

    async def _recovery_flatten(self) -> None:
        await asyncio.sleep(30)
        await self.sup.flatten_all("CRASH_RECOVERY")

    async def stop(self, reason: str) -> None:
        log.warning("shutting down: %s", reason)
        for t in self._learn_tasks:
            t.cancel()
        self._learn_tasks.clear()
        stop_first = ["ScanScheduler", "Strategist", "Headline", "Listings", "Whale", "XFeed", "Calendar",
                      "Sentiment", "Regime", "Aggregator", "Performance"]
        for n in stop_first:
            a = self.agents.get(n)
            if a:
                await a.stop()
        if self.cfg.supervisor.shutdown_flatten and getattr(self, "sup", None):
            try:
                await asyncio.wait_for(self.sup.flatten_all(f"shutdown:{reason}"), 30)
            except asyncio.TimeoutError:
                log.error("flatten on shutdown timed out")
        for n in ["Execution", "PositionManager", "Risk", "PaperBroker", "Derivatives", "ReferenceFeed", "MarketData",
                  "Universe"]:
            a = self.agents.get(n)
            if a:
                await a.stop()
        if getattr(self, "sup", None):
            await self.sup.stop()
        for n, a in self.agents.items():
            if a.state.value not in ("STOPPED", "DISABLED") and n != "Recorder":
                await a.stop()
        if getattr(self, "dash", None):
            await self.dash.stop()
        if self.brain is not None:
            self.save_brain()
            self.brain.close()
            self.ctx.services.pop("brain", None)
            self.brain = None
        rec = self.agents.get("Recorder")
        if rec:
            await asyncio.sleep(0.5)
            await rec.stop()
        try:
            from .services.reports import write_report
            final = reason == "duration_complete"
            write_report(self.db_path, self.cfg, self.cfg_hash, self.run_id, final=final)
        except Exception as e:
            log.error("report generation failed: %s", e, exc_info=True)
        rest = self.ctx.services.get("hl_rest")
        if rest:
            await rest.close()

    async def run(self, duration_h: float) -> int:
        loop = asyncio.get_running_loop()

        def handler(*_):
            loop.call_soon_threadsafe(self.shutdown.set)
        signal.signal(signal.SIGINT, handler)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, handler)
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, handler)   # systemd stop -> graceful flatten and report
        self._write_current("RUNNING")
        keep_awake(True)
        reason = "operator_stop"
        try:
            await self.start()
            end = self.started_ms + duration_h * 3_600_000 if duration_h > 0 else None
            hourly_next = (int(time.time() * 1000) // 3_600_000 + 1) * 3_600_000
            while not self.shutdown.is_set():
                try:
                    await asyncio.wait_for(self.shutdown.wait(), 5)
                except asyncio.TimeoutError:
                    pass
                now = int(time.time() * 1000)
                if end and now >= end:
                    reason = "duration_complete"
                    self.exit_code = 4
                    break
                if self.cfg.reports.hourly and now >= hourly_next:
                    hourly_next += 3_600_000
                    try:
                        from .services.reports import write_report
                        await asyncio.to_thread(write_report, self.db_path, self.cfg, self.cfg_hash, self.run_id, False)
                    except Exception as e:
                        log.error("hourly report failed: %s", e)
            if self.shutdown.is_set():
                self.exit_code = getattr(self.sup, "exit_code", 0)
                reason = "operator_stop" if self.exit_code == 0 else "critical_failure"
        except Exception as e:
            log.error("fatal: %s", e, exc_info=True)
            self.exit_code = 3
            reason = "crash"
        finally:
            try:
                await self.stop(reason)
            finally:
                keep_awake(False)
                self._write_current("RUNNING" if self.exit_code == 3 else "DONE")
        return self.exit_code


def main_run(cfg: Cfg, cfg_hash: str, run_id: str | None, resume: bool, duration_h: float) -> int:
    root = data_dir(cfg)
    load_dotenv([root / ".env", PROJECT_DIR / ".env"])
    lock = SingleInstance(root / "bot.lock")
    if not lock.acquire():
        print("another instance is running (bot.lock held)")
        return 2
    app = App(cfg, cfg_hash, run_id, resume)
    setup_logging(app.run_dir / "logs", cfg.logging.level, cfg.logging.console, cfg.logging.file_max_mb,
                  cfg.logging.file_backups)
    log.info("run %s session %d config %s", app.run_id, app.session, cfg_hash[:12])
    app.build()
    try:
        code = asyncio.run(app.run(duration_h))
    finally:
        stop_logging()
    return code
