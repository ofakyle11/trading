"""ScanScheduler: drives every scanner from one loop.

Every ``quantum_ms`` it walks coins (rotating start), accumulates each coin's
dirty bits per scanner, and calls update()+evaluate() for scanners whose trigger
mask matches and whose cadence elapsed. Yields to the event loop after
``slice_ms`` or ``slice_evals``. Skips a cycle while the critical path has a
backlog. A loop-lag monitor sheds load by multiplying cadences.

Self-learning (optional ``lab``, else ``ctx.services["lab"]``):
- ``lab.live_extra_scanners()`` (promoted rules) run in the live pass and trade
  like any other scanner.
- ``lab.shadow_scanners()`` run after the live pass, only while loop-lag p99 is
  below ``lab.lag_skip_ms`` and the slice is not exhausted, inside their own
  per-cycle budget (``SHADOW_BUDGET_MS``, update+evaluate both counted). Their
  dirty bits accumulate per coin until the shadow pass reaches the coin (so a
  shadow only updates when it is evaluated; staleness is accepted). Their
  signals go to ``signal.shadow`` and never to ``signal``. Each shadow
  update/evaluate runs against a private copy of ``st.board`` so it cannot
  overwrite the shared context (trend, squeeze, cascade, ...) live scanners read.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from typing import Any

from .agent import BaseAgent
from .models import Signal

SHADOW_BUDGET_MS = 2.0


class LoopLagMonitor:
    def __init__(self, l1: float, l2: float, l3: float):
        self.l1, self.l2, self.l3 = l1, l2, l3
        self.samples: deque[float] = deque(maxlen=500)
        self.level = 0
        self._above_since: float | None = None
        self._below_since: float | None = None

    async def run(self) -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.02)
            self.samples.append(max(0.0, (time.perf_counter() - t0 - 0.02) * 1000))
            self._update()

    def p99(self) -> float:
        if not self.samples:
            return 0.0
        s = sorted(self.samples)
        return s[int(0.99 * (len(s) - 1))]

    def _update(self) -> None:
        p = self.p99()
        target = 3 if p > self.l3 else 2 if p > self.l2 else 1 if p > self.l1 else 0
        now = time.monotonic()
        if target > self.level:
            self._above_since = self._above_since or now
            if now - self._above_since > (30 if target == 3 else 10):
                self.level = target
                self._above_since = None
        else:
            self._above_since = None
        if target < self.level:
            self._below_since = self._below_since or now
            if now - self._below_since > 60:
                self.level -= 1
                self._below_since = None
        else:
            self._below_since = None

    @property
    def cadence_mult(self) -> int:
        return {0: 1, 1: 2, 2: 4, 3: 4}[self.level]


def _pend_maps(store: dict, scs: list) -> list[dict[str, int]]:
    """Per-scanner pending bits (coin -> bits), keyed by instance; drops instances no longer active."""
    if len(store) != len(scs) or any(s not in store for s in scs):
        old = dict(store)
        store.clear()
        store.update({s: old.get(s, {}) for s in scs})
    return [store[s] for s in scs]


class ScanScheduler(BaseAgent):
    name = "ScanScheduler"
    critical = False

    def __init__(self, ctx, scanners: list, lab: Any = None):
        super().__init__(ctx)
        self.scanners = scanners
        self.lab = lab
        self.store = ctx.market
        c = self.cfg.scan
        self.quantum = c.quantum_ms / 1000.0
        self.slice_ns = int(c.slice_ms * 1e6)
        self.slice_evals = c.slice_evals
        self.max_eval_ms = c.max_eval_ms
        self.shadow_budget_ns = int(SHADOW_BUDGET_MS * 1e6)
        learn = getattr(self.cfg, "learn", None)
        self.lag_skip_ms = float(learn.lab.lag_skip_ms) if learn is not None else 40.0
        self.lag = LoopLagMonitor(c.lag_l1_ms, c.lag_l2_ms, c.lag_l3_ms)
        ctx.services["looplag"] = self.lag
        self.pending: dict[Any, dict[str, int]] = {}          # live scanner -> coin -> bits
        self.shadow_pending: dict[Any, dict[str, int]] = {}   # shadow scanner -> coin -> bits
        self.shadow_acc: dict[str, int] = {}                  # coin -> bits not yet seen by the shadow pass
        self.shadow_hot: set[str] = set()                     # coins where some shadow still holds bits
        self.shadow_offset = 0
        self.offset = 0
        self.slow_flag: dict[str, int] = defaultdict(lambda: 1)
        self.signals_out = 0
        self.per_scanner_emits: dict[str, int] = defaultdict(int)   # live only
        self.eval_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=512))
        self.tracker = None
        self._warned: dict[str, int] = {}
        self.gauges.update(shadow_evals=0, shadow_emits=0, shadow_skips=0, shadow_errors=0,
                           shadow_n=0, live_extra_n=0)

    async def on_start(self) -> None:
        self.spawn(self.lag.run(), "looplag")
        if self.scanners:
            self.tracker = self.scanners[0].tracker
        lab = self._lab()
        if lab is not None and not getattr(lab, "live", None):
            try:
                lab.set_live_scanners(self.scanners)
            except Exception as e:
                self._soft_error(e, "lab.set_live_scanners")
        self.every(1.0, self._resolve_markouts, "markouts")

    def _resolve_markouts(self) -> None:
        if self.tracker:
            self.tracker.resolve(self.store, self.clock.now_ms())

    def _lab(self) -> Any:
        return self.lab if self.lab is not None else self.ctx.services.get("lab")

    def _lab_list(self, lab: Any, method: str) -> list:
        if lab is None:
            return []
        try:
            return list(getattr(lab, method)() or [])
        except Exception as e:
            self._soft_error(e, f"lab.{method}")
            return []

    def _soft_error(self, e: BaseException, where: str) -> None:
        """Learning-layer failures never count against the agent's error budget."""
        self.gauges["shadow_errors"] += 1
        now = self.clock.now_ms()
        if now - self._warned.get(where, -10**12) > 60_000:
            self._warned[where] = now
            self.log.warning("%s failed: %r", where, e)

    async def run(self) -> None:
        while True:
            await self.clock.sleep(self.quantum)
            self.beat()
            if self.bus.critical_backlog() > 0:
                continue
            await self._cycle()

    async def _cycle(self) -> None:
        coins = [c for c in self.store.universe if c in self.store.states]
        if not coins:
            return
        lab = self._lab()
        extras = self._lab_list(lab, "live_extra_scanners")
        live = self.scanners + extras if extras else self.scanners
        pends = _pend_maps(self.pending, live)
        self.gauges["live_extra_n"] = len(extras)
        acc = self.shadow_acc if lab is not None else None
        now = self.clock.now_ms()
        n = len(coins)
        self.offset = (self.offset + 1) % n
        t_slice = time.perf_counter_ns()
        evals = 0
        mult = self.lag.cadence_mult
        for i in range(n):
            coin = coins[(self.offset + i) % n]
            st = self.store.states[coin]
            bits = st.dirty
            st.dirty = 0
            if acc is not None and bits:
                acc[coin] = acc.get(coin, 0) | bits
            for sc, pend in zip(live, pends):
                pend[coin] = pend.get(coin, 0) | bits
                if not (pend[coin] & sc.triggers):
                    continue
                cad = sc.cadence_ms * mult * self.slow_flag[sc.name]
                if now - sc.last_eval.get(coin, 0) < cad:
                    continue
                pend[coin] = 0
                sc.last_eval[coin] = now
                t0 = time.perf_counter_ns()
                try:
                    sc.update(coin, st, now)
                    sig = sc.evaluate(coin, now, st)
                except Exception as e:
                    self.record_error(e, f"scanner:{sc.name}")
                    sig = None
                dt = time.perf_counter_ns() - t0
                self.eval_times[sc.name].append(dt / 1e6)
                if sig is not None:
                    if getattr(sc, "shadow", False):      # defensive: a shadow never reaches "signal"
                        self._emit_shadow(sig, sc)
                    else:
                        self._emit(sig)
                evals += 1
                if evals >= self.slice_evals or time.perf_counter_ns() - t_slice > self.slice_ns:
                    await asyncio.sleep(0)
                    t_slice = time.perf_counter_ns()
                    evals = 0
                    now = self.clock.now_ms()
            st.new_bars.clear()
        if lab is not None:
            self._shadow_pass(lab, coins, t_slice)

    # ------------------------------------------------------------------ shadows
    def _shadow_pass(self, lab: Any, coins: list[str], t_slice: int) -> None:
        shadows = self._lab_list(lab, "shadow_scanners")
        self.gauges["shadow_n"] = len(shadows)
        if not shadows:
            self.shadow_pending.clear()
            self.shadow_hot.clear()
            return
        mon = self.ctx.services.get("looplag") or self.lag
        skip_ms = float(getattr(lab, "lag_skip_ms", self.lag_skip_ms))
        t_start = time.perf_counter_ns()
        if mon.p99() >= skip_ms or t_start - t_slice > self.slice_ns:
            self.gauges["shadow_skips"] += 1
            return
        pends = _pend_maps(self.shadow_pending, shadows)
        deadline = t_start + self.shadow_budget_ns
        now = self.clock.now_ms()
        mult = self.lag.cadence_mult
        n = len(coins)
        start = self.shadow_offset % n
        self.shadow_offset = start + 1             # full pass: rotate the start by one coin
        for i in range(n):
            idx = (start + i) % n
            coin = coins[idx]
            bits = self.shadow_acc.pop(coin, 0)
            if not bits and coin not in self.shadow_hot:
                continue
            st = self.store.states.get(coin)
            if st is None:
                continue
            over, hot = False, False
            for sc, pend in zip(shadows, pends):
                p = pend.get(coin, 0) | bits
                if over or not (p & sc.triggers) or now - sc.last_eval.get(coin, 0) < sc.cadence_ms * mult:
                    pend[coin] = p
                    hot = hot or bool(p)
                    continue
                pend[coin] = 0
                sc.last_eval[coin] = now
                self._shadow_eval(sc, coin, st, now)
                over = time.perf_counter_ns() > deadline
            if hot:
                self.shadow_hot.add(coin)
            else:
                self.shadow_hot.discard(coin)
            if over:                               # budget spent: resume after this coin next cycle
                self.shadow_offset = idx + 1
                break

    def _shadow_eval(self, sc: Any, coin: str, st: Any, now: int) -> None:
        board = st.board
        st.board = dict(board)                     # shadow writes stay private
        try:
            sc.update(coin, st, now)
            sig = sc.evaluate(coin, now, st)
        except Exception as e:
            self._soft_error(e, f"shadow:{getattr(sc, 'variant_id', sc.name)}")
            sig = None
        finally:
            st.board = board
        self.gauges["shadow_evals"] += 1
        if sig is not None:
            self._emit_shadow(sig, sc)

    def _emit_shadow(self, sig: Signal | list, sc: Any) -> None:
        vid = getattr(sc, "variant_id", "live")
        for s in (sig if isinstance(sig, list) else [sig]):
            if isinstance(s.features, dict):
                s.features.setdefault("variant", vid)
                s.features.setdefault("shadow", True)
            self.gauges["shadow_emits"] += 1
            self.publish("signal.shadow", s)

    # ------------------------------------------------------------------ live
    def _emit(self, sig: Signal | list) -> None:
        for s in (sig if isinstance(sig, list) else [sig]):
            self.signals_out += 1
            self.per_scanner_emits[s.strategy] += 1
            self.publish("signal", s)

    def status(self) -> dict[str, Any]:
        out = {"lag_p99_ms": round(self.lag.p99(), 1), "shed_level": self.lag.level, "signals": self.signals_out}
        slow = {}
        for name, v in self.eval_times.items():
            if len(v) >= 50:
                s = sorted(v)
                p99 = s[int(0.99 * (len(s) - 1))]
                slow[name] = round(p99, 3)
                self.slow_flag[name] = 2 if p99 > self.max_eval_ms else 1
        out["eval_p99_ms"] = slow
        out["emits"] = dict(self.per_scanner_emits)
        return out
