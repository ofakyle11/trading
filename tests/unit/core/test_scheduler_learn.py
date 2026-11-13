"""ScanScheduler with a VariantLab: live extras trade, shadows go to signal.shadow only."""
from __future__ import annotations

import asyncio
import time

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.core.models import Signal
from bot.core.scheduler import ScanScheduler
from bot.data.market_state import BOOK, SEC, TRADE, MarketState, MarketStore
from bot.scanners import registry

T0 = 1_700_000_000_000
_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config(None)[0]
    return _CFG


class FakeClock:
    def __init__(self, t: int = T0):
        self.t = t

    def now_ms(self) -> int:
        return self.t

    def mono_ns(self) -> int:
        return time.perf_counter_ns()

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(0)


class Fake:
    """Duck-typed scanner: counts update/evaluate calls, emits one signal per evaluation."""

    def __init__(self, name: str, triggers: int = TRADE, shadow: bool = False, variant_id: str = "live",
                 emit: bool = True, cost_ms: float = 0.0, boom: bool = False, board_key: str = ""):
        self.name, self.triggers, self.cadence_ms = name, triggers, 0
        self.shadow, self.variant_id = shadow, variant_id
        self.emit_on, self.cost_ms, self.boom, self.board_key = emit, cost_ms, boom, board_key
        self.last_eval: dict[str, int] = {}
        self.updates: list[str] = []
        self.evals: list[str] = []
        self.tracker = None

    def update(self, coin, st, now):
        self.updates.append(coin)
        if self.board_key:
            st.board[self.board_key] = (now, "shadow-write")

    def evaluate(self, coin, now, st):
        self.evals.append(coin)
        if self.cost_ms:
            end = time.perf_counter_ns() + int(self.cost_ms * 1e6)
            while time.perf_counter_ns() < end:
                pass
        if self.boom:
            raise RuntimeError("boom")
        if not self.emit_on:
            return None
        return Signal(id=f"{self.name}-{coin}-{len(self.evals)}", ts=now, coin=coin, side=1, strength=0.5,
                      edge_bps=3.0, horizon_s=30.0, ttl_ms=5000, strategy=self.name, family="MICRO",
                      features={})


class FakeLab:
    def __init__(self, extras=(), shadows=(), lag_skip_ms: float = 40.0):
        self.extras, self.shadows, self.lag_skip_ms = list(extras), list(shadows), lag_skip_ms
        self.live = None

    def set_live_scanners(self, live):
        self.live = list(live)

    def live_extra_scanners(self):
        return self.extras

    def shadow_scanners(self):
        return self.shadows


def make(coins=("ETH",), scanners=(), lab=None, via_services=False):
    store = MarketStore()
    for c in coins:
        store.states[c] = MarketState(c)
        store.universe.append(c)
    ctx = AgentContext(bus=Bus(), clock=FakeClock(), cfg=cfg(), market=store)
    if via_services and lab is not None:
        ctx.services["lab"] = lab
    sched = ScanScheduler(ctx, list(scanners), lab=None if via_services else lab)
    sigs = ctx.bus.subscribe("signal", name="t_sig")
    shad = ctx.bus.subscribe("signal.shadow", name="t_shadow")
    return sched, store, sigs, shad


def drain(sub):
    return [e.msg for e in sub.drain_nowait()]


def dirty(store, bits):
    for st in store.states.values():
        st.dirty |= bits


def test_live_extra_and_shadow_routing():
    live, extra = Fake("Live"), Fake("Rule:r1")
    shadow = Fake("Live", shadow=True, variant_id="Live#v1")
    lab = FakeLab([extra], [shadow])
    sched, store, sigs, shad = make(scanners=[live], lab=lab, via_services=True)
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    got = drain(sigs)
    assert sorted(s.strategy for s in got) == ["Live", "Rule:r1"]
    sh = drain(shad)
    assert len(sh) == 1 and sh[0].features["variant"] == "Live#v1" and sh[0].features["shadow"] is True
    assert dict(sched.per_scanner_emits) == {"Live": 1, "Rule:r1": 1}
    assert sched.signals_out == 2
    assert sched.gauges["shadow_evals"] == 1 and sched.gauges["shadow_emits"] == 1
    assert shadow.updates == ["ETH"] and extra.updates == ["ETH"]


def test_shadow_flag_in_live_list_never_reaches_signal():
    rogue = Fake("Rule:x", shadow=True, variant_id="Rule:x")
    sched, store, sigs, shad = make(scanners=[], lab=FakeLab([rogue], []))
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    assert drain(sigs) == [] and len(drain(shad)) == 1
    assert not sched.per_scanner_emits


def test_lag_skips_shadows_and_bits_accumulate():
    shadow = Fake("S", triggers=BOOK, shadow=True, variant_id="S#v1")
    lab = FakeLab([], [shadow], lag_skip_ms=40.0)
    sched, store, sigs, shad = make(scanners=[Fake("Live")], lab=lab)
    sched.lag.samples.extend([100.0] * 50)          # lagging
    dirty(store, BOOK)
    asyncio.run(sched._cycle())
    assert shadow.updates == [] and sched.gauges["shadow_skips"] == 1
    sched.lag.samples.clear()                        # lag recovered, no new BOOK bits this cycle
    dirty(store, SEC)
    asyncio.run(sched._cycle())
    assert shadow.updates == ["ETH"] and shadow.evals == ["ETH"]   # accumulated BOOK bit fired it
    assert len(drain(shad)) == 1
    asyncio.run(sched._cycle())                      # nothing new: no further shadow work
    assert shadow.updates == ["ETH"]


def test_shadow_only_updates_on_its_triggers():
    shadow = Fake("S", triggers=BOOK, shadow=True, variant_id="S#v1")
    sched, store, _, shad = make(scanners=[], lab=FakeLab([], [shadow]))
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    assert shadow.updates == [] and drain(shad) == []


def test_shadow_budget_and_rotation():
    coins = tuple(f"C{i}" for i in range(20))
    shadow = Fake("S", shadow=True, variant_id="S#v1", emit=False, cost_ms=0.6)
    sched, store, _, _ = make(coins=coins, scanners=[], lab=FakeLab([], [shadow]))
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    first = list(shadow.evals)
    assert 1 <= len(first) <= 5                      # ~2 ms budget at 0.6 ms per eval
    asyncio.run(sched._cycle())
    second = shadow.evals[len(first):]
    assert second and not set(second) & set(first)  # resumes where it stopped
    for _ in range(20):
        asyncio.run(sched._cycle())
    assert set(shadow.evals) == set(coins)           # every coin's pending bits eventually served
    assert len(shadow.evals) == len(coins)           # and each only once (bits consumed)


def test_shadow_board_writes_are_private_and_errors_are_soft():
    writer = Fake("Trend", shadow=True, variant_id="Trend#v1", board_key="trend", emit=False)
    bad = Fake("Bad", shadow=True, variant_id="Bad#v1", boom=True)
    sched, store, sigs, shad = make(scanners=[], lab=FakeLab([], [writer, bad]))
    st = store.states["ETH"]
    st.board["trend"] = (T0, "live-value")
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    assert st.board["trend"] == (T0, "live-value")
    assert writer.updates == ["ETH"] and bad.evals == ["ETH"]
    assert sched.errors == 0 and sched.gauges["shadow_errors"] == 1
    assert drain(sigs) == [] and drain(shad) == []


def test_replaced_shadow_instances_are_pruned():
    a = Fake("S", shadow=True, variant_id="S#v1")
    lab = FakeLab([], [a])
    sched, store, _, _ = make(scanners=[], lab=lab)
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    b = Fake("S", shadow=True, variant_id="S#v2")
    lab.shadows = [b]
    dirty(store, TRADE)
    asyncio.run(sched._cycle())
    assert list(sched.shadow_pending) == [b] and b.evals == ["ETH"]


def test_on_start_hands_live_scanners_to_lab():
    lab = FakeLab()
    live = Fake("Live")
    sched, *_ = make(scanners=[live], lab=lab)

    async def go():
        await sched.on_start()
        await sched.stop()
    asyncio.run(go())
    assert lab.live == [live]


def test_registry_sets_scales_and_tracker_half_life(monkeypatch):
    c = cfg()
    store = MarketStore()
    scs = registry.build_scanners(c, store, T0)
    assert scs and all(s.cooldown_scale == float(c.scan.cooldown_scale) for s in scs)
    assert all(s.warmup_scale == float(c.scan.warmup_scale) for s in scs)
    assert len({id(s.tracker) for s in scs}) == 1

    seen = {}

    class HLTracker:
        def __init__(self, prior_n, demote_min_n, demote_t, demote_s, half_life_s=None):
            seen["hl"] = half_life_s

    monkeypatch.setattr(registry, "MarkoutTracker", HLTracker)
    registry.build_tracker(c)
    assert seen["hl"] == float(c.learn.edge.half_life_s)

    class OldTracker:
        def __init__(self, prior_n, demote_min_n, demote_t, demote_s):
            seen["old"] = True

    monkeypatch.setattr(registry, "MarkoutTracker", OldTracker)
    registry.build_tracker(c)
    assert seen["old"]
    names = {k.name for k in registry.enabled_scanner_classes(c)}
    assert names <= {k.name for k in registry.scanner_classes()}
