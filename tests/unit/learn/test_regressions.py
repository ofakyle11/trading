"""Regression tests for the confirmed learning-layer defects (lab statistics, analyst explore/rule handling,
shadow board isolation, emit labels and de-dup memory, execution never-executed decisions)."""
from __future__ import annotations

import asyncio
import dataclasses
import random
from types import SimpleNamespace
from typing import ClassVar

import pytest

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.core.models import Contribution, RoundTrip
from bot.learn.lab import MIN_BUCKETS, VariantLab, bucket_test, p_upper_t
from bot.scanners import base as base_mod
from bot.scanners.base import BaseScanner
from bot.scanners.registry import scanner_classes

T0 = 1_700_000_000_000
H = 3_600_000
_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config(None)[0]
    return _CFG


class FakeClock:
    def __init__(self, t=T0):
        self.t = t

    def now_ms(self):
        return self.t

    def mono_ns(self):
        return self.t * 1_000_000

    async def sleep(self, s):
        await asyncio.sleep(0)


class FakeTracker:
    def __init__(self):
        self.tracked = []

    def demoted(self, key, now_ms):
        return False

    def shrink(self, key, prior, now_ms=None):
        return prior

    def track(self, sig, *a, **kw):
        self.tracked.append((sig, kw))


class FakeA(BaseScanner):
    name = "FakeA"
    params = {"z": 2.0, "win": 20}
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {"z": (1.0, 4.0), "win": (5.0, 60.0)}


def make_lab(seed=7):
    tr = FakeTracker()
    lab = VariantLab(cfg(), None, tr, [FakeA], seed=seed)
    live = FakeA(cfg(), None, tr, T0)
    lab.set_live_scanners([live])
    return lab, live


# ------------------------------------------------------------------ lab statistics
def test_student_t_tail():
    assert p_upper_t(2.0, 10) == pytest.approx(0.036694, abs=1e-5)
    assert p_upper_t(1.812461, 10) == pytest.approx(0.05, abs=1e-5)
    assert p_upper_t(-2.0, 10) == pytest.approx(1 - 0.036694, abs=1e-5)
    assert p_upper_t(0.0, 5) == pytest.approx(0.5)


def test_bucket_test_pairs_buckets_and_cancels_shared_noise():
    rng = random.Random(3)
    a, b = {}, {}
    for k in range(40):
        common = rng.gauss(0, 20)                 # market move both variants see in the same bucket
        a[k] = [5.0, 5.0 * (common + 1.0)]
        b[k] = [5.0, 5.0 * common]
    b[99] = [3.0, 0.0]                            # champion-only bucket is ignored
    t, df, agree = bucket_test(a, b)
    assert df == 39 and t > 100 and agree


def test_lab_is_quiet_under_the_null_with_repeated_cycles():
    """Many cycles of pure noise (overlapping signals inside a bucket share one move): few false promotions."""
    promos = 0
    for sim in range(20):
        lab, _ = make_lab(seed=100 + sim)
        rng = random.Random(sim)
        now = T0
        for cyc in range(24):                    # 24 cycles x 30 min = 12 h
            for minute in range(30):
                now += 60_000
                common = rng.gauss(0, 6)           # clustered: every signal this minute shares this move
                for _ in range(3):
                    lab.observe("live", common + rng.gauss(0, 3), now, (now // 600_000) % 2, strategy="FakeA")
                    for vid in list(lab.chal):
                        lab.observe(vid, common + rng.gauss(0, 3), now, (now // 600_000) % 2)
            promos += sum(1 for c in lab.cycle(now) if c["kind"] == "promote")
    assert promos <= 1


def test_each_challenger_is_tested_once():
    lab, _ = make_lab()
    rng = random.Random(5)
    now = T0
    for _ in range(max(lab.min_n, MIN_BUCKETS * 5) + 10):   # one signal per minute, null effect
        now += 60_000
        lab.observe("live", rng.gauss(0, 8), now, 0, strategy="FakeA")
        for vid in list(lab.chal):
            lab.observe(vid, rng.gauss(0, 8), now, 0)
    first = set(lab.chal)
    lab.cycle(now)
    survivors = first & set(lab.chal)
    assert all(lab.chal[v]["passed"] is not None for v in survivors)   # everyone tested once: passed or retired
    assert len(lab.chal) == 3 and lab.wealth < lab.alpha


def test_wealth_refills_and_round_trips():
    lab, _ = make_lab()
    lab.wealth, lab.wealth_ts = 0.0, T0
    lab._refill(T0 + 12 * H)
    assert lab.wealth == pytest.approx(lab.alpha / 2)
    lab._refill(T0 + 72 * H)
    assert lab.wealth == pytest.approx(lab.alpha)
    lab.observe("live", 1.0, T0, 0, strategy="FakeA")
    st = lab.export_state()
    lab2, _ = make_lab(seed=8)
    lab2.import_state(st)
    assert lab2.wealth == lab.wealth and lab2.champ_bk == lab.champ_bk


def test_unscored_params_are_not_tunable():
    bad = ("edge_k", "tp_k", "sl_k", "s1_edge_k", "s2_edge_k", "tp_min")
    for k in scanner_classes():
        if k.__name__ == "RuleScanner":
            continue
        assert not set(k.param_bounds) & set(bad), k.name


# ------------------------------------------------------------------ PerformanceAnalyst
def _rt(net, ts, strategy="MeanReversion", coin="BTC", explore=False):
    cs = (Contribution("s0", strategy, "REVERT", 1, 1.0, 1.0, 1.0, True),)
    r = RoundTrip("p", "i", coin, 1, 1.0, 100, 100, 200, ts - 30_000, ts, 30, net + 3, 3, 0, net,
                  0, 0, 0, 0, 5, -5, "MAKER", "MAKER", "TP", "JOIN", "RANGE", "REVERT", 6, 2, 1, False,
                  True, True, cs)
    return dataclasses.replace(r, explore=explore)


def _analyst():
    from bot.trade.performance import PerformanceAnalyst
    clock = FakeClock()
    ctx = AgentContext(bus=Bus(retained=("perf.weights",)), clock=clock, cfg=cfg(),
                       market=SimpleNamespace(states={}, universe=[]), services={})
    a = PerformanceAnalyst(ctx)
    a._prompt = "x"
    return a, clock


def test_explore_trades_do_not_bench_coins_or_strategies():
    a, clock = _analyst()
    rng = random.Random(1)
    for i in range(80):
        a.on_roundtrip(_rt(-8.0 + rng.gauss(0, 4), clock.t - i * 30_000, explore=True))
    assert a._strategy_samples(clock.t, "recent") == {}
    a._coin_rule(clock.t)
    assert "BTC" not in a.coin_bench and a.coin_addon["BTC"] == 0.0


def test_rule_strategy_bench_release_does_not_crash():
    a, clock = _analyst()
    for i in range(60):
        a.on_roundtrip(_rt(-6.0, clock.t - i * 30_000, strategy="Rule:abc"))
    assert "Rule:abc" not in a._bench_inputs(clock.t)          # the lab governs rules, not the analyst
    a.bench_strategy(clock.t, "Rule:abc", 10, "test")          # even if benched some other way
    a._release_bench(clock.t + 20_000)
    assert "Rule:abc" not in a.bench and "Rule:abc" not in a.probation


# ------------------------------------------------------------------ scanners
class _Ring:
    def __init__(self, buf):
        self.buf = buf

    def __len__(self):
        return len(self.buf)


def test_shadow_lead_lag_does_not_write_live_boards():
    from bot.scanners.lead_lag import LeadLagAgent
    t = T0 // 1000 * 1000
    states = {c: SimpleNamespace(mid_1s=_Ring([(t - 1000, 100.0), (t, 100.5)]), board={})
              for c in ("BTC", "ETH", "SOL")}
    store = SimpleNamespace(states=states, universe=["BTC", "ETH", "SOL"])
    for shadow in (True, False):
        for st in states.values():
            st.board.clear()
        ll = LeadLagAgent(cfg(), store, FakeTracker(), T0)
        ll.shadow = shadow
        ll.pair_stats = lambda coin, L: (1.0, 0.5, 1, 10_000)
        ll._update_c = lambda coin, st, t: None
        ll._step(t)
        assert ("beta_btc" in states["SOL"].board) is (not shadow)


class _Emitter(BaseScanner):
    name = "MeanReversion"
    family = "REVERT"


class _St:
    coin, mid, spread_bps, book_ts, bbo_ts, bid, ask, tick = "BTC", 100.0, 1.0, 0, 0, 99.99, 100.01, 0.01

    def __init__(self, board):
        self.board = board

    def sig(self, h):
        return 5.0

    def board_get(self, key, now_ms, max_age_ms=15_000, default=None):
        v = self.board.get(key)
        return default if v is None or now_ms - v[0] > max_age_ms else v[1]


def test_emit_stamps_labels_and_prunes_groups(monkeypatch):
    tr = FakeTracker()
    sc = _Emitter(cfg(), None, tr, T0)
    st = _St({"trend": (T0, {"dir": 0.8}), "regime": (T0, "TREND_UP")})
    sig = sc.emit(st, T0, 1, 0.5, 3.0, 30, 2000, setup_key="a")
    assert sig.features["trend_rel"] == "with" and sig.features["regime"] == "TREND_UP"
    assert tr.tracked[-1][1]["trend"] == "with"
    monkeypatch.setattr(base_mod, "GROUPS_PRUNE_AT", 50)
    for i in range(200):                                     # per-event setup keys, all expired after 2 s
        sc.emit(st, T0 + 10_000 * (i + 1), 1, 0.5, 3.0, 30, 2000, setup_key=f"e{i}")
    assert len(sc._groups) <= 51


# ------------------------------------------------------------------ execution
def test_stale_or_busy_decision_reports_exec_done():
    from bot.trade.execution import ExecutionAgent
    clock = FakeClock()
    ctx = AgentContext(bus=Bus(), clock=clock, cfg=cfg(), market=SimpleNamespace(states={}, universe=[]),
                       services={})
    e = ExecutionAgent(ctx)
    out = []
    e.publish = lambda topic, msg: out.append((topic, msg))
    it = SimpleNamespace(id="I1", coin="BTC")
    e._on_decision(SimpleNamespace(intent=it, ts=clock.t - 10_000))
    assert out and out[-1][0] == "exec.done" and out[-1][1]["intent_id"] == "I1" and out[-1][1]["filled"] == 0
    e.working["ETH"] = object()
    e._on_decision(SimpleNamespace(intent=SimpleNamespace(id="I2", coin="ETH"), ts=clock.t))
    assert out[-1][1] == {"intent_id": "I2", "coin": "ETH", "reason": "coin_busy", "filled": 0.0, "tactic": None}
