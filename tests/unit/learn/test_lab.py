from __future__ import annotations

import json
import random
import sys
import types
from typing import ClassVar

import pytest

from bot.core.config import load_config
from bot.learn.lab import Stat, VariantLab, benjamini_hochberg, welch_t
from bot.scanners.base import BaseScanner

T0 = 1_700_000_000_000
_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config(None)[0]
    return _CFG


class FakeTracker:
    def demoted(self, key, now_ms):
        return False

    def shrink(self, key, prior):
        return prior

    def track(self, sig):
        pass


class FakeA(BaseScanner):
    name = "FakeA"
    params = {"z": 2.0, "win": 20, "neg": -0.3, "flag": True}
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {"z": (1.0, 4.0), "win": (5.0, 60.0),
                                                              "neg": (-0.6, -0.1)}


class FakeB(BaseScanner):
    name = "FakeB"
    params = {"k": 1.5}
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {"k": (0.5, 3.0)}


class NoBounds(BaseScanner):
    name = "NoBounds"
    params = {"q": 1.0}


def make(seed=19, classes=(FakeA, FakeB, NoBounds)):
    tr = FakeTracker()
    lab = VariantLab(cfg(), None, tr, list(classes), seed=seed)
    live = [k(cfg(), None, tr, T0) for k in classes]
    lab.set_live_scanners(live)
    return lab, {s.name: s for s in live}


def feed(lab, rng, vid_means: dict, champ_means: dict, n=400, sd=8.0):
    for i in range(n):
        ts = T0 + i * 60_000
        half = (ts // 600_000) % 2
        for name, m in champ_means.items():
            lab.observe("live", rng.gauss(m, sd), ts, half, strategy=name)
        for vid, m in vid_means.items():
            lab.observe(vid, rng.gauss(m, sd), ts, half)


def challengers(lab, name):
    return [v for v, c in lab.chal.items() if c["scanner"] == name]


def test_setup_shadows_and_no_bounds():
    lab, live = make()
    assert len(challengers(lab, "FakeA")) == 3 and len(challengers(lab, "FakeB")) == 3
    assert not challengers(lab, "NoBounds")
    for s in lab.shadow_scanners():
        assert s.shadow is True and s.variant_id.startswith(s.name + "#v")
        assert s.start_ms == live[s.name].start_ms
        p = s._p
        assert 1.0 <= p["z"] <= 4.0 and isinstance(p["win"], int) and -0.6 <= p["neg"] <= -0.1 \
            if s.name == "FakeA" else 0.5 <= p["k"] <= 3.0
        assert p != lab.champ[s.name]


def test_planted_challenger_promoted():
    lab, live = make()
    rng = random.Random(1)
    a = challengers(lab, "FakeA")
    good = a[0]
    params = dict(lab.chal[good]["params"])
    feed(lab, rng, {good: 3.0, a[1]: 0.0, a[2]: 0.0}, {"FakeA": 0.0})
    out = lab.cycle(T0 + 400 * 60_000)
    promos = [c for c in out if c["kind"] == "promote"]
    assert len(promos) == 1 and promos[0]["subject"] == "FakeA"
    assert promos[0]["evidence"]["variant"] == good
    assert live["FakeA"]._p == params and lab.champ["FakeA"] == params
    assert good not in lab.chal and len(challengers(lab, "FakeA")) == 3   # respawned around new champion
    assert "FakeA" in lab.probation and lab.skills()[0]["subject"] == "FakeA"


def test_noise_rarely_promotes():
    quiet = 0
    for sim in range(200):
        lab, _ = make(seed=1000 + sim, classes=(FakeA,))
        rng = random.Random(sim)
        feed(lab, rng, {v: 0.0 for v in challengers(lab, "FakeA")}, {"FakeA": 0.0})
        if not any(c["kind"] == "promote" for c in lab.cycle(T0 + 400 * 60_000)):
            quiet += 1
    assert quiet >= 180


def test_rollback_bad_champion():
    lab, live = make(classes=(FakeA,))
    rng = random.Random(2)
    a = challengers(lab, "FakeA")
    before = dict(lab.champ["FakeA"])
    feed(lab, rng, {a[0]: 3.0}, {"FakeA": 0.0})
    now = T0 + 400 * 60_000
    assert any(c["kind"] == "promote" for c in lab.cycle(now))
    assert live["FakeA"]._p != before
    for _ in range(99):
        lab.observe_live("FakeA:mode", rng.gauss(-4.0, 8.0), now)
    assert lab.cycle(now + 1000) == []                       # not enough trades yet
    lab.observe_live("FakeA", -4.0, now)
    out = lab.cycle(now + 2000)                              # rollback runs even inside the cycle gate
    assert [c["kind"] for c in out] == ["rollback"]
    assert live["FakeA"]._p == before and lab.champ["FakeA"] == before
    assert "FakeA" not in lab.probation


def test_export_import_round_trip():
    lab, live = make()
    rng = random.Random(3)
    a = challengers(lab, "FakeA")
    feed(lab, rng, {a[0]: 3.0, challengers(lab, "FakeB")[0]: 0.5}, {"FakeA": 0.0, "FakeB": 0.0})
    lab.cycle(T0 + 400 * 60_000)
    lab.observe_live("FakeA", 1.0, T0)
    state = json.loads(json.dumps(lab.export_state()))
    lab2, live2 = make(seed=99)
    lab2.import_state(state)
    assert lab2.champ == lab.champ and live2["FakeA"]._p == live["FakeA"]._p
    assert set(lab2.chal) == set(lab.chal)
    for v, c in lab.chal.items():
        assert lab2.chal[v]["params"] == c["params"] and lab2.chal[v]["stat"].h == c["stat"].h
    assert lab2.probation["FakeA"]["stat"].n == 1 and lab2.counter == lab.counter
    assert lab2.export_state() == state
    # import before set_live_scanners also reaches the live scanners
    lab3 = VariantLab(cfg(), None, FakeTracker(), [FakeA, FakeB], seed=5)
    lab3.import_state(state)
    fresh = FakeA(cfg(), None, FakeTracker(), T0)
    lab3.set_live_scanners([fresh])
    assert fresh._p == lab.champ["FakeA"]


def test_add_challenger_validation():
    lab, _ = make()
    assert lab.add_challenger("FakeA", {"z": 9.0}, "strategist", T0) is None       # out of bounds
    assert lab.add_challenger("FakeA", {"flag": False}, "strategist", T0) is None  # not tunable
    assert lab.add_challenger("FakeA", {"z": float("nan")}, "strategist", T0) is None
    assert lab.add_challenger("NoBounds", {"q": 2.0}, "strategist", T0) is None
    assert lab.add_challenger("Nope", {"z": 2.0}, "strategist", T0) is None
    assert lab.add_challenger("FakeA", {"z": 2.0}, "strategist", T0) is None       # same as champion
    vid = lab.add_challenger("FakeA", {"z": 3.1, "win": 30.4}, "strategist", T0)
    assert vid == "FakeA#v4" and lab.chal[vid]["params"]["win"] == 30
    assert lab.chal[vid]["inst"]._p["z"] == 3.1


def test_stats_helpers():
    assert benjamini_hochberg([0.001, 0.04, 0.03, 0.5], 0.05) == [True, False, False, False]
    assert benjamini_hochberg([0.01, 0.02, 0.03], 0.05) == [True, True, True]
    a, b = Stat(), Stat()
    for i in range(100):
        a.add(1.0 + (i % 2), i % 2)
        b.add(0.0 + (i % 2), i % 2)
    assert welch_t(a, b) > 5 and a.n == 100


@pytest.fixture
def fake_rules(monkeypatch):
    mod = types.ModuleType("bot.scanners.rule_scanner")

    def validate_rule(rule):
        ok = isinstance(rule, dict) and bool(rule.get("id")) and rule.get("side") in (1, -1)
        return ok, ([] if ok else ["bad rule"])

    class RuleScanner(BaseScanner):
        name = "Rule"

        def __init__(self, cfg_, store, tracker, now_ms, rule):
            super().__init__(cfg_, store, tracker, now_ms)
            self.rule = rule
            self.name = f"Rule:{rule['id']}"

    mod.validate_rule, mod.RuleScanner = validate_rule, RuleScanner
    monkeypatch.setitem(sys.modules, "bot.scanners.rule_scanner", mod)
    return mod


def test_rules_go_live_and_retire(fake_rules):
    lab, _ = make(classes=(FakeA,))
    assert lab.add_rule({"id": "x"}, "strategist", T0) is None
    good = lab.add_rule({"id": "g1", "side": 1}, "strategist", T0)
    bad = lab.add_rule({"id": "b1", "side": -1}, "strategist", T0)
    assert good == "Rule:g1" and lab.add_rule({"id": "g1", "side": 1}, "strategist", T0) is None
    assert {s.variant_id for s in lab.shadow_scanners() if s.name.startswith("Rule:")} == {"Rule:g1", "Rule:b1"}
    rng = random.Random(4)
    feed(lab, rng, {good: 3.0, bad: -1.0}, {})
    out = lab.cycle(T0 + 400 * 60_000)
    kinds = {c["subject"]: c["kind"] for c in out}
    assert kinds == {"Rule:g1": "rule_live", "Rule:b1": "rule_retired"}
    extra = lab.live_extra_scanners()
    assert len(extra) == 1 and extra[0].shadow is False and extra[0].variant_id == "live"
    state = json.loads(json.dumps(lab.export_state()))
    lab2, _ = make(classes=(FakeA,))
    lab2.import_state(state)
    assert [s.name for s in lab2.live_extra_scanners()] == ["Rule:g1"]
    for _ in range(100):
        lab.observe_live("Rule:g1:", -5.0 + rng.gauss(0, 1), T0)
    assert [c["kind"] for c in lab.cycle(T0 + 401 * 60_000)] == ["rollback"]
    assert lab.live_extra_scanners() == []
