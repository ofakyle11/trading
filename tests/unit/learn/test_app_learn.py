"""App wiring of the learning layer: services, tracker listener, persistence, lab cycle, degradation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bot.app import App
from bot.core.config import load_config


def make_app(tmp_path, *sets):
    cfg = load_config(None, [f"run.data_dir={tmp_path.as_posix()}", *sets])[0]
    app = App(cfg, "testhash", run_id="run-test")
    app.build()
    sent: list[tuple[str, object]] = []
    real = app.bus.publish

    def publish(topic, msg):
        sent.append((topic, msg))
        return real(topic, msg)
    app.bus.publish = publish
    app.sent = sent
    return app


def outcome(**kw):
    o = {"signal_id": "S1", "ts": 0, "strategy": "OrderBookImbalance", "mode": "", "family": "MICRO", "variant": "live",
         "shadow": False, "coin": "BTC", "side": 1, "claimed_bps": 5.0, "horizon_s": 30.0,
         "realised_half_bps": 1.0, "realised_bps": 3.0, "realised_double_bps": 4.0, "touch_fill": None,
         "regime": "", "trend": "with"}
    o.update(kw)
    return o


def test_build_wires_services_and_strategist(tmp_path):
    app = make_app(tmp_path)
    for k in ("brain", "edgebook", "allocator", "exits"):
        assert app.ctx.services.get(k) is not None, k
    assert "Strategist" in app.factories
    sched = app._make_scheduler()
    lab = app.ctx.services.get("lab")
    assert lab is not None and app.lab is lab
    assert app.tracker is sched.scanners[0].tracker
    assert app._on_outcome in app.tracker.listeners
    assert lab.live and set(lab.live) == {s.name for s in sched.scanners}
    # a scheduler restart keeps one tracker and one lab, and re-points the lab at the new live scanners
    sched2 = app._make_scheduler()
    assert app.ctx.services["lab"] is lab
    assert all(s.tracker is app.tracker for s in sched2.scanners)
    assert app.tracker.listeners.count(app._on_outcome) == 1
    assert lab.live[sched2.scanners[0].name] is sched2.scanners[0]
    app.brain.close()


def test_learning_disabled_builds_nothing(tmp_path):
    app = make_app(tmp_path, "learn.enabled=false")
    assert app.brain is None and "Strategist" not in app.factories
    app._make_scheduler()
    assert all(app.ctx.services.get(k) is None for k in ("brain", "edgebook", "allocator", "exits", "lab"))


def test_outcome_listener_feeds_learners_and_publishes(tmp_path):
    app = make_app(tmp_path)
    app._make_scheduler()
    app.bus.publish("regime", SimpleNamespace(coins={"BTC": SimpleNamespace(regime="RANGE")}))
    eb, lab = app.ctx.services["edgebook"], app.lab
    before = eb.predict("OrderBookImbalance", "", "MICRO", "BTC", "RANGE", "with", 5.0, app.clock.now_ms())
    for _ in range(40):
        app._on_outcome(outcome(realised_bps=9.0))
    after = eb.predict("OrderBookImbalance", "", "MICRO", "BTC", "RANGE", "with", 5.0, app.clock.now_ms())
    assert after[2] > before[2] and after[0] > before[0]
    assert lab.champ_stats["OrderBookImbalance"].n == 40
    pubs = [m for t, m in app.sent if t == "signal.outcome"]
    assert len(pubs) == 40 and pubs[0]["regime"] == "RANGE"
    # shadow outcome: scored on its variant, not in the edgebook
    vid = next(v for v, c in lab.chal.items() if c["scanner"] == "OrderBookImbalance")
    n_eff = eb.predict("OrderBookImbalance", "", "MICRO", "BTC", "RANGE", "with", 5.0, app.clock.now_ms())[2]
    app._on_outcome(outcome(variant=vid, shadow=True, realised_bps=2.0))
    assert lab.chal[vid]["stat"].n == 1
    assert eb.predict("OrderBookImbalance", "", "MICRO", "BTC", "RANGE", "with", 5.0, app.clock.now_ms())[2] == pytest.approx(n_eff)
    # a broken learner never stops the publish
    app.ctx.services["edgebook"] = SimpleNamespace(observe_signal=lambda *a: 1 / 0)
    app._on_outcome(outcome())
    assert [t for t, _ in app.sent].count("signal.outcome") == 42
    app.brain.close()


def test_state_survives_restart(tmp_path):
    app = make_app(tmp_path)
    app._make_scheduler()
    for _ in range(30):
        app._on_outcome(outcome(realised_bps=7.0))
    now = app.clock.now_ms()
    want = app.ctx.services["edgebook"].predict("OrderBookImbalance", "", "MICRO", "BTC", "", "with", 5.0, now)
    champ_n = app.lab.champ_stats["OrderBookImbalance"].n
    app.save_brain()
    app.brain.close()

    app2 = make_app(tmp_path)
    assert {"edgebook", "allocator", "exits"} <= set(app2.restored)
    got = app2.ctx.services["edgebook"].predict("OrderBookImbalance", "", "MICRO", "BTC", "", "with", 5.0, now)
    assert got == pytest.approx(want)
    app2._make_scheduler()
    assert "lab" in app2.restored and app2.lab.champ_stats["OrderBookImbalance"].n == champ_n
    app2.brain.close()


class FakeAgent:
    def __init__(self):
        self.state_v = 0

    def export_state(self):
        return {"v": self.state_v}

    def import_state(self, d):
        self.state_v = d["v"]


def test_restoring_factory_uses_brain_then_previous_instance(tmp_path):
    app = make_app(tmp_path)
    app.brain.save("aggregator", {"v": 7}, 0)
    build = app._restoring("Aggregator", "aggregator", FakeAgent)
    a = build()
    assert a.state_v == 7
    app.agents["Aggregator"] = a
    a.state_v = 9
    b = build()                       # Supervisor restart: state comes from the instance it replaces
    assert b.state_v == 9
    app.agents["Aggregator"] = b
    app.save_brain()
    assert app.brain.load("aggregator") == {"v": 9}
    app.brain.close()


def test_lab_cycle_publishes_changes(tmp_path):
    app = make_app(tmp_path)
    app._make_scheduler()
    ch = {"ts": 1, "source": "lab", "kind": "promote", "subject": "OrderBookImbalance", "before": {}, "after": {}, "evidence": {}}
    app.lab.cycle = lambda now: [ch]
    assert app.lab_cycle(5) == [ch]
    assert ("learn.change", ch) in app.sent
    app.brain.close()


def test_broken_learner_degrades(tmp_path, monkeypatch):
    import bot.learn.edgebook as eb_mod
    import bot.learn.lab as lab_mod

    def boom(*a, **k):
        raise RuntimeError("nope")
    monkeypatch.setattr(eb_mod, "EdgeBook", boom)
    monkeypatch.setattr(lab_mod, "VariantLab", boom)
    app = make_app(tmp_path)
    assert app.ctx.services.get("edgebook") is None and app.ctx.services.get("allocator") is not None
    sched = app._make_scheduler()
    assert app.lab is None and sched.scanners
    app._on_outcome(outcome())
    assert [t for t, _ in app.sent] == ["signal.outcome"]
    app.brain.close()
