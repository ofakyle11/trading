"""SignalAggregator learning-profile behaviour: explore admission, EdgeBook scoring, exit profiles."""
import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.core.models import RoundTrip, Signal
from bot.learn.edgebook import cell_key
from bot.trade.aggregator import SignalAggregator

T0 = 1_700_000_000_000


class FakeClock:
    def __init__(self, t=T0):
        self.t = t

    def now_ms(self):
        return self.t

    def mono_ns(self):
        return self.t * 1_000_000

    async def sleep(self, s):
        await asyncio.sleep(0)


class FakeState:
    mid = 100.0
    spread_bps = 1.0
    half_spread_bps = 0.5
    sigma_1m_bps = 8.0
    status = "OK"

    def sig(self, h):
        return math.sqrt(h)

    def board_get(self, key, now, max_age_ms=15_000, default=None):
        return default


class FakeEdgeBook:
    def __init__(self, mean=2.0, sd=1.5):
        self.mean, self.sd = mean, sd
        self.calls, self.trades = [], []

    def predict(self, strategy, mode, family, coin, regime, trend, claimed_bps, now_ms):
        self.calls.append((strategy, mode, family, coin, regime, trend, claimed_bps))
        return self.mean, self.sd, 10.0

    def trade_stats(self, cell, now_ms):
        return 1.0, 6.0, 500.0, 0.95

    def observe_trade(self, cell, net, now_ms):
        self.trades.append((cell, net))


class FakeExits:
    def __init__(self, profile):
        self.profile, self.obs = profile, []

    def choose(self, family, explore, now_ms):
        return self.profile

    def observe(self, family, profile, net, now_ms):
        self.obs.append((family, profile, net))


class FakeAlloc:
    def __init__(self, admit=True, usd=300.0):
        self.admit, self.usd, self.calls = admit, usd, []

    def explore_admit(self, mean, sd, theta):
        self.calls.append((mean, sd, theta))
        return self.admit

    def size_usd(self, base, p, n, recent):
        return max(base, self.usd)


class FakeLab:
    def __init__(self):
        self.obs = []

    def observe_live(self, strategy, net, now_ms):
        self.obs.append((strategy, round(net, 6)))


def make(services=None, warm=True):
    cfg, _ = load_config()
    clock = FakeClock()
    market = SimpleNamespace(states={"BTC": FakeState()}, universe=["BTC"], sigma_median=lambda: 8.0)
    ctx = AgentContext(bus=Bus(), clock=clock, cfg=cfg, market=market, services=dict(services or {}))
    a = SignalAggregator(ctx)
    if warm:
        clock.t += (cfg.aggregator.controller.warmup_s + 1) * 1000
    a.out = []
    a.publish = lambda topic, msg: a.out.append((topic, msg))
    a.risk = SimpleNamespace(ts=clock.t, state="NORMAL", coin_halts={}, size_mult=1.0, threshold_addon_bps=0.0)
    return a, clock


def sig(clock, edge, sid="s1", strategy="MeanReversion", family="REVERT", horizon=30.0, role="primary"):
    return Signal(sid, clock.t, "BTC", 1, 1.0, edge, horizon, 5000, strategy, family, role=role, mode="a")


def entry(a, clock, *signals):
    for s in signals:
        a._handle("signal", s)
    a._evaluate("BTC", clock.t)
    ents = [m for t, m in a.out if t == "intent" and m.kind == "ENTRY"]
    return ents[-1] if ents else None


def roundtrip(intent_id, net):
    return RoundTrip("p", intent_id, "BTC", 1, 1.0, 100, 100, 200, T0, T0 + 30_000, 30, net + 3, 3, 0, net,
                     0, 0, 0, 0, 5, -5, "MAKER", "MAKER", "TP", "JOIN", "RANGE", "REVERT", 6, 2, 1, False,
                     True, True, ())


# ------------------------------------------------------------------ A: negative theta, explore tagging
def test_negative_theta_admits_explore_trade_tagged():
    a, clock = make()
    a.ctrl.theta = -8.0
    it = entry(a, clock, sig(clock, 5.0))           # E_gross 3 -> E_net about -1.8 < min_e_net 0.25
    assert it is not None and it.explore
    assert it.e_net_bps < a.min_e
    assert it.notional_usd == pytest.approx(max(a.cfg.account.base_notional_usd, a.cfg.aggregator.sizing.notional_usd[0]))
    assert a.counts["explore_admits"] == 1 and a.counts["fill_in"] == 1


def test_explore_rejected_above_theta_and_in_warmup():
    a, clock = make()
    a.ctrl.theta = 0.0                              # E_net < theta and no allocator -> plain test rejects
    assert entry(a, clock, sig(clock, 5.0)) is None
    assert a.counts["explore_rejects"] == 1
    b, clock_b = make(warm=False)
    b.ctrl.theta = -8.0
    assert entry(b, clock_b, sig(clock_b, 5.0)) is None
    assert b.counts["explore_warmup"] == 1


def test_allocator_thompson_decides_explore():
    alloc = FakeAlloc(admit=False)
    a, clock = make({"allocator": alloc})
    a.ctrl.theta = -8.0
    assert entry(a, clock, sig(clock, 5.0)) is None
    assert a.counts["explore_rejects"] == 1
    mean, sd, theta = alloc.calls[0]
    assert sd == 6.0 and theta == -8.0 and mean < 0      # no edgebook -> fallback sd 6.0


def test_proven_trade_not_explore_and_allocator_sizes():
    a, clock = make({"allocator": FakeAlloc(usd=300.0), "edgebook": FakeEdgeBook(mean=10.0)})
    it = entry(a, clock, sig(clock, 10.0))
    assert it is not None and not it.explore and it.e_net_bps >= a.min_e
    b, clock_b = make()
    it_b = entry(b, clock_b, sig(clock_b, 10.0))      # old formula, base notional
    assert it_b is not None and not it_b.explore
    assert it.notional_usd > it_b.notional_usd


# ------------------------------------------------------------------ B: edgebook
def test_edgebook_missing_or_disabled_keeps_old_formula():
    a, clock = make()
    a.ctrl.theta = -8.0
    old = entry(a, clock, sig(clock, 5.0))
    assert old.e_gross_bps == pytest.approx(5.0 * 0.6)   # min(edge, cap) * kappa * w
    eb = FakeEdgeBook(mean=2.0)
    b, clock_b = make({"edgebook": eb})
    b.learn_on = False
    b.ctrl.theta = -8.0
    assert entry(b, clock_b, sig(clock_b, 5.0)).e_gross_bps == pytest.approx(3.0)
    assert eb.calls == []


def test_edgebook_prediction_replaces_edge():
    eb = FakeEdgeBook(mean=2.0)
    a, clock = make({"edgebook": eb})
    a.ctrl.theta = -8.0
    it = entry(a, clock, sig(clock, 5.0))
    assert it.e_gross_bps == pytest.approx(2.0)          # predicted mean * w (1.0)
    assert eb.calls[0] == ("MeanReversion", "a", "REVERT", "BTC", "", "flat", 5.0)
    eb.mean = -1.0                                      # predicted loser without a sampler: no vote, no trade
    c, clock_c = make({"edgebook": eb})
    c.ctrl.theta = -8.0
    assert entry(c, clock_c, sig(clock_c, 5.0)) is None
    assert c.counts["edgebook_veto"] == 1


class SamplingEdgeBook(FakeEdgeBook):
    def __init__(self, mean, draws):
        super().__init__(mean=mean)
        self.draws = list(draws)

    def sample(self, *args):
        return self.draws.pop(0)


def test_negative_prediction_gets_one_cached_thompson_draw():
    eb = SamplingEdgeBook(mean=-0.2, draws=[1.5])        # posterior draw > 0: the signal votes (explore)
    a, clock = make({"edgebook": eb})
    a.ctrl.theta = -8.0
    it = entry(a, clock, sig(clock, 5.0))
    assert it is not None and it.explore and it.e_gross_bps == pytest.approx(1.5)
    assert a.counts["edgebook_thompson"] == 1
    eb2 = SamplingEdgeBook(mean=-0.2, draws=[-0.5, 3.0])  # first draw vetoes; re-evaluation must not re-roll
    b, clock_b = make({"edgebook": eb2})
    b.ctrl.theta = -8.0
    s = sig(clock_b, 5.0)
    assert entry(b, clock_b, s) is None
    clock_b.t += 100
    b._evaluate("BTC", clock_b.t)
    assert not [m for t, m in b.out if t == "intent" and m.kind == "ENTRY"]
    assert b.counts["edgebook_veto"] == 1 and eb2.draws == [3.0]


def test_cell_labels_come_from_signal():
    eb = FakeEdgeBook(mean=2.0)
    a, clock = make({"edgebook": eb})
    a.ctrl.theta = -8.0
    s = sig(clock, 5.0)
    s.features.update(regime="TREND_UP", trend_rel="with")
    a._handle("signal", s)
    a._evaluate("BTC", clock.t)
    assert eb.calls[0][4:6] == ("TREND_UP", "with")


def test_lost_decision_and_unexecuted_approval_expire():
    a, clock = make()
    a.publish = lambda topic, msg: a.out.__setitem__(slice(None), [(topic, msg)])   # keep only the last message
    a.ctrl.theta = -8.0
    assert entry(a, clock, sig(clock, 5.0)) is not None
    assert "BTC" in a.pending_decision                   # Risk never answers
    clock.t += 1000
    assert entry(a, clock, sig(clock, 5.0, "s2")) is None
    clock.t += 1500                                      # past the decision timeout: free again
    it = entry(a, clock, sig(clock, 5.0, "s3"))
    assert it is not None and a.counts["decision_timeout"] == 1
    a._handle("intent.decision", SimpleNamespace(intent=it, intent_id=it.id, approved=True, reason=""))
    assert a.busy["BTC"] == it.id                        # approved, but Execution never runs it
    clock.t += 20_000
    assert entry(a, clock, sig(clock, 5.0, "s4")) is None
    clock.t += 11_000
    a.risk.ts = clock.t                                  # keep the fake risk state fresh
    assert entry(a, clock, sig(clock, 5.0, "s5")) is not None and a.counts["busy_expired"] == 1
    # an open position keeps the coin busy
    a.pending_decision.clear()
    a._handle("position", SimpleNamespace(coin="BTC", intent_id="I1", status="OPEN", opened_ts=clock.t))
    clock.t += 60_000
    assert entry(a, clock, sig(clock, 5.0, "s6")) is None and "BTC" in a.busy


# ------------------------------------------------------------------ D/E: exit profiles and roundtrip feedback
def _tp_sl_hold(profile):
    a, clock = make({"exits": FakeExits(profile)})
    a.ctrl.theta = -8.0
    it = entry(a, clock, sig(clock, 5.0))
    return it.tp_bps, it.sl_bps, it.max_hold_s, a


def test_exit_profile_multipliers_applied_and_clamped():
    tp0, sl0, h0, _ = _tp_sl_hold("base")
    assert (tp0, sl0, h0) == (pytest.approx(math.sqrt(30), abs=1e-3), pytest.approx(1.2 * math.sqrt(30), abs=1e-3), 45)
    tp, sl, h, a = _tp_sl_hold("wide")
    assert tp == pytest.approx(tp0 * 1.4, abs=2e-3) and sl == pytest.approx(sl0 * 1.2, abs=2e-3)
    assert h == pytest.approx(h0 * 1.3)
    assert a.counts["profile_wide"] == 1
    tp, sl, h, _ = _tp_sl_hold("quick")              # 0.6x falls under the clamps
    c = a.cfg.aggregator
    assert tp == c.tp.min_bps and sl == max(c.sl.min_bps, c.sl.spread_mult * 1.0 + c.sl.spread_add_bps)
    assert h == pytest.approx(45 * 0.4)
    tp, sl, h, _ = _tp_sl_hold("bogus")              # unknown profile -> base
    assert (tp, sl, h) == (tp0, sl0, h0)


def test_roundtrip_feeds_exits_edgebook_lab():
    ex, eb, lab = FakeExits("tight"), FakeEdgeBook(mean=4.0), FakeLab()
    a, clock = make({"exits": ex, "edgebook": eb, "lab": lab})
    a.ctrl.theta = -8.0
    it = entry(a, clock, sig(clock, 5.0, "s1"), sig(clock, 5.0, "s2", strategy="Vwap"))
    assert it is not None
    a._handle("roundtrip", roundtrip(it.id, 4.0))
    assert ex.obs == [("REVERT", "tight", 4.0)]
    cell = cell_key("MeanReversion", "a", "BTC", "", "flat")
    if it.explore:
        assert eb.trades == [(cell, 4.0)]
    else:                                                # proven trades also feed the pooled sizing key
        assert eb.trades == [(cell, 4.0), ("size|MeanReversion:a", 4.0)]
    shares = {s: n for s, n in lab.obs}
    assert set(shares) == {"MeanReversion", "Vwap"} and sum(shares.values()) == pytest.approx(4.0, abs=1e-4)
    n_trades = len(eb.trades)
    a._handle("roundtrip", roundtrip(it.id, 4.0))       # second report of the same intent is ignored
    assert len(ex.obs) == 1
    a._handle("roundtrip", roundtrip("unknown", 1.0))  # no services, no crash
    assert len(eb.trades) == n_trades


# ------------------------------------------------------------------ F: persistence
def test_export_import_state():
    a, _ = make()
    a.ctrl.theta, a.ctrl.e_prev, a.pi["BTC"] = 2.5, 0.2, 0.6
    d = json.loads(json.dumps(a.export_state()))
    b, _ = make()
    b.import_state(d)
    assert (b.ctrl.theta, b.ctrl.e_prev, b.pi["BTC"]) == (2.5, 0.2, 0.6)
    b.import_state({"theta": -100.0})               # clamped to threshold_floor_bps
    assert b.ctrl.theta == b.ctrl.floor
    b.import_state({"theta": 1e9, "e_prev": float("nan"), "pi": {"ETH": "x", "SOL": 2.0}})
    assert b.ctrl.theta == b.ctrl.max and b.ctrl.e_prev == 0.2 and "ETH" not in b.pi and b.pi["SOL"] == 1.0
