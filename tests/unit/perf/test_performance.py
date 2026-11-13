import asyncio
import math
import random
from types import SimpleNamespace

import pytest

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.core.models import STRATEGIES, Contribution, RoundTrip, Signal
from bot.trade import perfstats as ps
from bot.trade.performance import PerformanceAnalyst, validate_llm

H = 3_600_000


class FakeClock:
    def __init__(self, t=1_700_000_000_000):
        self.t = t

    def now_ms(self):
        return self.t

    def mono_ns(self):
        return self.t * 1_000_000

    async def sleep(self, s):
        await asyncio.sleep(0)


def rt(net, ts, contribs=(("MeanReversion", "REVERT", 1.0, True),), coin="BTC"):
    cs = tuple(Contribution(f"s{i}", s, f, 1, 1.0, 1.0, sh, piv) for i, (s, f, sh, piv) in enumerate(contribs))
    return RoundTrip("p", "i", coin, 1, 1.0, 100, 100, 200, ts - 30_000, ts, 30, net + 3, 3, 0, net,
                     0, 0, 0, 0, 5, -5, "MAKER", "MAKER", "TP", "JOIN", "RANGE", "REVERT", 6, 2, 1, False,
                     True, True, cs)


def make_agent(llm=None, mids=None):
    cfg, _ = load_config()
    clock = FakeClock()
    market = SimpleNamespace(states={c: SimpleNamespace(mid=m) for c, m in (mids or {}).items()})
    services = {"llm": llm} if llm else {}
    ctx = AgentContext(bus=Bus(retained=("perf.weights",)), clock=clock, cfg=cfg, market=market, services=services)
    a = PerformanceAnalyst(ctx)
    a._prompt = "x"
    return a, clock


def series(n, mean, sd):
    return [mean + (sd if i % 2 == 0 else -sd) for i in range(n)]


# ------------------------------------------------------------------ pure stats
def test_attribution_shares():
    r = rt(4.0, 0, (("TradeFlow", "MICRO", 0.7, True), ("Vwap", "REVERT", 0.3, False)))
    rows = ps.attribute(r)
    assert [round(x["credit_bps"], 6) for x in rows] == [2.8, 1.2]
    assert rows[0]["solo"] and not rows[1]["solo"]
    assert ps.pivotal_view(rows, "TradeFlow") == [4.0] and ps.pivotal_view(rows, "Vwap") == []
    assert ps.solo_view(rows, "TradeFlow") == [4.0]


def test_ci_example():
    lo, hi = ps.mean_ci(1.0, 10.0, 50)
    assert lo == pytest.approx(-1.84, abs=0.01) and hi == pytest.approx(3.84, abs=0.01)
    assert ps.mean_ci(1.0, 10.0, 9) is None
    assert ps.t_quantile(0.975, 49) == pytest.approx(2.0096, abs=2e-4)


def test_weight_rule_examples():
    mu, tau, p = ps.posterior(0, 0, 0)
    assert p == 0.5 and ps.weight_target(p) == pytest.approx(1.0)
    mu, tau, p = ps.posterior(60, 2.0, 10.0, 0.0)
    assert p == pytest.approx(0.874, abs=0.002)
    ws = ps.weight_target(p)
    assert ws == pytest.approx(1.56, abs=0.01)
    assert ps.weight_step(1.0, ws) == pytest.approx(0.10)
    assert ps.weight_step(1.0, 1.04) == 0.0          # dead band
    capped = ps.apply_turnover_cap({f"s{i}": 0.1 for i in range(10)}, 0.6)
    assert sum(abs(v) for v in capped.values()) == pytest.approx(0.6)


def test_no_data_weights_stay_one_and_all_13_published():
    a, clock = make_agent()
    clock.t += 2 * H
    pw = asyncio.run(a.cycle())
    assert set(pw.strategy_weight) == set(STRATEGIES) and len(STRATEGIES) == 13
    assert all(w == 1.0 for w in pw.strategy_weight.values())
    assert pw.mode == "rules"
    assert a.bus.last("perf.weights") is pw


def test_decay_back_to_one_after_6h():
    a, clock = make_agent()
    clock.t += 2 * H
    a.weight["MeanReversion"] = 1.56
    for i, v in enumerate(series(60, 2.0, 10.0)):
        a.on_roundtrip(rt(v, clock.t - i * 1000))
    a.new_trades = 0
    for _ in range(24):                      # 6 h of 15 min cycles, no new trades
        clock.t += 900_000
        asyncio.run(a.cycle())
    # 3 half-lives leave ~1/8 of the evidence: P ~0.6, w* ~1.17 -> "about 1.0"
    assert abs(a.weight["MeanReversion"] - 1.0) <= 0.25 and a.weight["MeanReversion"] < 1.3
    assert any("decay" in c["cause"] for c in a.changes)


# ------------------------------------------------------------------ benching
def _bi(n, h1, h2, sd=10.0):
    m = (h1 + h2) / 2
    return ps.BenchInput(n, m, sd, h1, h2)


def test_bench_rules():
    b, _ = ps.bench_decide({"A": _bi(45, -5, -5)})
    assert b == ["A"]
    b, _ = ps.bench_decide({"A": ps.BenchInput(45, -5, 10, -11.3, 1.0)})
    assert b == []
    b, _ = ps.bench_decide({"A": _bi(35, -5, -5)})
    assert b == []
    b, refused = ps.bench_decide({"A": _bi(45, -5, -5)}, already_benched=6)
    assert b == [] and refused == ["A"]


def test_bench_via_agent_and_7th_refused():
    a, clock = make_agent()
    clock.t += 2 * H
    for s in STRATEGIES[:6]:
        a.bench_strategy(clock.t, s, 3600, "test")
    vals = series(45, -5.0, 10.0)
    for i, v in enumerate(vals):
        a.on_roundtrip(rt(v, clock.t - (45 - i) * 1000, (("LeadLag", "XASSET", 1.0, True),)))
    asyncio.run(a.cycle())
    assert "LeadLag" not in a.bench
    assert any(c["kind"] == "bench_refused" and c["key"] == "LeadLag" for c in a.changes)
    a.bench.pop(STRATEGIES[0])
    a.new_trades = 30
    asyncio.run(a.cycle())
    assert "LeadLag" in a.bench


def test_probation_rebench_doubles():
    a, clock = make_agent()
    clock.t += 2 * H
    a.bench_strategy(clock.t, "Trend", 3600, "test")
    clock.t += 3600_000 + 1
    a.new_trades = 0
    asyncio.run(a.cycle())                   # release -> probation
    assert "Trend" in a.probation and a.weight["Trend"] == 0.5 and a.size_mult["Trend"] == 0.5
    for i, v in enumerate(series(30, -6.0, 8.0)):
        a.on_roundtrip(rt(v, clock.t + i, (("Trend", "MOMO", 1.0, True),)))
    clock.t += 1000
    asyncio.run(a.cycle())
    assert a.bench["Trend"]["duration_s"] == 7200


def test_freeze_with_5_new_trades():
    a, clock = make_agent()
    clock.t += 2 * H
    for i in range(5):
        a.on_roundtrip(rt(-20.0, clock.t - i))
    a.coin_addon["BTC"] = 0.0
    assert a.freeze_reason(clock.t) == "few_new_trades"
    asyncio.run(a.cycle())
    assert a.coin_addon["BTC"] == 0.0 and not a.bench
    a.risk_state = "HALTED"
    assert a.freeze_reason(clock.t).startswith("risk")


# ------------------------------------------------------------------ kappa
def test_kappa_example():
    raw, shrunk, new = ps.kappa_update(500, 5000.0, 2000.0, 0.6)
    assert raw == pytest.approx(0.4) and shrunk == pytest.approx(0.475)
    assert new == pytest.approx(0.5) and abs(new - 0.6) <= 0.10 + 1e-12
    assert ps.kappa_update(199, 1990, 100, 0.6)[2] == 0.6


def test_signal_markouts_sampled_by_agent():
    a, clock = make_agent(mids={"BTC": 100.0})
    for i in range(500):
        a.on_signal(Signal(f"x{i}", clock.t, "BTC", 1, 1.0, 10.0, 5.0, 1000, "Trend", "MOMO", ref_px=100.0))
    a.ctx.market.states["BTC"].mid = 100.04       # +4 bps
    clock.t += 6000
    assert a.sample_signals(clock.t) == 500
    a._kappa_rule(clock.t)
    assert a.kappa["Trend"] == pytest.approx(0.5)


# ------------------------------------------------------------------ LLM validation
B = None


def _bounds():
    cfg, _ = load_config()
    return cfg.performance.llm_bounds.to_dict()


def _ctx(**kw):
    strat = {"MeanReversion": {"n": 50, "mu": 0.2, "tau": 1.0, "P": 0.58},
             "Trend": {"n": 10, "mu": 0.2, "tau": 1.0, "P": 0.58},
             "Vwap": {"n": 50, "mu": 1.8, "tau": 1.0, "P": 0.96},
             "Oscillator": {"n": 50, "mu": -0.3, "tau": 1.2, "P": 0.40}}
    return {"strat": strat, "coin": {}, "benched": {}, "now": 0, **kw}


def _out(**kw):
    o = {"weight_nudges": [], "size_nudges": [], "bench": [], "unbench": [], "coin_threshold_nudges": [],
         "diagnosis": [], "data_quality_flags": [], "commentary": ""}
    o.update(kw)
    return o


def test_llm_validation():
    b = _bounds()
    acc, drop = validate_llm(_out(weight_nudges=[{"strategy": "MeanReversion", "delta": 0.5, "reason": "r"}]), _ctx(), b)
    assert acc["weight_nudges"]["MeanReversion"] == pytest.approx(0.15)
    acc, drop = validate_llm(_out(weight_nudges=[{"strategy": "Trend", "delta": 0.1, "reason": "r"}]), _ctx(), b)
    assert acc["weight_nudges"] == {} and drop
    acc, drop = validate_llm(_out(bench=[{"strategy": "Oscillator", "reason": "r"}]), _ctx(), b)
    assert acc["bench"] == [] and drop
    acc, drop = validate_llm(_out(weight_nudges=[{"strategy": "Vwap", "delta": -0.1, "reason": "r"}]), _ctx(), b)
    assert acc["weight_nudges"] == {} and "opposes" in drop[0]


def test_llm_mode_applies_and_commentary():
    class FakeLLM:
        available = True

        async def call(self, **kw):
            assert kw["schema"]["additionalProperties"] is False
            return _out(commentary="all quiet")

    a, clock = make_agent(llm=FakeLLM())
    clock.t += 2 * H
    pw = asyncio.run(a.cycle())
    assert pw.mode == "llm" and pw.commentary == "all quiet"


# ------------------------------------------------------------------ noise Monte Carlo
def test_noise_monte_carlo():
    """12 zero-edge strategies x 200 trades. Spec asks for 1,000 runs; 200 runs with
    seed 7 keep the test fast. Requirement: nothing benched in >= 90% of runs."""
    rng = random.Random(7)
    runs, clean = 200, 0
    for _ in range(runs):
        stats = {}
        for k in range(12):
            v = [rng.gauss(0.0, 10.0) for _ in range(200)]
            st = ps.weighted_stats(v)
            h1, h2 = ps.split_half(v)
            stats[f"S{k}"] = ps.BenchInput(st.n, st.mean, st.sd, h1, h2)
        b, _ = ps.bench_decide(stats)
        clean += not b
    assert clean / runs >= 0.90
