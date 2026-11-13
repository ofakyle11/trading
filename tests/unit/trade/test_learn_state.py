"""export_state/import_state round trips for PerformanceAnalyst and ExecutionAgent."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.core.models import STRATEGIES
from bot.trade.execution import BetaArm, ExecutionAgent
from bot.trade.performance import PerformanceAnalyst

T0 = 1_700_000_000_000


class FakeClock:
    def __init__(self, t: int = T0):
        self.t = t

    def now_ms(self) -> int:
        return self.t

    def mono_ns(self) -> int:
        return self.t * 1_000_000

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(0)


def ctx(clock: FakeClock | None = None) -> AgentContext:
    cfg, _ = load_config()
    market = SimpleNamespace(states={}, universe=[])
    return AgentContext(bus=Bus(retained=("perf.weights",)), clock=clock or FakeClock(), cfg=cfg, market=market,
                        services={})


def roundtrip(state: dict) -> dict:
    return json.loads(json.dumps(state))


def perf_state(a: PerformanceAnalyst) -> dict:
    return {"weight": dict(a.weight), "kappa": dict(a.kappa), "size_mult": dict(a.size_mult), "bench": a.bench,
            "bench_count": dict(a.bench_count), "probation": a.probation, "coin_addon": dict(a.coin_addon),
            "coin_bench": dict(a.coin_bench)}


def test_performance_round_trip_and_warm_start():
    a = PerformanceAnalyst(ctx())
    s1, s2, s3 = STRATEGIES[0], STRATEGIES[1], STRATEGIES[2]
    a.weight[s1], a.kappa[s1], a.size_mult[s1] = 1.37, 0.81, 1.1
    a.bench[s2] = {"until_ts": T0 - 5_000, "since_ts": T0 - 3_605_000, "duration_s": 3600.0}   # already expired
    a.bench_count[s2] = 2
    a.probation[s3] = {"vals": [1.5, -2.0, 3.25], "wts": [1.0, 0.5, 0.7], "duration_s": 7200.0, "since_ts": T0 - 60_000}
    a.coin_addon["ETH"] = 0.75
    a.coin_bench["SOL"] = T0 + 900_000
    exp = roundtrip(a.export_state())

    clock = FakeClock(T0 + 10_000)
    b = PerformanceAnalyst(ctx(clock))
    assert b.freeze_reason(clock.t) == "warmup"          # cold start: warm-up applies
    b.import_state(exp)
    assert perf_state(b) == perf_state(a)
    assert roundtrip(b.export_state()) == exp
    assert b.warm_start
    b.new_trades = 100
    assert b.freeze_reason(clock.t) is None              # warm start: no warm-up freeze
    # the expired bench entry is kept and released into probation by the next cycle
    assert s2 in b.bench
    b._release_bench(clock.t)
    assert s2 not in b.bench and s2 in b.probation


def test_performance_import_ignores_garbage():
    a = PerformanceAnalyst(ctx())
    before = perf_state(a)
    a.import_state({"weight": {"NoSuchStrategy": 1.5, STRATEGIES[0]: "nan"}, "bench": {"X": {"bad": 1}},
                    "probation": {"Y": {"vals": [1], "wts": []}}, "coin_bench": {"BTC": None}})
    assert perf_state(a) == before
    a.import_state({"weight": {STRATEGIES[0]: 99.0}})
    assert a.weight[STRATEGIES[0]] == a.pc["weight"]["max"]


def exec_state(e: ExecutionAgent) -> dict:
    return {"arms": {k: (v.a, v.b) for k, v in e.arms.items()}, "mk": e.mk, "mk_tactic": e.mk_tactic,
            "slip": e.slip, "regret": e.regret}


def test_execution_round_trip():
    e = ExecutionAgent(ctx())
    e.arms[("BTC", "JOIN", (1, 2))] = BetaArm(3.5, 1.25)
    e.arms[("BTC", "JOIN")] = BetaArm(5.0, 2.0)
    e.arms[("*", "IMPROVE")] = BetaArm(1.1, 7.9)
    e.mk[("BTC", "JOIN")] = [0.42, 3.9, 17]
    e.mk[("ETH", "BACK1")] = [-1.5, 6.25, 3]
    e.mk_tactic["JOIN"] = [0.3, 4.1, 40]
    e.slip["BTC"] = 0.8
    e.regret["ETH"] = -2.25
    exp = roundtrip(e.export_state())
    assert "BTC|JOIN|1|2" in exp["arms"] and "*|IMPROVE" in exp["arms"]

    f = ExecutionAgent(ctx())
    f.import_state(exp)
    assert exec_state(f) == exec_state(e)
    assert isinstance(f.mk[("BTC", "JOIN")][2], int)
    assert roundtrip(f.export_state()) == exp
    # the restored arms feed the shrunk posterior exactly like the originals
    assert f._arm("BTC", "JOIN", (1, 2)) == e._arm("BTC", "JOIN", (1, 2))


def test_execution_import_ignores_garbage():
    e = ExecutionAgent(ctx())
    e.import_state({"arms": {"BTC|TAKER": [1, 1], "BTC|JOIN|x|y": [1, 1], "BTC|JOIN": [1], "*|JOIN": [-1, 2]},
                    "mk": {"BTC|JOIN|1|2": [0, 1, 2], "BTC": [0, 1, 2]}, "mk_tactic": {"NOPE": [0, 1, 2]},
                    "slip": {"BTC": "inf"}, "regret": {"ETH": None}})
    assert exec_state(e) == {"arms": {}, "mk": {}, "mk_tactic": {}, "slip": {}, "regret": {}}
