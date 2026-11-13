from __future__ import annotations

import math

import pytest

from bot.core.config import load_config
from bot.core.models import Bbo, Trade
from bot.data.market_state import MarketState, MarketStore
from bot.scanners.base import MarkoutTracker
from bot.scanners.rule_scanner import FEATURES, OPS, RuleScanner, snapshot, validate_rule

T0 = 1_700_000_000_000
COIN = "ETH"


def rule(**kw) -> dict:
    r = {"id": "t1", "name": "buy pressure", "family": "MICRO", "side": 1,
         "conditions": [{"feature": "tfi_15", "op": ">", "value": 0.3},
                        {"feature": "spread_bps", "op": "<", "value": 3}],
         "horizon_s": 30, "edge_prior_bps": 3.0, "entry_style": "PI", "cooldown_s": 30}
    r.update(kw)
    return r


def build(secs: int, trade_side: int, t0: int = T0) -> MarketState:
    st = MarketState(COIN)
    tid = 0
    for i in range(secs):
        ts = t0 + i * 1000
        mid = 2000.0 * (1 + 0.5e-4 * math.sin(i / 7.0))
        half = mid * 1.0 / 2e4
        st.apply_bbo(Bbo(COIN, ts, ts, mid - half, 5.0, mid + half, 5.0))
        tid += 1
        st.apply_trade(Trade(COIN, ts + 1, ts + 1, mid, 10_000.0 / mid, trade_side, tid))
        st.on_second(ts + 900)
    st.status = "OK"
    return st


def scanner(st: MarketState, r: dict) -> RuleScanner:
    cfg = load_config(None)[0]
    store = MarketStore()
    store.states[COIN] = st
    store.universe.append(COIN)
    return RuleScanner(cfg, store, MarkoutTracker(50, 40, -1.5, 1800), T0, r)


# ------------------------------------------------------------------ validation
def test_valid_rule_passes():
    ok, errs = validate_rule(rule())
    assert ok and errs == []


@pytest.mark.parametrize("bad", [
    {"conditions": [{"feature": "no_such_feature", "op": ">", "value": 1}]},
    {"conditions": [{"feature": "tfi_15", "op": "==", "value": 1}]},
    {"conditions": [{"feature": "tfi_15", "op": ">", "value": 0.1}] * 5},
    {"conditions": []},
    {"conditions": [{"feature": "tfi_15", "op": ">", "value": float("nan")}]},
    {"horizon_s": 5}, {"horizon_s": 121}, {"edge_prior_bps": 11}, {"cooldown_s": 5},
    {"side": 0}, {"side": True}, {"family": "NOPE"}, {"entry_style": "TK"}, {"id": "bad id!"},
])
def test_validate_rejects(bad):
    ok, errs = validate_rule(rule(**bad))
    assert not ok and errs


def test_validate_non_dict():
    assert validate_rule("x")[0] is False


def test_features_contract():
    assert 15 <= len(FEATURES) <= 30
    assert OPS == (">", ">=", "<", "<=")
    empty = MarketState(COIN)
    for name, fn in FEATURES.items():
        assert fn(empty, T0) is None or math.isfinite(fn(empty, T0)), name
    st = build(400, 1)
    vals = snapshot(st, T0 + 400_000)
    assert all(v is None or math.isfinite(v) for v in vals.values())
    assert vals["tfi_15"] == pytest.approx(1.0)
    assert vals["ref_gap_bps"] is None          # no reference feed


# ------------------------------------------------------------------ scanner
def test_rule_emits_when_conditions_hold():
    st = build(400, 1)
    sc = scanner(st, rule())
    assert sc.name == "Rule:t1" and sc.family == "MICRO"
    now = T0 + 400_000
    sig = sc.evaluate(COIN, now, st)
    assert sig is not None
    assert sig.strategy == "Rule:t1" and sig.side == 1 and sig.family == "MICRO"
    assert sig.horizon_s == 30 and sig.features["entry_style"] == "PI"
    assert sig.features["rule_id"] == "t1" and sig.features["f_tfi_15"] == pytest.approx(1.0)
    assert sig.role in ("primary", "confirm")
    # cooldown: no immediate repeat
    assert sc.evaluate(COIN, now + 1000, st) is None


def test_rule_silent_when_conditions_fail():
    st = build(400, -1)                          # selling pressure: tfi_15 = -1
    sc = scanner(st, rule())
    assert sc.evaluate(COIN, T0 + 400_000, st) is None


def test_rule_silent_while_feature_missing():
    st = build(400, 1)
    r = rule(conditions=[{"feature": "tfi_15", "op": ">", "value": 0.3},
                         {"feature": "ref_gap_bps", "op": ">", "value": -100}])
    assert scanner(st, r).evaluate(COIN, T0 + 400_000, st) is None


def test_invalid_rule_raises_and_params_exposed():
    st = build(10, 1)
    with pytest.raises(ValueError):
        scanner(st, rule(horizon_s=500))
    sc = scanner(st, rule())
    assert sc._p == {"horizon_s": 30.0, "edge_prior_bps": 3.0, "cooldown_s": 30.0}
    assert set(sc.param_bounds) == set(sc._p)
    sc._p.update(horizon_s=60.0)
    assert sc.to_rule()["horizon_s"] == 60.0
