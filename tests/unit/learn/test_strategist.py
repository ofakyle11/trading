import asyncio
import json
from types import SimpleNamespace

import pytest

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.config import load_config
from bot.learn import strategist as st
from bot.learn.strategist import StrategistAgent, build_schema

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


class FakeScanner:
    name = "MeanReversion"
    family = "REVERT"
    params = {"z_entry": 2.0, "lookback_s": 60, "label": "x"}
    param_bounds = {"z_entry": (1.0, 4.0), "lookback_s": (20, 300)}


class OtherScanner:
    name = "Trend"
    family = "MOMO"
    params = {"k": 1.0}
    param_bounds = {}


class FakeLLM:
    def __init__(self, out, available=True):
        self.out, self.available, self.calls = out, available, []

    def usable(self, agent):
        return self.available

    async def call(self, **kw):
        self.calls.append(kw)
        return self.out


class FakeLab:
    def __init__(self, reject=False):
        self.challengers, self.rules, self.reject = [], [], reject

    def add_challenger(self, scanner, params, source, now_ms):
        if self.reject:
            return None
        self.challengers.append((scanner, params, source))
        return f"{scanner}#v{len(self.challengers) + 2}"

    def add_rule(self, rule, source, now_ms):
        self.rules.append((rule, source))
        return f"Rule:{rule['id']}"

    def leaderboard(self, now_ms):
        return [{"scanner": "MeanReversion", "variant": "live", "n": 200, "mean_bps": 1.23456789}]

    def skills(self):
        return [{"scanner": "MeanReversion", "promotions": 1}]


class FakeBrain:
    def __init__(self):
        self.kv, self.changes = {}, []

    def load(self, key, default=None):
        return self.kv.get(key, default)

    def save(self, key, obj, now_ms):
        self.kv[key] = obj

    def log_change(self, ts, source, kind, subject, before, after, evidence):
        self.changes.append((source, kind, subject, after))


class FakeEdgeBook:
    def top_cells(self, now_ms, n=10):
        return [{"cell": "MeanReversion:|BTC|RANGE|flat", "mean": 5.0, "n_eff": 80.0}]

    def bottom_cells(self, now_ms, n=10):
        raise RuntimeError("boom")      # a failing service must not break the payload


def fake_validate(rule):
    errs = []
    if not rule.get("conditions") or len(rule["conditions"]) > 4:
        errs.append("conditions")
    if rule.get("side") not in (1, -1):
        errs.append("side")
    for c in rule.get("conditions") or []:
        if not isinstance(c, dict) or c.get("feature") not in ("ret_60_z", "tfi_15"):
            errs.append("feature")
    return not errs, errs


@pytest.fixture
def rule_api(monkeypatch):
    monkeypatch.setattr(st, "_rule_api", lambda: (fake_validate, {"ret_60_z": "60 s z", "tfi_15": "flow"}))


def make(llm=None, lab=None, brain=None, edgebook=None):
    cfg, _ = load_config()
    services = {k: v for k, v in (("llm", llm), ("lab", lab), ("brain", brain), ("edgebook", edgebook)) if v}
    ctx = AgentContext(bus=Bus(), clock=FakeClock(), cfg=cfg, market=None, services=services)
    return StrategistAgent(ctx, scanner_classes=[FakeScanner, OtherScanner])


def good_rule(**kw):
    r = {"id": "Dip Buy-1", "name": "dip buy", "family": "REVERT", "side": 1,
         "conditions": [{"feature": "ret_60_z", "op": "<", "value": -2.0}],
         "horizon_s": 30, "edge_prior_bps": 2.0, "entry_style": "PT", "cooldown_s": 60, "reason": "reverts"}
    r.update(kw)
    return r


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ schema
def _walk(node):
    yield node
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_schema_is_strict_and_api_safe():
    s = build_schema(8, 5)
    objs = [n for n in _walk(s) if isinstance(n, dict) and n.get("type") == "object"]
    assert objs and all(o["additionalProperties"] is False and set(o["required"]) == set(o["properties"])
                        for o in objs)
    banned = {"maxItems", "minimum", "maximum", "minLength", "maxLength"}
    assert not any(isinstance(n, dict) and banned & set(n) for n in _walk(s))
    assert "at most 8" in s["properties"]["variants"]["description"]
    assert "at most 5" in s["properties"]["rules"]["description"]


def test_prompt_file_loads():
    from bot.llm.client import load_prompt
    txt = load_prompt("strategist")
    assert "4 bps" in txt and "empty" in txt


# ------------------------------------------------------------------ happy path
def test_valid_output_is_applied(rule_api):
    out = {"variants": [{"scanner": "MeanReversion", "reason": "tighter",
                         "params": [{"name": "z_entry", "value": 2.5}, {"name": "lookback_s", "value": 90.4}]}],
           "rules": [good_rule()], "notes": "MR looks good in RANGE"}
    llm, lab, brain = FakeLLM(out), FakeLab(), FakeBrain()
    a = make(llm, lab, brain, FakeEdgeBook())
    res = run(a.cycle())
    assert lab.challengers == [("MeanReversion", {"z_entry": 2.5, "lookback_s": 90}, "strategist")]
    rule, src = lab.rules[0]
    assert src == "strategist" and rule["id"] == "dip_buy_1" and "reason" not in rule
    assert [v["variant_id"] for v in res["variants"]] == ["MeanReversion#v3"]
    assert res["rules"][0]["rule_id"] == "Rule:dip_buy_1" and res["dropped"] == []
    assert brain.kv["strategist_notes"]["notes"] == "MR looks good in RANGE"
    assert [c[1] for c in brain.changes] == ["challenger", "rule"]
    kw = llm.calls[0]
    assert kw["agent"] == "strategist" and kw["model"] == a.cfg.llm.sonnet_model
    assert kw["schema"] is a.schema and kw["max_tokens"] == int(a.cfg.llm.max_tokens.strategist)
    payload = json.loads(kw["user_text"])
    assert payload["features"] == {"ret_60_z": "60 s z", "tfi_15": "flow"}
    assert payload["lab_leaderboard"][0]["mean_bps"] == 1.2346
    assert payload["edge_bottom_cells"] is None and payload["edge_top_cells"][0]["n_eff"] == 80.0
    mr = next(s for s in payload["scanners"] if s["name"] == "MeanReversion")
    assert mr["param_bounds"]["z_entry"] == [1.0, 4.0] and "label" not in mr["params"]
    assert a.status()["mode"] == "ok" and a.status()["accepted_rules"] == 1


# ------------------------------------------------------------------ validation
def test_invalid_entries_dropped(rule_api):
    out = {"variants": [
        {"scanner": "Nope", "params": [{"name": "z_entry", "value": 2.0}], "reason": ""},
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 9.0}], "reason": ""},    # out of bounds
        {"scanner": "MeanReversion", "params": [{"name": "secret", "value": 1.0}], "reason": ""},     # not tunable
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 2.0}], "reason": ""},    # = champion
        {"scanner": "MeanReversion", "params": [], "reason": ""},
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": float("nan")}], "reason": ""},
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": True}], "reason": ""},
        {"scanner": "Trend", "params": [{"name": "k", "value": 1.5}], "reason": ""},                  # no bounds
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 3.0}], "reason": "ok"},
        {"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 3.0}], "reason": "dup"},
    ], "rules": [
        good_rule(id="a", conditions=[{"feature": "made_up", "op": ">", "value": 1}]),
        good_rule(id="b", side=0),
        good_rule(id="c", side=1.5),
        good_rule(id="d", conditions=[{"feature": "tfi_15", "op": ">", "value": 0.5}] * 5),
        good_rule(id="!!!", name=""),
        "not a rule",
        good_rule(id="ok1"),
        good_rule(id="ok1"),
    ], "notes": 42}
    lab, brain = FakeLab(), FakeBrain()
    a = make(FakeLLM(out), lab, brain)
    res = run(a.cycle())
    assert [c[1] for c in lab.challengers] == [{"z_entry": 3.0}]
    assert [r[0]["id"] for r in lab.rules] == ["ok1"]
    assert len(res["dropped"]) == 9 + 7
    assert res["notes"] == ""


def test_caps_per_cycle(rule_api):
    a = make(FakeLLM({}), FakeLab())
    out = {"variants": [{"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 1.0 + i * 0.1}],
                         "reason": ""} for i in range(1, 15)],
           "rules": [good_rule(id=f"r{i}") for i in range(9)], "notes": "x" * 10_000}
    acc, dropped = a.validate(out)
    assert len(acc["variants"]) == a.max_variants == 8
    assert len(acc["rules"]) == a.max_rules == 5
    assert len(dropped) == (14 - 8) + (9 - 5)
    assert len(acc["notes"]) == st.NOTES_MAX_CHARS


def test_rules_dropped_when_rule_scanner_missing(monkeypatch):
    monkeypatch.setattr(st, "_rule_api", lambda: (None, {}))
    a = make(FakeLLM({}), FakeLab())
    acc, dropped = a.validate({"variants": [], "rules": [good_rule()], "notes": ""})
    assert acc["rules"] == [] and dropped == ["rule: rule_scanner unavailable"]


def test_lab_rejection_is_reported(rule_api):
    out = {"variants": [{"scanner": "MeanReversion", "params": [{"name": "z_entry", "value": 3.0}], "reason": ""}],
           "rules": [], "notes": ""}
    brain = FakeBrain()
    res = run(make(FakeLLM(out), FakeLab(reject=True), brain).cycle())
    assert res["variants"] == [] and res["dropped"] == ["variant MeanReversion: rejected by lab"]
    assert brain.changes == []


def test_real_rule_validator_if_available():
    validate, feats = st._rule_api()
    if validate is None:
        pytest.skip("rule_scanner not importable")
    a = make(FakeLLM({}), FakeLab())
    f = next(iter(feats))
    acc, dropped = a.validate({"variants": [], "notes": "", "rules": [
        good_rule(id="real", conditions=[{"feature": f, "op": ">", "value": 0.0}]),
        good_rule(id="bad", horizon_s=999)]})
    assert [r["rule"]["id"] for r in acc["rules"]] == ["real"] and len(dropped) == 1


# ------------------------------------------------------------------ no-op paths
def test_unavailable_llm_is_noop(rule_api):
    lab, brain = FakeLab(), FakeBrain()
    llm = FakeLLM({"variants": [], "rules": [good_rule()], "notes": ""}, available=False)
    a = make(llm, lab, brain)
    assert run(a.cycle()) is None
    assert llm.calls == [] and lab.rules == [] and brain.kv == {}
    assert "LLM unavailable" in a.status()["mode"]
    b = make(None, lab, brain)
    assert run(b.cycle()) is None and "LLM unavailable" in b.status()["mode"]


def test_no_lab_or_failed_call_is_noop(rule_api):
    llm = FakeLLM({"variants": [], "rules": [], "notes": ""})
    a = make(llm, None)
    assert run(a.cycle()) is None and llm.calls == [] and a.status()["mode"] == "idle: no variant lab"
    lab = FakeLab()
    b = make(FakeLLM(None), lab)
    assert run(b.cycle()) is None and b.status()["mode"] == "llm call failed" and lab.rules == []


def test_disabled_by_config(rule_api):
    a = make(FakeLLM({}), FakeLab())
    a.enabled = False
    assert run(a.cycle()) is None and a.status()["mode"] == "disabled"
