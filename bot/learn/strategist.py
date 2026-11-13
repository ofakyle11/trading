"""StrategistAgent: a slow LLM loop that proposes scanner variants and new rules.

Every ``cfg.learn.strategist.interval_s`` (first run after ``first_after_s``) it
builds NUMERIC tables only (edge-book top/bottom cells, lab leaderboard and
skills, rule features, scanner params and ``param_bounds``) and asks Sonnet via
the shared ``LLMClient`` (agent="strategist") for

    {variants: [{scanner, params: [{name, value}], reason}],
     rules:    [{id, name, family, side, conditions, horizon_s, edge_prior_bps,
                 entry_style, cooldown_s, reason}],
     notes:    str}

Nothing the model says is trusted: variants must name a known scanner and keep
every param inside ``klass.param_bounds``; rules must pass
``rule_scanner.validate_rule``; at most ``max_variants`` / ``max_rules`` per
cycle. Accepted items only enter the VariantLab as SHADOW challengers
(source="strategist"); the lab's own statistics decide what ever trades live.
The strategist never touches risk limits, breakers, fees or the fill model.

Wire-schema note: Anthropic structured outputs reject numeric bounds and array
length constraints (maxItems), and LLMClient posts the schema as-is, so array
bounds are stated in descriptions and enforced here in code. ``params`` is a
list of {name, value} because every object needs additionalProperties=false.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from bot.core.agent import BaseAgent
from bot.core.models import FAMILIES

AGENT = "strategist"
SOURCE = "strategist"
OPS = (">", ">=", "<", "<=")
ENTRY_STYLES = ("PT", "PI")
NOTES_KEY = "strategist_notes"
NOTES_MAX_CHARS = 4000
REASON_MAX_CHARS = 300
_ID_RE = re.compile(r"[^a-z0-9_]+")

_STR = {"type": "string"}
_NUM = {"type": "number"}


def _obj(props: dict, desc: str = "") -> dict:
    o = {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    if desc:
        o["description"] = desc
    return o


def build_schema(max_variants: int, max_rules: int) -> dict:
    """Output schema for the Messages API (no numeric/array-length keywords)."""
    param = _obj({"name": _STR, "value": _NUM})
    variant = _obj({
        "scanner": {"type": "string", "description": "scanner name exactly as given in scanners[].name"},
        "params": {"type": "array", "items": param,
                   "description": "params to change; each name must be in that scanner's param_bounds"},
        "reason": _STR,
    })
    cond = _obj({"feature": {"type": "string", "description": "a name from features"},
                 "op": {"type": "string", "enum": list(OPS)}, "value": _NUM})
    rule = _obj({
        "id": {"type": "string", "description": "short lowercase id, [a-z0-9_], max 24 chars"},
        "name": _STR,
        "family": {"type": "string", "enum": list(FAMILIES)},
        "side": {"type": "integer", "enum": [1, -1]},
        "conditions": {"type": "array", "items": cond, "description": "1 to 4 conditions, all must hold"},
        "horizon_s": {"type": "number", "description": "10 to 120"},
        "edge_prior_bps": {"type": "number", "description": "0 to 10"},
        "entry_style": {"type": "string", "enum": list(ENTRY_STYLES)},
        "cooldown_s": {"type": "number", "description": "10 to 300"},
        "reason": _STR,
    })
    return _obj({
        "variants": {"type": "array", "items": variant,
                     "description": f"at most {max_variants}; empty when nothing is convincing"},
        "rules": {"type": "array", "items": rule,
                  "description": f"at most {max_rules}; empty when nothing is convincing"},
        "notes": {"type": "string", "description": f"at most {NOTES_MAX_CHARS} characters"},
    })


def _rule_api() -> tuple[Any, dict]:
    """(validate_rule, {feature: description}) from bot.scanners.rule_scanner (imported
    lazily), or (None, {}) when it is unavailable."""
    try:
        from bot.scanners import rule_scanner as rs
    except Exception:
        return None, {}
    docs = getattr(rs, "FEATURE_DOCS", {}) or {}
    return getattr(rs, "validate_rule", None), {k: str(docs.get(k, "")) for k in getattr(rs, "FEATURES", {}) or {}}


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _round(x: Any, nd: int = 4) -> Any:
    """Round floats recursively so the payload stays compact."""
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def _clip(s: Any, n: int) -> str:
    return str(s or "")[:n]


class StrategistAgent(BaseAgent):
    name = "Strategist"

    def __init__(self, ctx, scanner_classes: list[type] | None = None):
        super().__init__(ctx)
        sc = self.cfg.learn.strategist
        self.enabled = bool(self.cfg.learn.enabled) and bool(sc.enabled)
        self.interval_s = float(sc.interval_s)
        self.first_after_s = float(sc.first_after_s)
        self.max_rules = int(sc.max_rules)
        self.max_variants = int(sc.max_variants)
        self.schema = build_schema(self.max_variants, self.max_rules)
        self._classes = list(scanner_classes) if scanner_classes is not None else None
        self.mode = "disabled" if not self.enabled else "waiting"
        self.cycles = 0
        self.calls = 0
        self.last_ts = 0
        self.last: dict = {}

    # ------------------------------------------------------------ lifecycle
    async def on_start(self) -> None:
        if self.enabled:
            self.every(self.interval_s, self.cycle, "strategist", initial_delay_s=self.first_after_s)

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, "cycles": self.cycles, "llm_calls": self.calls, "last_ts": self.last_ts,
                "accepted_variants": len(self.last.get("variants", ())),
                "accepted_rules": len(self.last.get("rules", ())),
                "dropped": len(self.last.get("dropped", ()))}

    # ------------------------------------------------------------ services
    def _svc(self, key: str) -> Any:
        s = self.ctx.services
        return s.get(key) if isinstance(s, dict) else None

    def _llm_ready(self, llm: Any) -> bool:
        if llm is None or not getattr(llm, "available", False):
            return False
        usable = getattr(llm, "usable", None)
        try:
            return bool(usable(AGENT)) if callable(usable) else True
        except Exception:
            return False

    def scanner_map(self) -> dict[str, type]:
        """name -> scanner class (injected, from the lab, or from the registry)."""
        classes = self._classes
        if classes is None:
            lab = self._svc("lab")
            for attr in ("scanner_classes", "classes", "_classes"):
                v = getattr(lab, attr, None) if lab is not None else None
                if isinstance(v, (list, tuple)) and v:
                    classes = list(v)
                    break
        if classes is None:
            try:
                from bot.scanners.registry import scanner_classes
                classes = scanner_classes()
            except Exception as e:
                self.log.warning("scanner classes unavailable: %s", e)
                classes = []
            self._classes = classes
        return {getattr(k, "name", k.__name__): k for k in classes}

    def _current_params(self, klass: type) -> dict:
        p = dict(getattr(klass, "params", {}) or {})
        try:
            over = self.cfg.scan.params.get(klass.name, None)
        except Exception:
            over = None
        if over is not None:
            p.update(over.to_dict() if hasattr(over, "to_dict") else dict(over))
        return p

    # ------------------------------------------------------------ cycle
    async def cycle(self) -> dict | None:
        """One review. Returns {variants, rules, dropped, notes} or None if skipped."""
        now = self.clock.now_ms()
        self.cycles += 1
        if not self.enabled:
            self.mode = "disabled"
            return None
        llm = self._svc("llm")
        if not self._llm_ready(llm):
            self.mode = "idle: LLM unavailable (no API key, disabled, circuit open or budget spent)"
            return None
        lab = self._svc("lab")
        if lab is None:
            self.mode = "idle: no variant lab"
            return None
        payload = self.build_payload(now)
        lc = self.cfg.llm
        self.calls += 1
        try:
            from bot.llm.client import load_prompt
            out = await llm.call(agent=AGENT, model=lc.sonnet_model, system_text=load_prompt(AGENT),
                                 user_text=json.dumps(payload, sort_keys=True, default=str),
                                 schema=self.schema, max_tokens=int(lc.max_tokens.strategist),
                                 timeout_s=float(lc.timeouts_s.strategist), purpose="strategist_review",
                                 effort="medium")
        except Exception as e:
            self.log.warning("strategist llm call failed: %s", e)
            out = None
        if not isinstance(out, dict):
            self.mode = "llm call failed"
            return None
        acc, dropped = self.validate(out)
        applied = self.apply(now, acc)
        applied["dropped"] = dropped + applied.get("dropped", [])
        self.last, self.last_ts = applied, now
        self.mode = "ok"
        self.log.info("strategist: %d variants, %d rules accepted, %d dropped",
                      len(applied["variants"]), len(applied["rules"]), len(applied["dropped"]))
        return applied

    # ------------------------------------------------------------ payload
    def build_payload(self, now: int) -> dict:
        """Numeric tables only; each service is optional and failures are tolerated."""
        def safe(fn, *a, **k):
            try:
                return _round(fn(*a, **k))
            except Exception as e:
                self.log.info("payload part failed: %s", e)
                return None

        eb, lab, brain = self._svc("edgebook"), self._svc("lab"), self._svc("brain")
        _, features = _rule_api()
        scanners = []
        for name, k in sorted(self.scanner_map().items()):
            bounds = getattr(k, "param_bounds", {}) or {}
            scanners.append({"name": name, "family": getattr(k, "family", ""),
                             "params": _round({p: v for p, v in self._current_params(k).items() if _is_num(v)}),
                             "param_bounds": {p: [float(lo), float(hi)] for p, (lo, hi) in bounds.items()}})
        prev = safe(brain.load, NOTES_KEY) if brain is not None else None
        return {
            "now_ms": now,
            "limits": {"max_variants": self.max_variants, "max_rules": self.max_rules,
                       "conditions": [1, 4], "horizon_s": [10, 120], "edge_prior_bps": [0, 10],
                       "cooldown_s": [10, 300], "entry_style": list(ENTRY_STYLES), "ops": list(OPS),
                       "families": list(FAMILIES), "fees_bps": {"maker": 1.5, "taker": 4.5}},
            "edge_top_cells": safe(eb.top_cells, now, n=15) if eb is not None else None,
            "edge_bottom_cells": safe(eb.bottom_cells, now, n=15) if eb is not None else None,
            "lab_leaderboard": safe(lab.leaderboard, now) if lab is not None else None,
            "lab_skills": safe(lab.skills) if lab is not None else None,
            "features": dict(sorted(features.items())),
            "scanners": scanners,
            "previous_notes": prev.get("notes") if isinstance(prev, dict) else None,
        }

    # ------------------------------------------------------------ validation
    def validate(self, out: dict) -> tuple[dict, list[str]]:
        """Return ({variants, rules, notes}, dropped reasons). Pure apart from reading
        scanner classes and rule_scanner."""
        dropped: list[str] = []
        smap = self.scanner_map()
        variants: list[dict] = []
        seen: set = set()
        for v in out.get("variants") or []:
            if len(variants) >= self.max_variants:
                dropped.append("variant: over max_variants")
                continue
            ok, res = self._check_variant(v, smap)
            if not ok:
                dropped.append(f"variant: {res}")
                continue
            key = (res["scanner"], tuple(sorted(res["params"].items())))
            if key in seen:
                dropped.append(f"variant {res['scanner']}: duplicate")
                continue
            seen.add(key)
            variants.append(res)
        rules: list[dict] = []
        validate_rule, _ = _rule_api()
        ids: set = set()
        for r in out.get("rules") or []:
            if len(rules) >= self.max_rules:
                dropped.append("rule: over max_rules")
                continue
            if validate_rule is None:
                dropped.append("rule: rule_scanner unavailable")
                continue
            ok, res = self._check_rule(r, validate_rule)
            if not ok:
                dropped.append(f"rule: {res}")
                continue
            if res["rule"]["id"] in ids:
                dropped.append(f"rule {res['rule']['id']}: duplicate id")
                continue
            ids.add(res["rule"]["id"])
            rules.append(res)
        notes = out.get("notes")
        return {"variants": variants, "rules": rules,
                "notes": _clip(notes, NOTES_MAX_CHARS) if isinstance(notes, str) else ""}, dropped

    def _check_variant(self, v: Any, smap: dict[str, type]) -> tuple[bool, Any]:
        if not isinstance(v, dict):
            return False, "not an object"
        name = v.get("scanner")
        klass = smap.get(name) if isinstance(name, str) else None
        if klass is None:
            return False, f"unknown scanner {name!r}"
        bounds = getattr(klass, "param_bounds", {}) or {}
        plist = v.get("params")
        if not isinstance(plist, list) or not plist:
            return False, f"{name}: no params"
        cur = self._current_params(klass)
        params: dict[str, float] = {}
        for p in plist:
            if not isinstance(p, dict):
                return False, f"{name}: bad param entry"
            pn, val = p.get("name"), p.get("value")
            if pn not in bounds:
                return False, f"{name}: param {pn!r} not tunable"
            if pn in params:
                return False, f"{name}: param {pn} repeated"
            if not _is_num(val):
                return False, f"{name}.{pn}: not a finite number"
            lo, hi = bounds[pn]
            val = float(val)
            if isinstance(cur.get(pn), int) and not isinstance(cur.get(pn), bool):
                val = int(round(val))
            if not (float(lo) <= val <= float(hi)):
                return False, f"{name}.{pn}={val} outside [{lo}, {hi}]"
            params[pn] = val
        if all(cur.get(k) == x for k, x in params.items()):
            return False, f"{name}: identical to champion"
        return True, {"scanner": name, "params": params, "reason": _clip(v.get("reason"), REASON_MAX_CHARS)}

    def _check_rule(self, r: Any, validate_rule) -> tuple[bool, Any]:
        if not isinstance(r, dict):
            return False, "not an object"
        rid = _ID_RE.sub("_", str(r.get("id") or r.get("name") or "").lower()).strip("_")[:24]
        if not rid:
            return False, "missing id"
        conds = r.get("conditions")
        if not isinstance(conds, list):
            return False, f"{rid}: conditions not a list"
        side = r.get("side")
        rule = {
            "id": rid,
            "name": _clip(r.get("name") or rid, 60),
            "family": r.get("family"),
            "side": int(side) if _is_num(side) and side in (1, -1) else side,
            "conditions": [{"feature": c.get("feature"), "op": c.get("op"), "value": c.get("value")}
                           if isinstance(c, dict) else c for c in conds],
            "horizon_s": r.get("horizon_s"),
            "edge_prior_bps": r.get("edge_prior_bps"),
            "entry_style": r.get("entry_style"),
            "cooldown_s": r.get("cooldown_s"),
        }
        try:
            ok, errs = validate_rule(rule)
        except Exception as e:
            return False, f"{rid}: validator error {e}"
        if not ok:
            return False, f"{rid}: {'; '.join(map(str, errs))[:200]}"
        return True, {"rule": rule, "reason": _clip(r.get("reason"), REASON_MAX_CHARS)}

    # ------------------------------------------------------------ apply
    def apply(self, now: int, acc: dict) -> dict:
        lab, brain = self._svc("lab"), self._svc("brain")
        res: dict = {"variants": [], "rules": [], "dropped": [], "notes": acc.get("notes", "")}
        if lab is None:
            res["dropped"].append("no lab: nothing applied")
            return res
        for v in acc.get("variants", ()):
            try:
                vid = lab.add_challenger(v["scanner"], dict(v["params"]), SOURCE, now)
            except Exception as e:
                vid, err = None, str(e)
            else:
                err = "rejected by lab"
            if not vid:
                res["dropped"].append(f"variant {v['scanner']}: {err}")
                continue
            res["variants"].append({"variant_id": vid, **v})
            self._log(now, "challenger", str(vid), None, v["params"], {"reason": v["reason"]})
        for r in acc.get("rules", ()):
            try:
                rid = lab.add_rule(dict(r["rule"]), SOURCE, now)
            except Exception as e:
                rid, err = None, str(e)
            else:
                err = "rejected by lab"
            if not rid:
                res["dropped"].append(f"rule {r['rule']['id']}: {err}")
                continue
            res["rules"].append({"rule_id": rid, **r})
            self._log(now, "rule", str(rid), None, r["rule"], {"reason": r["reason"]})
        if brain is not None:
            try:
                brain.save(NOTES_KEY, {"ts": now, "notes": res["notes"],
                                       "variants": [v["variant_id"] for v in res["variants"]],
                                       "rules": [r["rule_id"] for r in res["rules"]]}, now)
            except Exception as e:
                self.log.warning("saving strategist notes failed: %s", e)
        return res

    def _log(self, now: int, kind: str, subject: str, before: Any, after: Any, evidence: Any) -> None:
        brain = self._svc("brain")
        if brain is not None:
            try:
                brain.log_change(now, SOURCE, kind, subject, before, after, evidence)
            except Exception as e:
                self.log.warning("brain.log_change failed: %s", e)
        try:
            self.publish("learn.change", {"ts": now, "source": SOURCE, "kind": kind, "subject": subject,
                                          "before": before, "after": after, "evidence": evidence})
        except Exception:  # pragma: no cover - bus is best effort here
            pass
