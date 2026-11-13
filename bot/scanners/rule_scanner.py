"""RuleScanner: a scanner built from a small declarative rule (self-learning layer).

A rule is a conjunction of 1..4 threshold conditions over numeric per-coin
FEATURES, a fixed side, a horizon and a prior edge. The Strategist proposes
rules, the VariantLab runs them in shadow and promotes the ones whose realised
markout beats costs. Strategy name = f"Rule:{id}".

Rule dict::

    {id: str, name: str, family: one of FAMILIES, side: 1 | -1,
     conditions: [{feature, op, value}] (1..4), horizon_s: 10..120,
     edge_prior_bps: 0..10, entry_style: "PT" | "PI", cooldown_s: 10..300}

Features are RAW (not signed by side): a long rule on a dip reads e.g.
``{"feature": "ret_60_z", "op": "<", "value": -2}``. Every feature fn returns
None when its data is missing or not warm yet, and a rule emits nothing while
any of its features is None (this is the rule's warm-up). Feature fns never
raise and never return a non-finite value.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, ClassVar

from ..core.models import FAMILIES as _FAMILIES
from ..data.indicators import clip
from ..data.market_state import SEC, MarketState
from .base import BaseScanner
from .obi import book_obi

OPS = (">", ">=", "<", "<=")
FAMILIES = tuple(_FAMILIES)
ENTRY_STYLES = ("PT", "PI")
MAX_CONDITIONS = 4
RANGES = {"horizon_s": (10.0, 120.0), "edge_prior_bps": (0.0, 10.0), "cooldown_s": (10.0, 300.0)}
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
REF_MAX_AGE_MS = 2000


# ======================================================================= feature helpers
def _covers(st: MarketState, w_s: float) -> bool:
    """The 1 s mid ring spans at least w seconds."""
    b = st.mid_1s.buf
    return len(b) >= 2 and b[0][0] <= b[-1][0] - int(w_s * 1000)


def _vol_ok(st: MarketState) -> bool:
    return st.vol_fast.n >= 30 and st.mid > 0


def _ret_z(w: int) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        if not (_vol_ok(st) and _covers(st, w)):
            return None
        return st.ret_bps(w, now_ms) / st.sig(w)
    return f


def _tfi(w: int) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        return st.tfi(w) if st.flow.sum(w, 1) > 0 else None
    return f


def _z_sv(w: int) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        return st.z_sv(w, now_ms) if st.flow_scale(w, now_ms) > 0 else None
    return f


def _vol_ratio(w: int) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        b = st.vol_baseline.get(w)
        return st.vol_ratio(w) if b is not None and b.ready and b.m > 0 else None
    return f


def _spread(st: MarketState, now_ms: int) -> float | None:
    return st.spread_bps if st.mid > 0 else None


def _spread_ratio(st: MarketState, now_ms: int) -> float | None:
    if st.mid <= 0 or len(st.spread_q) < 60:
        return None
    med = st.spread_q.median()
    return st.spread_bps / med if med > 0 else None


def _sig60(st: MarketState, now_ms: int) -> float | None:
    return st.sig(60) if _vol_ok(st) else None


def _vol_regime(st: MarketState, now_ms: int) -> float | None:
    return st.sig1 / st.sig1_long if _vol_ok(st) and st.vol_long.n >= 300 else None


def _range_pos_300(st: MarketState, now_ms: int) -> float | None:
    """Position of the mid within the last 5 min high/low of 1 s mids (0 = low, 1 = high)."""
    if st.mid <= 0 or not _covers(st, 300):
        return None
    cut = now_ms - 300_000
    hi, lo = st.mid, st.mid
    for t, m in reversed(st.mid_1s.buf):
        if t < cut:
            break
        hi, lo = max(hi, m), min(lo, m)
    return (st.mid - lo) / (hi - lo) if hi > lo else 0.5


def _book_obi(st: MarketState, now_ms: int) -> float | None:
    return book_obi(st) if st.mid > 0 and st.bids and st.asks else None


def _mp_dev_hs(st: MarketState, now_ms: int) -> float | None:
    """Microprice deviation from mid in units of the half spread (-1..1)."""
    hs = st.half_spread_bps
    if st.mid <= 0 or not (0 < hs < 1e6) or st.bid_sz + st.ask_sz <= 0:
        return None
    return (st.microprice / st.mid - 1.0) * 1e4 / hs


def _depth_imb_10(st: MarketState, now_ms: int) -> float | None:
    b, a = st.depth_usd(1, 10), st.depth_usd(-1, 10)
    return (b - a) / (b + a) if b + a > 0 else None


def _depth_pct(st: MarketState, now_ms: int) -> float | None:
    if len(st.depth_q) < 60 or st.mid <= 0:
        return None
    return st.depth_q.cdf(min(st.depth_usd(1, 10), st.depth_usd(-1, 10)))


def _ref_ok(st: MarketState, now_ms: int) -> bool:
    return st.ref_mid > 0 and st.mid > 0 and st.ref_age_ms(now_ms) <= REF_MAX_AGE_MS


def _ref_gap(st: MarketState, now_ms: int) -> float | None:
    """Binance mid over HL mid in bps (>0: HL is cheap)."""
    return math.log(st.ref_mid / st.mid) * 1e4 if _ref_ok(st, now_ms) else None


def _ref_lead_15_z(st: MarketState, now_ms: int) -> float | None:
    """Binance 15 s return minus HL 15 s return, in HL 15 s sigmas."""
    if not (_ref_ok(st, now_ms) and _vol_ok(st) and _covers(st, 15) and len(st.ref_mid_ring) >= 2):
        return None
    if st.ref_mid_ring.buf[0][0] > now_ms - 15_000:
        return None
    return (st.ref_ret_bps(15, now_ms) - st.ret_bps(15, now_ms)) / st.sig(15)


def _funding_bps_hr(st: MarketState, now_ms: int) -> float | None:
    return st.ctx.funding_hr * 1e4 if st.ctx is not None else None


def _funding_z(st: MarketState, now_ms: int) -> float | None:
    return float(st.funding.funding_z) if st.funding is not None and st.funding.funding_z is not None else None


def _premium_bps(st: MarketState, now_ms: int) -> float | None:
    c = st.ctx
    return (c.mark_px / c.oracle_px - 1.0) * 1e4 if c is not None and c.oracle_px > 0 and c.mark_px > 0 else None


def _oi_chg(w: int) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        b = st.ctx_ring.buf
        if len(b) < 2 or b[0][0] > now_ms - w * 1000:
            return None
        return st.oi_change(w, now_ms) * 100.0   # percent
    return f


def _board(key: str, field: str | None, max_age_ms: int, absent: float | None = None):
    def f(st: MarketState, now_ms: int) -> float | None:
        v = st.board_get(key, now_ms, max_age_ms)
        if v is None:
            return absent
        if field is not None:
            v = v.get(field) if isinstance(v, dict) else None
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        return float(v) if v is not None else absent
    return f


def _squeeze_on(st: MarketState, now_ms: int) -> float | None:
    return 1.0 if st.board_get("squeeze", now_ms, 15_000) else 0.0


def _hour_utc(st: MarketState, now_ms: int) -> float | None:
    return float((now_ms // 3_600_000) % 24)


# name -> (fn, short description with typical range); the strategist sees the descriptions
FEATURE_INFO: dict[str, tuple[Callable[[MarketState, int], float | None], str]] = {
    "spread_bps": (_spread, "quoted spread in bps (typ 0.5-4)"),
    "spread_ratio": (_spread_ratio, "spread / 10-min median spread (1 = normal)"),
    "sig60_bps": (_sig60, "1-min volatility of the mid in bps (typ 2-30)"),
    "vol_regime": (_vol_regime, "fast/slow 1 s vol ratio (>1 = vol expanding)"),
    "ret_5_z": (_ret_z(5), "5 s mid return in 5 s sigmas"),
    "ret_15_z": (_ret_z(15), "15 s mid return in 15 s sigmas"),
    "ret_60_z": (_ret_z(60), "60 s mid return in 60 s sigmas"),
    "ret_300_z": (_ret_z(300), "5 min mid return in 5 min sigmas"),
    "range_pos_300": (_range_pos_300, "mid position in 5 min high/low range (0 low .. 1 high)"),
    "tfi_5": (_tfi(5), "trade flow imbalance 5 s, signed notional / notional (-1..1)"),
    "tfi_15": (_tfi(15), "trade flow imbalance 15 s (-1..1)"),
    "tfi_60": (_tfi(60), "trade flow imbalance 60 s (-1..1)"),
    "z_sv_5": (_z_sv(5), "robust z of 5 s signed taker notional (>0 = buying)"),
    "z_sv_15": (_z_sv(15), "robust z of 15 s signed taker notional"),
    "z_sv_60": (_z_sv(60), "robust z of 60 s signed taker notional"),
    "vol_ratio_15": (_vol_ratio(15), "15 s traded notional / its 30-min EW baseline"),
    "book_obi": (_book_obi, "depth-weighted top-5 book imbalance (-1 ask heavy .. 1 bid heavy)"),
    "mp_dev_hs": (_mp_dev_hs, "microprice - mid in half spreads (-1..1)"),
    "depth_imb_10": (_depth_imb_10, "(bid - ask) USD depth within 10 bps / total (-1..1)"),
    "depth_pct": (_depth_pct, "current min-side 10 bps depth percentile vs last hour (0..1)"),
    "ref_gap_bps": (_ref_gap, "Binance mid over HL mid in bps (>0 = HL cheap)"),
    "ref_lead_15_z": (_ref_lead_15_z, "Binance 15 s return minus HL 15 s return, in HL sigmas"),
    "funding_bps_hr": (_funding_bps_hr, "hourly funding rate in bps (>0 = longs pay)"),
    "funding_z": (_funding_z, "funding z-score vs history"),
    "premium_bps": (_premium_bps, "mark over oracle in bps"),
    "oi_chg_5m_pct": (_oi_chg(300), "open-interest change over 5 min in percent"),
    "trend_dir": (_board("trend", "dir", 30_000), "Trend scanner direction score (-1..1)"),
    "crowding": (_board("crowding", None, 120_000), "funding/OI crowding score (-1 shorts .. 1 longs)"),
    "squeeze_on": (_squeeze_on, "1 while a volatility squeeze is on, else 0"),
    "hour_utc": (_hour_utc, "hour of day UTC (0..23)"),
}


def _safe(fn: Callable[[MarketState, int], Any]) -> Callable[[MarketState, int], float | None]:
    def f(st: MarketState, now_ms: int) -> float | None:
        try:
            v = fn(st, now_ms)
        except Exception:  # noqa: BLE001 - a feature must never break a scan
            return None
        if v is None or isinstance(v, bool):
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    f.__name__ = getattr(fn, "__name__", "feature")
    return f


FEATURES: dict[str, Callable[[MarketState, int], float | None]] = {k: _safe(v[0]) for k, v in FEATURE_INFO.items()}
FEATURE_DOCS: dict[str, str] = {k: v[1] for k, v in FEATURE_INFO.items()}
BOOK_FEATURES = frozenset({"book_obi", "mp_dev_hs", "depth_imb_10", "depth_pct"})


def snapshot(st: MarketState, now_ms: int) -> dict[str, float | None]:
    """All feature values for one coin (dashboard / strategist context)."""
    return {k: fn(st, now_ms) for k, fn in FEATURES.items()}


def _cmp(x: float, op: str, v: float) -> bool:
    return x > v if op == ">" else x >= v if op == ">=" else x < v if op == "<" else x <= v


# ======================================================================= validation
def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_rule(rule: dict) -> tuple[bool, list[str]]:
    """Check a rule dict against the contract. Returns (ok, errors). Extra keys are ignored."""
    if not isinstance(rule, dict):
        return False, ["rule must be a dict"]
    err: list[str] = []
    rid = rule.get("id")
    if not isinstance(rid, str) or not _ID_RE.match(rid):
        err.append("id must be 1-40 chars of [A-Za-z0-9_-]")
    if not isinstance(rule.get("name"), str) or not rule.get("name", "").strip():
        err.append("name must be a non-empty string")
    if rule.get("family") not in FAMILIES:
        err.append(f"family must be one of {FAMILIES}")
    side = rule.get("side")
    if isinstance(side, bool) or side not in (1, -1):
        err.append("side must be 1 or -1")
    conds = rule.get("conditions")
    if not isinstance(conds, list) or not 1 <= len(conds) <= MAX_CONDITIONS:
        err.append(f"conditions must be a list of 1..{MAX_CONDITIONS}")
    else:
        for i, c in enumerate(conds):
            if not isinstance(c, dict):
                err.append(f"condition {i} must be a dict")
                continue
            if c.get("feature") not in FEATURES:
                err.append(f"condition {i}: unknown feature {c.get('feature')!r}")
            if c.get("op") not in OPS:
                err.append(f"condition {i}: op must be one of {OPS}")
            if not _num(c.get("value")):
                err.append(f"condition {i}: value must be a finite number")
    for k, (lo, hi) in RANGES.items():
        v = rule.get(k)
        if not _num(v) or not lo <= v <= hi:
            err.append(f"{k} must be a number in [{lo:g}, {hi:g}]")
    if rule.get("entry_style") not in ENTRY_STYLES:
        err.append(f"entry_style must be one of {ENTRY_STYLES}")
    return not err, err


# ======================================================================= scanner
class RuleScanner(BaseScanner):
    """A BaseScanner driven by a validated rule dict.

    ``RuleScanner(cfg, store, tracker, now_ms, rule)``; raises ValueError on an
    invalid rule. horizon_s / edge_prior_bps / cooldown_s live in ``self._p`` so
    the lab can perturb them within ``param_bounds``; conditions come from the rule.
    """
    name = "Rule"            # replaced per instance by f"Rule:{id}"
    family = "MICRO"         # replaced per instance by the rule's family
    triggers = SEC
    cadence_ms = 1000
    warmup_s = 0             # warm-up = every feature available
    params: ClassVar[dict[str, Any]] = {}
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "horizon_s": RANGES["horizon_s"], "edge_prior_bps": (0.5, 10.0), "cooldown_s": RANGES["cooldown_s"],
    }

    def __init__(self, cfg, store, tracker, now_ms: int, rule: dict):
        ok, errs = validate_rule(rule)
        if not ok:
            raise ValueError("invalid rule: " + "; ".join(errs))
        self.rule = {k: rule[k] for k in ("id", "name", "family", "side", "conditions", "horizon_s",
                                          "edge_prior_bps", "entry_style", "cooldown_s")}
        self.rule["conditions"] = [{"feature": c["feature"], "op": c["op"], "value": float(c["value"])}
                                   for c in rule["conditions"]]
        self.rule_id = str(rule["id"])
        self.name = f"Rule:{self.rule_id}"
        self.family = str(rule["family"])
        self.side = int(rule["side"])
        self.entry_style = str(rule["entry_style"])
        self.conditions = [(c["feature"], FEATURES[c["feature"]], c["op"], c["value"])
                           for c in self.rule["conditions"]]
        self.needs_book = any(f in BOOK_FEATURES for f, *_ in self.conditions)
        super().__init__(cfg, store, tracker, now_ms)
        self._p = {"horizon_s": float(rule["horizon_s"]), "edge_prior_bps": float(rule["edge_prior_bps"]),
                   "cooldown_s": float(rule["cooldown_s"])}
        for k, v in (("shadow", False), ("variant_id", "live"), ("cooldown_scale", 1.0)):
            if not hasattr(self, k):
                setattr(self, k, v)

    def to_rule(self) -> dict:
        """The rule with the current (possibly lab-tuned) numeric params."""
        r = dict(self.rule)
        r["conditions"] = [dict(c) for c in self.rule["conditions"]]
        for k in ("horizon_s", "edge_prior_bps", "cooldown_s"):
            r[k] = self._p[k]
        return r

    def values(self, st: MarketState, now_ms: int) -> dict[str, float | None]:
        return {f: fn(st, now_ms) for f, fn, _, _ in self.conditions}

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        side = self.side
        if not self.common_ok(st, now_ms, side):
            return None
        vals: dict[str, float] = {}
        excess = 0.0
        for f, fn, op, v in self.conditions:
            x = vals.get(f)
            if x is None:
                x = fn(st, now_ms)
                if x is None:
                    return None
                vals[f] = x
            if not _cmp(x, op, v):
                return None
            excess += clip(abs(x - v) / max(abs(v), 0.5), 0.0, 1.0)
        strength = clip(0.5 + 0.5 * excess / len(self.conditions))
        h = float(self.p("horizon_s"))
        sh = st.sig(h)
        edge = max(float(self.p("edge_prior_bps")), 0.01)   # emit needs a positive prior
        return self.emit(st, now_ms, side, strength, edge, h, 5000, mode="", family=self.family,
                         entry_style=self.entry_style, setup_key=self.rule_id,
                         cooldown_s=float(self.p("cooldown_s")),
                         tp_bps=max(sh, 4.5), sl_bps=max(0.8 * sh, 3.0), time_stop_s=2.0 * h,
                         rule_id=self.rule_id, **{f"f_{k}": round(x, 4) for k, x in vals.items()})
