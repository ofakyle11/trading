"""RegimeAnalyst (claude-sonnet-5-5), spec 8.3.

Deterministic baseline every 30 s (feature pack -> first-match classifier ->
hysteresis -> family multipliers / biases / global_risk_mult); an LLM overlay
every 300 s and on shocks, validated and clamped in code, expiring after 600 s.
Publishes RegimeState on the retained topic "regime".
"""
from __future__ import annotations

import asyncio
import json
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping

from ..core.agent import BaseAgent
from ..core.models import FAMILIES, REGIMES, CoinRegime, RegimeState
from ..llm.client import load_prompt

# family -> (trend, range, chop, high-vol event), spec 7.4
FAMILY_TABLE: dict[str, tuple[float, float, float, float]] = {
    "MICRO": (1.0, 1.1, 0.9, 0.5),
    "MOMO": (1.3, 0.6, 0.5, 0.7),
    "REVERT": (0.7, 1.3, 0.9, 0.3),
    "SWEEP": (0.9, 1.1, 1.0, 0.8),
    "XASSET": (1.1, 0.9, 0.8, 0.6),
    "CARRY": (1.0, 1.0, 0.8, 0.3),
}
_COL = {"TREND_UP": 0, "TREND_DOWN": 0, "RANGE": 1, "CHOP": 2, "HIGH_VOL_EVENT": 3}
TRENDS = ("TREND_UP", "TREND_DOWN")
HV = "HIGH_VOL_EVENT"

MAX_STEP = 0.15
CONFIRM_TICKS = 2
DWELL_S = 180
HV_EXIT_S = 300
GRM_RISE_PER_5MIN = 0.25

FEATURES = ("ret_5m", "ret_15m", "ret_60m", "sig_5", "sig_15", "sig_60", "vol_ratio", "vol_z", "jump_z",
            "atr_14", "er_15", "t_30", "ema_spread", "adx_14", "vr_5", "ac_1", "range_pos", "bbw_pct",
            "spread", "spread_z", "depth_10", "depth_ratio", "book_imb", "tfi_5m", "vol_z5", "funding",
            "premium", "oi_chg_15m", "beta_btc", "corr_btc", "news_bias")


def table_mult(label: str) -> dict[str, float]:
    i = _COL.get(label, 2)
    return {f: FAMILY_TABLE[f][i] for f in FAMILIES}


def base_bias(label: str) -> tuple[float, float]:
    if label == "TREND_UP":
        return 1.15, 0.70
    if label == "TREND_DOWN":
        return 0.70, 1.15
    return 1.0, 1.0


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _step(cur: float, tgt: float, mx: float = MAX_STEP) -> float:
    return cur + _clamp(tgt - cur, -mx, mx)


# ------------------------------------------------------------------ maths
def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _ema(xs, n):
    a = 2.0 / (n + 1)
    e = xs[0]
    for x in xs[1:]:
        e += a * (x - e)
    return e


def _ols_t(ys) -> float:
    n = len(ys)
    if n < 3:
        return 0.0
    xm = (n - 1) / 2.0
    ym = _mean(ys)
    sxx = sum((i - xm) ** 2 for i in range(n))
    b = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / sxx
    a = ym - b * xm
    sse = sum((y - (a + b * i)) ** 2 for i, y in enumerate(ys))
    se = math.sqrt(sse / (n - 2) / sxx) if sse > 0 else 0.0
    if se <= 0:
        return 0.0 if b == 0 else math.copysign(50.0, b)
    return _clamp(b / se, -50.0, 50.0)


def _adx(h, l, c, n=14) -> float:
    if len(c) < 2 * n + 1:
        return 0.0
    trs, pdm, mdm = [], [], []
    for i in range(1, len(c)):
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm.append(up if up > dn and up > 0 else 0.0)
        mdm.append(dn if dn > up and dn > 0 else 0.0)
        trs.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    atr, p, m = sum(trs[:n]), sum(pdm[:n]), sum(mdm[:n])
    dxs = []
    for i in range(n, len(trs)):
        atr = atr - atr / n + trs[i]
        p = p - p / n + pdm[i]
        m = m - m / n + mdm[i]
        if atr <= 0:
            continue
        pdi, mdi = 100 * p / atr, 100 * m / atr
        dxs.append(100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi > 0 else 0.0)
    if not dxs:
        return 0.0
    adx = _mean(dxs[:n])
    for d in dxs[n:]:
        adx = (adx * (n - 1) + d) / n
    return adx


def candle_features(candles: list, btc_rets: list[float] | None = None) -> dict[str, float]:
    """Bar-derived features from a list of closed 1m candles (oldest first)."""
    c = [x.c for x in candles]
    h = [x.h for x in candles]
    l = [x.l for x in candles]
    v = [x.v for x in candles]
    n = len(c)
    lc = [math.log(x) for x in c]
    r = [(lc[i] - lc[i - 1]) * 1e4 for i in range(1, n)]
    f: dict[str, float] = {}
    for w in (5, 15, 60):
        f[f"ret_{w}m"] = (lc[-1] - lc[-1 - min(w, n - 1)]) * 1e4
    sig = {w: max(_std(r[-w:]), 1e-6) for w in (5, 15, 60)}
    f["sig_5"], f["sig_15"], f["sig_60"] = sig[5], sig[15], sig[60]
    f["vol_ratio"] = sig[5] / sig[60]
    v60 = v[-61:-1] or v
    sv = _std(v60)
    f["vol_z"] = (v[-1] - _mean(v60)) / sv if sv > 0 else 0.0
    # last 1m return vs the 60-bar mean/std: a steady trend is not a jump
    f["jump_z"] = (r[-1] - _mean(r[-61:-1] or r)) / sig[60] if r else 0.0
    trs = [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(max(1, n - 14), n)]
    atr_px = _mean(trs)
    f["atr_14"] = atr_px / c[-1] * 1e4 if c[-1] > 0 else 0.0
    seg = c[-16:]
    path = sum(abs(seg[i] - seg[i - 1]) for i in range(1, len(seg)))
    f["er_15"] = abs(seg[-1] - seg[0]) / path if path > 0 else 0.0
    f["t_30"] = _ols_t(lc[-30:])
    f["ema_spread"] = (_ema(c[-60:], 8) - _ema(c[-60:], 21)) / atr_px if atr_px > 0 else 0.0
    f["adx_14"] = _adx(h, l, c, 14)
    r60 = r[-60:]
    var1 = _std(r60) ** 2
    r5 = [sum(r60[i:i + 5]) for i in range(0, len(r60) - 4)]
    f["vr_5"] = (_std(r5) ** 2) / (5 * var1) if var1 > 0 and len(r5) > 2 else 1.0
    if len(r60) > 2 and var1 > 0:
        m = _mean(r60)
        f["ac_1"] = sum((r60[i] - m) * (r60[i - 1] - m) for i in range(1, len(r60))) / (
            sum((x - m) ** 2 for x in r60))
    else:
        f["ac_1"] = 0.0
    hi, lo = max(h[-60:]), min(l[-60:])
    f["range_pos"] = (c[-1] - lo) / (hi - lo) if hi > lo else 0.5
    widths = []
    for i in range(20, n + 1):
        w = c[i - 20:i]
        m = _mean(w)
        widths.append(4 * _std(w) / m if m > 0 else 0.0)
    f["bbw_pct"] = sum(1 for x in widths if x <= widths[-1]) / len(widths) if widths else 0.5
    v5 = [sum(v[i:i + 5]) for i in range(max(0, n - 60), n - 4, 5)]
    s5 = _std(v5[:-1])
    f["vol_z5"] = (sum(v[-5:]) - _mean(v5[:-1])) / s5 if s5 > 0 else 0.0
    if btc_rets:
        k = min(len(btc_rets), len(r), 60)
        a, b = r[-k:], btc_rets[-k:]
        vb = _std(b) ** 2
        if k > 5 and vb > 0:
            ma, mb = _mean(a), _mean(b)
            cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (k - 1)
            f["beta_btc"] = cov / vb
            sa = _std(a)
            f["corr_btc"] = cov / (sa * math.sqrt(vb)) if sa > 0 else 0.0
        else:
            f["beta_btc"], f["corr_btc"] = 1.0, 0.0
    else:
        f["beta_btc"], f["corr_btc"] = 1.0, 1.0
    return f


def classify(f: Mapping[str, float]) -> str:
    if (f.get("vol_ratio", 1) >= 2.5 or abs(f.get("jump_z", 0)) >= 5 or f.get("spread_z", 0) >= 4
            or f.get("depth_collapse", 0) >= 1):
        return HV
    t, es, r15 = f.get("t_30", 0), f.get("ema_spread", 0), f.get("ret_15m", 0)
    if f.get("er_15", 0) >= 0.35 and abs(t) >= 2.0 and abs(es) >= 0.25:
        if t > 0 and es > 0 and r15 > 0:
            return "TREND_UP"
        if t < 0 and es < 0 and r15 < 0:
            return "TREND_DOWN"
    if f.get("er_15", 1) <= 0.20 and f.get("vr_5", 9) <= 0.90 and f.get("vol_ratio", 9) <= 1.3:
        return "RANGE"
    return "CHOP"


def hv_trigger(f: Mapping[str, float]) -> bool:
    return classify(f) == HV


def holds(label: str, f: Mapping[str, float]) -> bool:
    """Schmitt exits: does the current label still hold under the looser bounds?"""
    if label in TRENDS:
        sgn = 1 if label == "TREND_UP" else -1
        return f.get("er_15", 0) >= 0.25 and abs(f.get("t_30", 0)) >= 1.2 and f.get("t_30", 0) * sgn > 0
    if label == "RANGE":
        return f.get("er_15", 1) <= 0.28 and f.get("vol_ratio", 9) <= 1.6
    if label == HV:
        return not (f.get("vol_ratio", 9) < 1.8 and abs(f.get("jump_z", 9)) < 3 and f.get("spread_z", 9) < 2.5)
    return False


def trend_score(f: Mapping[str, float]) -> float:
    t = _clamp(f.get("ema_spread", 0.0), -1.0, 1.0)
    return t if (f.get("adx_14", 0) >= 20 or abs(f.get("t_30", 0)) >= 2) else t / 2


@dataclass
class _CoinState:
    label: str = "CHOP"
    since_ms: int = 0
    pending: str | None = None
    pending_n: int = 0
    mult: dict = field(default_factory=lambda: table_mult("CHOP"))
    long_bias: float = 1.0
    short_bias: float = 1.0
    hv_calm_since: int = 0
    init: bool = False


def step_hysteresis(cs: _CoinState, raw: str, f: Mapping[str, float], now: int) -> str:
    """Advance one coin's label. Returns the (possibly unchanged) label."""
    if not cs.init:
        cs.label, cs.since_ms, cs.init = raw, now, True
        cs.pending, cs.pending_n = None, 0
        return cs.label
    if raw == HV and cs.label != HV:
        cs.label, cs.since_ms, cs.pending, cs.pending_n, cs.hv_calm_since = HV, now, None, 0, 0
        return cs.label
    if cs.label == HV:
        if holds(HV, f):
            cs.hv_calm_since = 0
            return cs.label
        if not cs.hv_calm_since:
            cs.hv_calm_since = now
        if now - cs.since_ms >= HV_EXIT_S * 1000 and now - cs.hv_calm_since >= 0:
            cs.label, cs.since_ms, cs.pending, cs.pending_n = "CHOP", now, None, 0
        return cs.label
    cand = cs.label if holds(cs.label, f) else raw
    if cand == cs.label:
        cs.pending, cs.pending_n = None, 0
        return cs.label
    if cand == cs.pending:
        cs.pending_n += 1
    else:
        cs.pending, cs.pending_n = cand, 1
    if cs.pending_n >= CONFIRM_TICKS and now - cs.since_ms >= DWELL_S * 1000:
        cs.label, cs.since_ms, cs.pending, cs.pending_n = cand, now, None, 0
    return cs.label


REGIME_SCHEMA: dict = {
    "type": "object", "additionalProperties": False, "required": ["market", "coins"],
    "properties": {
        "market": {"type": "object", "additionalProperties": False,
                   "required": ["label", "global_risk_mult", "confidence", "summary"],
                   "properties": {"label": {"type": "string", "enum": list(REGIMES)},
                                  "global_risk_mult": {"type": "number"},
                                  "confidence": {"type": "number"},
                                  "summary": {"type": "string"}}},
        "coins": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["coin", "regime", "confidence", "long_bias", "short_bias", "family_mult", "reason"],
            "properties": {
                "coin": {"type": "string"},
                "regime": {"type": "string", "enum": list(REGIMES)},
                "confidence": {"type": "number"},
                "long_bias": {"type": "number"},
                "short_bias": {"type": "number"},
                "family_mult": {"type": "object", "additionalProperties": False, "required": list(FAMILIES),
                                "properties": {f: {"type": "number"} for f in FAMILIES}},
                "reason": {"type": "string"}}}}},
}


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def validate_overlay(resp: Any, base: Mapping[str, CoinRegime], feats: Mapping[str, Mapping[str, float]],
                     base_global: float, max_clamped_frac: float = 0.30) -> dict | None:
    """Validate and clamp an LLM regime response (spec 8.3).

    Returns {"global_risk_mult", "market_label", "summary", "coins": {coin: dict}} or
    None when the response is malformed or more than 30 % of fields needed clamping.
    """
    if not isinstance(resp, dict) or not isinstance(resp.get("market"), dict) \
            or not isinstance(resp.get("coins"), list):
        return None
    total = clamped = 0
    mk = resp["market"]
    total += 4   # label, global_risk_mult, confidence, summary
    if mk.get("label") not in REGIMES:
        clamped += 1
    mc = _num(mk.get("confidence"))
    if mc is None or not 0 <= mc <= 1:
        clamped += 1
    g = _num(mk.get("global_risk_mult"))
    if g is None:
        g, clamped = base_global, clamped + 1
    elif g > base_global or g < 0.25:
        g, clamped = _clamp(g, 0.25, base_global), clamped + 1
    out = {"global_risk_mult": g, "market_label": mk.get("label") if mk.get("label") in REGIMES else None,
           "summary": str(mk.get("summary") or "")[:300], "coins": {}}
    for c in resp["coins"]:
        if not isinstance(c, dict) or c.get("coin") not in base:
            total += 1
            clamped += 1
            continue
        coin = c["coin"]
        b = base[coin]
        f = feats.get(coin, {})
        total += 10
        conf = _num(c.get("confidence"))
        if conf is None or not 0 <= conf <= 1:
            clamped += 1
            conf = _clamp(conf if conf is not None else 0.0, 0.0, 1.0)
        label = c.get("regime")
        ok = label in REGIMES
        if ok and label != b.regime:
            if conf < 0.6:
                ok = False
            elif b.regime == HV and hv_trigger(f):
                ok = False
            elif {label, b.regime} == set(TRENDS):
                ok = False
            elif label in TRENDS and b.regime in ("RANGE", "CHOP"):
                t = f.get("t_30", 0.0)
                sgn = 1 if label == "TREND_UP" else -1
                if abs(t) < 1.5 or t * sgn <= 0:
                    ok = False
        if not ok:
            clamped += 1
            label = b.regime
        tbl = table_mult(label)
        fm_in = c.get("family_mult") if isinstance(c.get("family_mult"), dict) else {}
        fm = {}
        for fam in FAMILIES:
            v = _num(fm_in.get(fam))
            lo, hi = max(0.25, tbl[fam] - 0.3), min(1.5, tbl[fam] + 0.3)
            if v is None:
                v, clamped = tbl[fam], clamped + 1
            elif not lo <= v <= hi:
                v, clamped = _clamp(v, lo, hi), clamped + 1
            fm[fam] = round(v, 4)
        biases = []
        for key, bv in (("long_bias", b.long_bias), ("short_bias", b.short_bias)):
            v = _num(c.get(key))
            lo, hi = max(0.5, bv - 0.15), min(1.2, bv + 0.15)
            if lo > hi:
                lo = hi = _clamp(bv, 0.5, 1.2)
            if v is None:
                v, clamped = bv, clamped + 1
            elif not lo - 1e-9 <= v <= hi + 1e-9:
                v, clamped = _clamp(v, lo, hi), clamped + 1
            biases.append(v)
        out["coins"][coin] = {"regime": label, "confidence": conf, "long_bias": biases[0],
                              "short_bias": biases[1], "family_mult": fm,
                              "reason": str(c.get("reason") or "")[:200]}
    if total and clamped / total > max_clamped_frac:
        return None
    return out


class RegimeAnalyst(BaseAgent):
    name: ClassVar[str] = "Regime"

    def __init__(self, ctx, llm: Any = None):
        super().__init__(ctx)
        self.rc = self.cfg.intel.regime
        self.llm = llm
        self.states: dict[str, _CoinState] = {}
        self.features: dict[str, dict[str, float]] = {}
        self.baseline: dict[str, CoinRegime] = {}
        self.grm = 1.0
        self.grm_ts = 0
        self.base_grm = 1.0
        self.overlay: dict | None = None
        self.overlay_until = 0
        self.seq = 0
        self.last: RegimeState | None = None
        self.mode = "baseline"
        self._llm_times: deque[int] = deque()
        self._last_llm = 0
        self._last_shock = 0
        self._llm_task: asyncio.Task | None = None
        self._system: str | None = None
        self.market_feats: dict[str, float] = {}

    async def on_start(self) -> None:
        self.every(float(self.rc.baseline_interval_s), self.tick, "baseline", initial_delay_s=1.0)

    def status(self) -> dict:
        return {"mode": self.mode, "coins": len(self.baseline), "grm": self.grm,
                "overlay": bool(self.overlay and self.clock.now_ms() < self.overlay_until)}

    # ------------------------------------------------------------ features
    def _coins(self) -> list[str]:
        mk = self.ctx.market
        uni = list(getattr(mk, "universe", []) or [])
        return uni or list(getattr(mk, "states", {}).keys())

    def coin_features(self, coin: str, now: int, btc_rets: list[float] | None) -> dict[str, float] | None:
        st = self.ctx.market.states.get(coin)
        if st is None:
            return None
        cs = [x for x in st.candles.buf if getattr(x, "closed", True)]
        if len(cs) < int(self.rc.warmup_candles):
            return None
        f = candle_features(cs[-240:], btc_rets if coin != "BTC" else None)
        if coin == "BTC":
            f["beta_btc"], f["corr_btc"] = 1.0, 1.0
        sp = st.spread_bps if math.isfinite(st.spread_bps) else 0.0
        f["spread"] = sp
        sq = st.spread_1h
        if len(sq) >= 30:
            med = sq.median()
            mad = sq.mad() if hasattr(sq, "mad") else 0.0
            f["spread_z"] = (sp - med) / max(1.4826 * mad, 0.05 * max(med, 0.1))
        else:
            f["spread_z"] = 0.0
        bd, ad = st.depth_usd(1, 10), st.depth_usd(-1, 10)
        f["depth_10"] = min(bd, ad)
        dq = st.depth_q
        dmed = dq.median() if len(dq) >= 30 else 0.0
        f["depth_ratio"] = f["depth_10"] / dmed if dmed > 0 else 1.0
        f["depth_collapse"] = 1.0 if dmed > 0 and f["depth_ratio"] < 0.15 else 0.0
        f["book_imb"] = (bd - ad) / (bd + ad) if bd + ad > 0 else 0.0
        f["tfi_5m"] = st.tfi(300)
        ctx = st.ctx
        f["funding"] = ctx.funding_hr if ctx else 0.0
        f["premium"] = (ctx.premium or 0.0) if ctx else 0.0
        f["oi_chg_15m"] = st.oi_change(900, now)
        sc = self.bus.last("intel.score")
        f["news_bias"] = float(sc.news_bias.get(coin, 0.0)) if sc is not None else 0.0
        return f

    # ------------------------------------------------------------ baseline
    def tick(self) -> RegimeState:
        now = self.clock.now_ms()
        coins = self._coins()
        btc = self.ctx.market.states.get("BTC")
        btc_rets = None
        if btc is not None and len(btc.candles) >= 2:
            cl = [x.c for x in list(btc.candles.buf)[-61:]]
            btc_rets = [math.log(cl[i] / cl[i - 1]) * 1e4 for i in range(1, len(cl))]
        feats: dict[str, dict[str, float]] = {}
        out: dict[str, CoinRegime] = {}
        for coin in coins:
            try:
                f = self.coin_features(coin, now, btc_rets)
            except Exception as e:
                self.record_error(e, f"features:{coin}")
                f = None
            st = self.ctx.market.states.get(coin)
            sig1m = st.sigma_1m_bps if st is not None else 0.0
            if f is None:
                out[coin] = CoinRegime(coin, "CHOP", 0.3, 1.0, 1.0, {fm: 1.0 for fm in FAMILIES}, 0.0,
                                       sig1m, 1.0, 1.0, now, "warmup")
                continue
            feats[coin] = f
            raw = classify(f)
            cs = self.states.setdefault(coin, _CoinState(mult={fm: 1.0 for fm in FAMILIES}))
            label = step_hysteresis(cs, raw, f, now)
            tgt = table_mult(label)
            cs.mult = {fm: round(_step(cs.mult.get(fm, 1.0), tgt[fm]), 4) for fm in FAMILIES}
            lb, sb = base_bias(label)
            cs.long_bias, cs.short_bias = _step(cs.long_bias, lb), _step(cs.short_bias, sb)
            conf = 0.5 if label == "CHOP" else 0.7
            out[coin] = CoinRegime(coin, label, conf, round(cs.long_bias, 4), round(cs.short_bias, 4),
                                   dict(cs.mult), trend_score(f), sig1m, f.get("beta_btc", 1.0),
                                   f.get("vol_ratio", 1.0), cs.since_ms, "baseline")
            if st is not None:
                st.board["beta_btc"] = (now, f.get("beta_btc", 1.0))
        self.features = feats
        self.baseline = out
        # global risk multiplier
        n = len(feats)
        pct_hv = sum(1 for c in feats if out[c].regime == HV) / n if n else 0.0
        btc_hv = "BTC" in out and out["BTC"].regime == HV
        dr = sorted(f.get("depth_ratio", 1.0) for f in feats.values())
        sz = sorted(f.get("spread_z", 0.0) for f in feats.values())
        med_dr = dr[len(dr) // 2] if dr else 1.0
        med_sz = sz[len(sz) // 2] if sz else 0.0
        if btc_hv or pct_hv >= 0.4:
            target = 0.5
        elif med_dr < 0.5 or med_sz > 2.0:
            target = 0.75
        else:
            target = 1.0
        self.base_grm = target
        if not self.grm_ts or target <= self.grm:
            self.grm = target
        else:
            cap = GRM_RISE_PER_5MIN * (now - self.grm_ts) / 300_000
            self.grm = min(target, self.grm + cap)
        self.grm_ts = now
        sig = sorted(r.sigma_1m_bps for r in out.values())
        self.market_feats = {
            "pct_high_vol": pct_hv, "median_spread_z": med_sz, "median_depth_ratio": med_dr,
            "sigma_median_bps": sig[len(sig) // 2] if sig else 0.0,
            "breadth": (sum(1 for f in feats.values() if f.get("ret_15m", 0) > 0) / n) if n else 0.5,
            "dispersion": _std([f.get("ret_15m", 0) for f in feats.values()]),
            "avg_corr": _mean([f.get("corr_btc", 0) for c, f in feats.items() if c != "BTC"]),
        }
        state = self._publish(now)
        self._maybe_llm(now)
        return state

    def _market_label(self, coins: Mapping[str, CoinRegime]) -> str:
        if self.grm <= 0.5 and any(c.regime == HV for c in coins.values()):
            return HV
        if "BTC" in coins:
            return coins["BTC"].regime
        cnt: dict[str, int] = {}
        for c in coins.values():
            cnt[c.regime] = cnt.get(c.regime, 0) + 1
        return max(cnt, key=cnt.get) if cnt else "CHOP"

    def _publish(self, now: int) -> RegimeState:
        coins = dict(self.baseline)
        grm = self.grm
        summary = ""
        mode = "baseline"
        ov = self.overlay if self.overlay and now < self.overlay_until else None
        if ov:
            mode = "llm"
            summary = ov.get("summary", "")
            grm = min(grm, ov["global_risk_mult"])
            for coin, o in ov["coins"].items():
                b = coins.get(coin)
                if b is None or b.source == "warmup":
                    continue
                if b.regime == HV and hv_trigger(self.features.get(coin, {})) and o["regime"] != HV:
                    continue
                if {b.regime, o["regime"]} == set(TRENDS):
                    continue
                coins[coin] = CoinRegime(coin, o["regime"], o["confidence"], o["long_bias"], o["short_bias"],
                                         o["family_mult"], b.trend_score, b.sigma_1m_bps, b.beta_btc,
                                         b.vol_ratio, b.since_ts if o["regime"] == b.regime else now, "llm")
        else:
            self.overlay = None
        self.mode = mode
        self.seq += 1
        sig = sorted(r.sigma_1m_bps for r in coins.values())
        msg = RegimeState(now, self.seq, coins, self._market_label(coins), round(grm, 4),
                          sig[len(sig) // 2] if sig else 0.0, mode, summary)
        for coin, cr in coins.items():
            st = self.ctx.market.states.get(coin)
            if st is not None:
                st.board["regime"] = (now, cr.regime)
        self.last = msg
        self.publish("regime", msg)
        return msg

    # ------------------------------------------------------------ LLM
    def _shock(self) -> bool:
        f = self.features
        sh = self.rc.shock
        jz = float(sh.jump_z)
        if "BTC" in f and abs(f["BTC"].get("jump_z", 0)) >= jz:
            return True
        if sum(1 for x in f.values() if abs(x.get("jump_z", 0)) >= jz) >= int(sh.n_coins):
            return True
        vr = sorted(x.get("vol_ratio", 1) for x in f.values())
        if vr and vr[len(vr) // 2] > float(sh.mkt_vol_ratio):
            return True
        return any(s.label == HV and s.since_ms == self.clock.now_ms() for s in self.states.values())

    def _maybe_llm(self, now: int) -> None:
        if self.llm is None or not getattr(self.llm, "available", False) or not self.features:
            return
        if self._llm_task is not None and not self._llm_task.done():
            return
        sh = self.rc.shock
        while self._llm_times and now - self._llm_times[0] > 86_400_000:
            self._llm_times.popleft()
        periodic = now - self._last_llm >= float(self.rc.llm_interval_s) * 1000
        shock = False
        if not periodic and self._shock():
            hour = sum(1 for t in self._llm_times if now - t <= 3_600_000)
            shock = (now - self._last_shock >= float(sh.min_gap_s) * 1000 and hour < int(sh.max_per_hour)
                     and len(self._llm_times) < int(sh.max_per_day))
        if not (periodic or shock):
            return
        self._last_llm = now
        if shock:
            self._last_shock = now
        self._llm_times.append(now)
        self._llm_task = asyncio.ensure_future(self.run_llm("shock" if shock else "periodic"))

    def user_text(self) -> str:
        cols = ["coin", "baseline"] + [c for c in FEATURES]
        lines = [",".join(cols)]
        for coin, f in sorted(self.features.items()):
            b = self.baseline.get(coin)
            lines.append(",".join([coin, b.regime if b else "CHOP"] +
                                  [f"{f.get(k, 0.0):.4g}" for k in FEATURES]))
        mk = {k: round(v, 4) for k, v in self.market_feats.items()}
        mk["baseline_market_label"] = self._market_label(self.baseline)
        mk["baseline_global_risk_mult"] = round(self.grm, 4)
        return ("Baseline feature table (CSV):\n" + "\n".join(lines) + "\n\nMarket:\n"
                + json.dumps(mk, sort_keys=True) + "\n\nReturn only changes.")

    async def run_llm(self, purpose: str) -> bool:
        if self._system is None:
            self._system = load_prompt("regime")
        lc = self.cfg.llm
        base, feats, grm = dict(self.baseline), dict(self.features), self.grm
        try:
            resp = await self.llm.call(self.name, str(lc.sonnet_model), self._system, self.user_text(),
                                       REGIME_SCHEMA, int(lc.max_tokens.regime), float(lc.timeouts_s.regime),
                                       purpose)
        except Exception as e:
            self.log.warning("regime llm call raised: %s", e)
            return False
        if resp is None:
            return False
        ov = validate_overlay(resp, base, feats, grm)
        if ov is None:
            self.log.info("regime overlay discarded (malformed or > 30%% clamped)")
            return False
        now = self.clock.now_ms()
        self.overlay = ov
        self.overlay_until = now + int(float(self.rc.overlay_ttl_s) * 1000)
        self._publish(now)
        return True
