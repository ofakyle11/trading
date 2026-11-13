"""LiquidationAgent (SWEEP; also the cascade risk flag).

No public HL liquidation flag, so a proxy score over 10 s drives a per-coin
state machine IDLE -> CASCADE -> EXHAUSTED -> COOLDOWN -> IDLE.
While in CASCADE it writes ``st.board["cascade"] = (now, {"dir", "leg_bps"})``
and pops the key as soon as it leaves CASCADE. Continuation is emitted as
confirm only; the reversal at exhaustion may be primary.

Adaptations: ``levels_consumed_2s`` = distinct trade prices printed in the
cascade direction during the last 2 s, minus one; ``depth_hit`` = USD depth
within 10 bps on the side being hit, vs its 5-min EW mean (frozen during a
cascade). ``binance_liq_usd_10s`` p95 comes from a 24 h rolling quantile of
10 s sums sampled every 10 s; missing Binance / OI components are dropped and
the weights renormalised.
"""
from __future__ import annotations

import math
from typing import ClassVar

from ..data.indicators import EWMean, RollingQuantile, clip
from ..data.market_state import BBO, BOOK, REF, SEC, TRADE
from .base import BaseScanner

IDLE, CASCADE, EXHAUSTED, COOLDOWN = "IDLE", "CASCADE", "EXHAUSTED", "COOLDOWN"
WEIGHTS = (0.25, 0.2, 0.2, 0.15, 0.1, 0.1)


def cascade_score(z_sv_10: float, ret_10_sig: float, doi_30s: float | None, liq_ratio: float | None,
                  depth_frac: float | None, levels_2s: float) -> tuple[float, tuple[float, ...]]:
    """Proxy score. ``ret_10_sig`` = |ret_10|/sig(10); ``doi_30s`` fractional OI change
    (None if unknown); ``liq_ratio`` = Binance liq USD 10 s / p95 (None if unavailable);
    ``depth_frac`` = depth_hit/mean_5m (None if unknown)."""
    c1 = clip((abs(z_sv_10) - 3.0) / 3.0)
    c2 = clip((abs(ret_10_sig) - 2.0) / 2.0)
    c3 = clip(-doi_30s / 0.003) if doi_30s is not None else None
    c4 = clip(liq_ratio) if liq_ratio is not None else None
    c5 = clip(1.0 - depth_frac) if depth_frac is not None else None
    c6 = clip(levels_2s / 5.0)
    comps = (c1, c2, c3, c4, c5, c6)
    num = den = 0.0
    for w, c in zip(WEIGHTS, comps):
        if c is None:
            continue
        num += w * c
        den += w
    score = num / den if den > 0 else 0.0
    return score, tuple(-1.0 if c is None else c for c in comps)


class LiquidationAgent(BaseScanner):
    name = "Liquidation"
    family = "SWEEP"
    triggers = TRADE | SEC | BOOK | BBO | REF
    cadence_ms = 250
    warmup_s = 600
    needs_book = False
    allow_in_cascade = True
    params = {
        "score_on": 0.6, "calm_z": 1.5, "calm_s": 3, "no_ext_s": 5, "depth_back": 0.7, "spread_back": 1.5,
        "no_liq_s": 3, "timeout_s": 90, "cooldown_s": 120, "min_leg": 15.0, "min_leg_sig": 3.0,
        "btc_leg_frac": 0.5, "depth_bps": 10.0, "depth_hl_s": 300, "liq_window": 8640,   # 24 h of 10 s sums
        "oi_max_age_ms": 60_000,
        "edge_k": 0.25, "horizon_s": 150, "ttl_ms": 8000, "tp_k": 0.35, "tp_min": 6.0, "sl_min": 4.0,
        "sl_k": 0.15, "time_stop_s": 240, "cont_ttl_ms": 3000, "cont_horizon_s": 30,
    }
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "score_on": (0.4, 0.85), "calm_z": (0.75, 3.0), "depth_back": (0.4, 0.95), "spread_back": (1.1, 3.0),
        "min_leg": (8.0, 30.0), "min_leg_sig": (1.5, 6.0), "btc_leg_frac": (0.25, 1.0),
    }   # edge_k/tp_k/sl_k are not tunable: they never change emission or the mid markout the lab scores

    def _st(self, coin: str) -> dict:
        s = self.cs(coin)
        if "state" not in s:
            s.update(state=IDLE, since=0, depth=EWMean(self.p("depth_hl_s")), depth_last=-1,
                     liq_q=RollingQuantile(int(self.p("liq_window"))), liq_last=-10**15, liq_seen=False,
                     score=0.0, comps=(), dir=0, start_px=0.0, ext=0.0, ext_ts=0, leg=0.0, pre_sig=0.0,
                     calm_since=0, btc_start=0.0, depth_pre=0.0)
        return s

    # ------------------------------------------------------------- features
    def _liq_usd(self, st, now_ms: int, w_ms: int) -> float:
        tot = 0.0
        for L in reversed(st.ref_liqs.buf):
            if L.ts < now_ms - w_ms:
                break
            tot += L.notional
        return tot

    def _levels(self, st, now_ms: int, d: int) -> int:
        pxs = set()
        for t in reversed(st.trades.buf):
            if t.ts < now_ms - 2000:
                break
            if t.side == d:
                pxs.add(t.px)
        return max(0, len(pxs) - 1)

    def features(self, coin: str, now_ms: int, st) -> dict:
        s = self._st(coin)
        z10 = st.z_sv(10, now_ms)
        r10 = st.ret_bps(10, now_ms)
        s10 = st.sig(10)
        d = (1 if r10 > 0 else -1) if r10 != 0 else (1 if z10 > 0 else -1)
        # OI
        doi = None
        if st.ctx_ring.buf and now_ms - st.ctx_ring.buf[-1][0] <= self.p("oi_max_age_ms"):
            doi = st.oi_change(30, now_ms)
        # Binance liquidations
        liq10 = self._liq_usd(st, now_ms, 10_000)
        if liq10 > 0:
            s["liq_seen"] = True
        if now_ms - s["liq_last"] >= 10_000:
            s["liq_q"].add(liq10)
            s["liq_last"] = now_ms
        liq_ratio = None
        if s["liq_seen"] and len(s["liq_q"]) >= 30:
            p95 = s["liq_q"].q(0.95, 0.0)
            liq_ratio = liq10 / p95 if p95 > 0 else (1.0 if liq10 > 0 else 0.0)
        # depth on the side being hit (down move hits bids)
        dep = st.depth_usd(1 if d < 0 else -1, self.p("depth_bps"))
        both = min(st.depth_usd(1, self.p("depth_bps")), st.depth_usd(-1, self.p("depth_bps")))
        if s["state"] != CASCADE and both > 0 and now_ms // 1000 != s["depth_last"]:
            s["depth"].add(both, now_ms)
            s["depth_last"] = now_ms // 1000
        dm = s["depth"].m if s["depth"].n >= 10 else 0.0
        depth_frac = dep / dm if dm > 0 else None
        lv = self._levels(st, now_ms, d)
        score, comps = cascade_score(z10, abs(r10) / s10 if s10 > 0 else 0.0, doi, liq_ratio, depth_frac, lv)
        return {"score": score, "comps": comps, "dir": d, "z10": z10, "r10": r10, "depth_frac": depth_frac,
                "liq10": liq10, "doi": doi}

    # ------------------------------------------------------------- state machine
    def evaluate(self, coin, now_ms, st):
        s = self._st(coin)
        if st.mid <= 0:
            return None
        f = self.features(coin, now_ms, st)
        s["score"], s["comps"] = f["score"], f["comps"]
        state = s["state"]
        if state == IDLE:
            if f["score"] >= self.p("score_on") and self.ready(coin, now_ms):
                return self._enter(coin, now_ms, st, f)
            return None
        if state == CASCADE:
            return self._cascade(coin, now_ms, st, f)
        if state in (EXHAUSTED, COOLDOWN):
            if now_ms - s["since"] >= self.p("cooldown_s") * 1000:
                s["state"], s["since"] = IDLE, now_ms
        return None

    def _enter(self, coin, now_ms, st, f):
        s = self._st(coin)
        d = f["dir"]
        s.update(state=CASCADE, since=now_ms, dir=d, ext=st.mid, ext_ts=now_ms, calm_since=0,
                 pre_sig=st.sig(60), depth_pre=s["depth"].m)
        start = st.mid_at(now_ms - 10_000)
        s["start_px"] = start if start > 0 else st.mid
        s["leg"] = abs(math.log(st.mid / s["start_px"])) * 1e4
        b = self.store.states.get("BTC")
        s["btc_start"] = b.mid_at(now_ms - 10_000) if (b is not None and coin != "BTC") else 0.0
        st.board["cascade"] = (now_ms, {"dir": d, "leg_bps": s["leg"]})
        # continuation: confirm only (paper taker fills into wide spreads would overstate it)
        if not self.common_ok(st, now_ms, d):
            return None
        return self.emit(st, now_ms, d, f["score"], 0.3 * st.sig(30), self.p("cont_horizon_s"),
                         self.p("cont_ttl_ms"), mode="cont", entry_style="PI", setup_key=f"c{now_ms}",
                         force_confirm=True, score=round(f["score"], 3), comps=[round(c, 3) for c in f["comps"]])

    def _leave(self, st, s, new_state, now_ms) -> None:
        s["state"], s["since"] = new_state, now_ms
        st.board.pop("cascade", None)

    def _cascade(self, coin, now_ms, st, f):
        s = self._st(coin)
        d = s["dir"]
        mid = st.mid
        if (mid - s["ext"]) * d > 0:
            s["ext"], s["ext_ts"] = mid, now_ms
        s["leg"] = abs(math.log(s["ext"] / s["start_px"])) * 1e4 if s["start_px"] > 0 else 0.0
        if now_ms - s["since"] >= self.p("timeout_s") * 1000:
            self._leave(st, s, COOLDOWN, now_ms)
            return None
        st.board["cascade"] = (now_ms, {"dir": d, "leg_bps": s["leg"]})
        calm = abs(st.z_sv(5, now_ms)) < self.p("calm_z")
        if not calm:
            s["calm_since"] = 0
        elif not s["calm_since"]:
            s["calm_since"] = now_ms
        calm_ok = s["calm_since"] and now_ms - s["calm_since"] >= self.p("calm_s") * 1000
        no_ext = now_ms - s["ext_ts"] >= self.p("no_ext_s") * 1000
        dp = s["depth_pre"]
        cur_depth = min(st.depth_usd(1, self.p("depth_bps")), st.depth_usd(-1, self.p("depth_bps")))
        depth_ok = dp <= 0 or cur_depth >= self.p("depth_back") * dp
        spread_ok = st.spread_bps <= self.p("spread_back") * max(st.spread_med, 0.05)
        liq_ok = self._liq_usd(st, now_ms, int(self.p("no_liq_s") * 1000)) <= 0
        if not (calm_ok and no_ext and depth_ok and spread_ok and liq_ok):
            return None
        self._leave(st, s, EXHAUSTED, now_ms)
        leg = s["leg"]
        need = max(self.p("min_leg"), self.p("min_leg_sig") * s["pre_sig"])
        if leg < need:
            return None
        if coin != "BTC":
            b = self.store.states.get("BTC")
            if b is not None and b.mid > 0 and s["btc_start"] > 0:
                btc_leg = math.log(b.mid / s["btc_start"]) * 1e4 * d
                bb = st.board_get("beta_btc", now_ms, 60_000)
                bv = bb.get("beta", 0) if isinstance(bb, dict) else bb   # LeadLag dict or Regime float
                beta = float(bv) if isinstance(bv, (int, float)) and bv > 0.1 else 1.0
                if btc_leg > self.p("btc_leg_frac") * leg / beta:
                    return None          # market-wide deleveraging: reverts much less
        side = -d
        strength = clip((leg / need - 1.0) / 2.0)
        edge = self.p("edge_k") * leg * (0.5 + 0.5 * strength)
        sl = abs(mid - s["ext"]) / mid * 1e4 + max(self.p("sl_min"), self.p("sl_k") * leg)
        return self.emit(st, now_ms, side, strength, edge, self.p("horizon_s"), self.p("ttl_ms"), mode="rev",
                         entry_style="PT", setup_key=f"r{s['since']}", cooldown_s=self.p("cooldown_s"),
                         tp_bps=max(self.p("tp_min"), self.p("tp_k") * leg), sl_bps=sl,
                         time_stop_s=self.p("time_stop_s"), invalid_px=s["ext"], leg_bps=round(leg, 3))
