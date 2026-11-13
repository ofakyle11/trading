"""TradeFlowAgent. Spec 7.3.

Mode A (MICRO): a one-sided aggressive burst continues for 5-60 s.
Mode B (SWEEP): heavy flow that fails to move price (absorption) reverts.
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import EWMean, EWRegression, clip
from ..data.market_state import SEC, TRADE, MarketState
from .base import BaseScanner
from .obi import book_obi


class TradeFlowAgent(BaseScanner):
    name = "TradeFlow"
    family = "MICRO"
    triggers = TRADE | SEC
    cadence_ms = 500
    warmup_s = 1200
    params = {
        # mode A
        "a_z5": 3.0, "a_z15": 2.0, "a_tfi15": 0.5, "a_volr15": 1.5, "a_ntr5": 5, "a_max_print": 0.6,
        "a_ret_lo": 0.3, "a_ret_hi": 2.5, "a_obi_min": -0.2, "a_tk_z5": 5.0,
        "a_horizon_s": 30, "a_ttl_ms": 2000, "a_time_s": 60, "a_cooldown_s": 20,
        # mode B
        "b_peak_z15": 3.0, "b_absorb": 0.25, "b_z5_max": 1.0, "b_refill": 1.0, "b_obi": 0.1,
        "b_peak_window_s": 10, "beta_prior": 1.5, "beta_min_n": 30,
        "b_horizon_s": 60, "b_ttl_ms": 5000, "b_time_s": 120, "b_cooldown_s": 45,
        "min_v15_usd": 20_000.0,
    }

    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "a_z5": (2.0, 4.5), "a_z15": (1.2, 3.0), "a_tfi15": (0.3, 0.8), "a_volr15": (1.1, 3.0),
        "a_max_print": (0.35, 0.9), "a_ret_lo": (0.1, 0.6), "a_ret_hi": (1.5, 4.0),
        "b_peak_z15": (2.0, 4.5), "b_absorb": (0.1, 0.5), "b_refill": (0.6, 1.6),
    }

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(reg=EWRegression(3600.0), last_blk=0, peaks=deque(),
                      dep_b=EWMean(600.0), dep_a=EWMean(600.0), last_dep=0)
        if st.mid <= 0:
            return
        # impact regression ret_15 ~ z_sv_15 on non-overlapping 15 s blocks
        blk = now_ms // 15_000
        if blk != cs["last_blk"]:
            if cs["last_blk"]:
                z15 = st.z_sv(15, now_ms)
                r15 = st.ret_bps(15, now_ms)
                if z15 != 0.0 and math.isfinite(r15):
                    cs["reg"].add(z15, r15, 15.0)
            cs["last_blk"] = blk
        z15 = st.z_sv(15, now_ms)
        pk = cs["peaks"]
        pk.append((now_ms, z15))
        while pk and pk[0][0] < now_ms - self.p("b_peak_window_s") * 1000:
            pk.popleft()
        if now_ms - cs["last_dep"] >= 1000:
            cs["dep_b"].add(st.depth_usd(1, 5), now_ms)
            cs["dep_a"].add(st.depth_usd(-1, 5), now_ms)
            cs["last_dep"] = now_ms

    def beta_imp(self, coin: str) -> float:
        reg = self.cs(coin).get("reg")
        if reg is None or reg.n < self.p("beta_min_n") or reg.beta <= 0.05:
            return float(self.p("beta_prior"))
        return reg.beta

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if "reg" not in cs or st.mid <= 0:
            return None
        sv15, v15, _, _ = st.flow_sums(15)
        if v15 < self.p("min_v15_usd"):
            return None
        sig = self._mode_a(coin, now_ms, st)
        if sig is None:
            sig = self._mode_b(coin, now_ms, st, sv15)
        return sig

    # ------------------------------------------------------------ mode A
    def _mode_a(self, coin: str, now_ms: int, st: MarketState):
        z5 = st.z_sv(5, now_ms)
        side = 1 if z5 > 0 else -1 if z5 < 0 else 0
        if not side or not self.common_ok(st, now_ms, side):
            return None
        z15 = st.z_sv(15, now_ms) * side
        z5 *= side
        sv5, v5, n5, mx5 = st.flow_sums(5)
        tfi15 = st.tfi(15) * side
        volr = st.vol_ratio(15)
        mps = mx5 / v5 if v5 > 0 else 1.0
        r5 = st.ret_bps(5, now_ms) * side
        s5 = st.sig(5)
        obi = book_obi(st) * side   # instantaneous imbalance stands in for obi_fast (no shared board key)
        if not (z5 >= self.z(self.p("a_z5")) and z15 >= self.z(self.p("a_z15"))
                and tfi15 >= self.p("a_tfi15") and volr >= self.p("a_volr15")
                and n5 >= self.p("a_ntr5") and mps <= self.p("a_max_print")
                and self.p("a_ret_lo") * s5 <= r5 <= self.p("a_ret_hi") * s5
                and obi >= self.p("a_obi_min")):
            return None
        s30 = st.sig(30)
        edge = 0.25 * s30 * min(z15 / 2.0, 2.0)
        strength = clip(0.5 * (z5 - 3.0) / 3.0 + 0.3 * (tfi15 - 0.5) / 0.5 + 0.2 * (volr - 1.5) / 3.0)
        style = "TK" if (z5 >= self.p("a_tk_z5") and edge >= self.min_edge_taker) else "PI"
        return self.emit(st, now_ms, side, strength, edge, self.p("a_horizon_s"), self.p("a_ttl_ms"),
                         mode="A", family="MICRO", entry_style=style, cooldown_s=self.p("a_cooldown_s"),
                         tp_bps=max(s30, 4.5), sl_bps=0.8 * s30, time_stop_s=self.p("a_time_s"),
                         z_sv_5=round(z5, 3), z_sv_15=round(z15, 3), tfi_15=round(tfi15, 3),
                         vol_ratio_15=round(volr, 3), max_print_share=round(mps, 3))

    # ------------------------------------------------------------ mode B
    def _mode_b(self, coin: str, now_ms: int, st: MarketState, sv15: float):
        cs = self.cs(coin)
        pk = cs["peaks"]
        if not pk:
            return None
        peak = max(pk, key=lambda x: abs(x[1]))[1]
        if abs(peak) < self.z(self.p("b_peak_z15")):
            return None
        burst = 1 if peak > 0 else -1
        side = -burst
        if not self.common_ok(st, now_ms, side):
            return None
        z15 = st.z_sv(15, now_ms)
        beta = self.beta_imp(coin)
        r15 = st.ret_bps(15, now_ms)
        sgn = 1 if sv15 > 0 else -1 if sv15 < 0 else burst
        den = beta * abs(z15)
        if den <= 1e-9:
            return None
        absorb = r15 * sgn / den
        z5b = st.z_sv(5, now_ms) * burst
        hit_side = -burst            # buyers lift asks: the ask side must refill
        dep_ew = cs["dep_a"] if hit_side < 0 else cs["dep_b"]
        refill = st.depth_usd(hit_side, 5) / dep_ew.m if dep_ew.ready and dep_ew.m > 0 else 0.0
        obi = book_obi(st) * side
        if not (absorb <= self.p("b_absorb") and z5b < self.p("b_z5_max")
                and (refill >= self.p("b_refill") or obi >= self.p("b_obi"))):
            return None
        s60 = st.sig(60)
        edge = max(0.35 * beta * abs(z15), 0.3 * s60)
        # burst extreme over the last 20 s of 1 s mids
        mids = [m for t, m in st.mid_1s.buf if t >= now_ms - 20_000] or [st.mid]
        ext = max(mids + [st.mid]) if burst > 0 else min(mids + [st.mid])
        sl = abs(ext / st.mid - 1.0) * 1e4 + 0.3 * s60
        strength = clip(0.5 * (abs(peak) - 3.0) / 3.0 + 0.5 * clip((self.p("b_absorb") - absorb) / 0.5))
        return self.emit(st, now_ms, side, strength, edge, self.p("b_horizon_s"), self.p("b_ttl_ms"),
                         mode="B", family="SWEEP", entry_style="PT", cooldown_s=self.p("b_cooldown_s"),
                         tp_bps=0.8 * s60, sl_bps=sl, time_stop_s=self.p("b_time_s"),
                         absorb=round(absorb, 3), peak_z15=round(peak, 3), beta_imp=round(beta, 3),
                         refill=round(refill, 3))
