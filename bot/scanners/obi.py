"""OrderBookImbalanceAgent (MICRO, confirm-only by default). Spec 7.3.

Queue imbalance + order-flow imbalance predict the next 1-30 s. The edge is
below fees, so signals are confirm-only unless params["promote"] is set.
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import OFI, EWMean, EWVar, clip, depth_weighted_imbalance
from ..data.market_state import BBO, BOOK, MarketState
from .base import BaseScanner

LN2 = math.log(2.0)


def book_obi(st: MarketState) -> float:
    """Depth-weighted imbalance of the 5 fast-book levels, w_i = exp(-d_i/delta)."""
    m = st.mid
    if m <= 0 or not st.bids or not st.asks:
        return 0.0
    sm = st.spread_med
    delta = max(2.0, 2.0 * sm if math.isfinite(sm) else 2.0)
    return depth_weighted_imbalance(st.bids, st.asks, m, delta)


def mp_dev_bps(st: MarketState) -> float:
    m = st.mid
    if m <= 0:
        return 0.0
    return (st.microprice / m - 1.0) * 1e4


class OrderBookImbalanceAgent(BaseScanner):
    name = "OrderBookImbalance"
    family = "MICRO"
    triggers = BOOK | BBO
    cadence_ms = 250
    warmup_s = 600
    needs_book = True
    params = {
        "z_obi": 1.8, "obi_fast": 0.35, "persist_ms": 2000, "z_ofi": 1.0, "mp_frac": 0.25,
        "tfi3_min": -0.3, "single_share_max": 0.5, "depth_pct_min": 0.20, "depth_keep": 0.6,
        "horizon_s": 20, "ttl_ms": 3000, "cooldown_s": 15, "promote": False,
    }
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "z_obi": (1.2, 3.0), "obi_fast": (0.2, 0.6), "persist_ms": (1000.0, 4000.0), "z_ofi": (0.5, 2.0),
        "mp_frac": (0.1, 0.5), "tfi3_min": (-0.6, -0.1), "single_share_max": (0.3, 0.8),
        "depth_pct_min": (0.1, 0.4), "depth_keep": (0.4, 0.85), "cooldown_s": (8.0, 30.0),
    }

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(obi_fast=EWMean(3.0), obi_var=EWVar(1800.0), ofi=OFI(), ofi_q=deque(),
                      l1=EWMean(1800.0), ofi_var=EWVar(1800.0), last_bbo=0, persist=[0, 0],
                      depth_hist=deque(), z_ofi=0.0)
        if st.mid <= 0:
            return
        # OFI per bbo update since last evaluation (bounded by the ring).
        ofi = cs["ofi"]
        q = cs["ofi_q"]
        last = cs["last_bbo"]
        new = []
        for row in reversed(st.bbo_ring.buf):
            if row[0] <= last or len(new) >= 256:
                break
            new.append(row)
        for ts, bp, bs, ap, as_ in reversed(new):
            if bp > 0 and ap > 0:
                q.append((ts, ofi.update(bp, bs, ap, as_)))
                cs["l1"].add(0.5 * (bs + as_), ts)
            cs["last_bbo"] = ts
        while q and q[0][0] < now_ms - 10_000:
            q.popleft()
        l1 = cs["l1"].m if cs["l1"].ready else 0.0
        ofi_10 = sum(e for _, e in q) / l1 if l1 > 0 else 0.0
        cs["ofi_var"].add(ofi_10, now_ms)
        cs["z_ofi"] = cs["ofi_var"].z(ofi_10)
        cs["ofi_10"] = ofi_10
        obi = book_obi(st)
        cs["obi"] = obi
        cs["obi_fast"].add(obi, now_ms)
        cs["obi_var"].add(obi, now_ms)
        f = cs["obi_fast"].m
        thr = self.p("obi_fast")
        p = cs["persist"]
        for i, sd in enumerate((1, -1)):
            if f * sd >= thr:
                if not p[i]:
                    p[i] = now_ms
            else:
                p[i] = 0
        dh = cs["depth_hist"]
        dh.append((now_ms, st.depth_usd(1, 10), st.depth_usd(-1, 10)))
        while len(dh) > 2 and dh[1][0] <= now_ms - 2000:
            dh.popleft()

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if "obi_fast" not in cs or st.mid <= 0 or not st.bids or not st.asks:
            return None
        f = cs["obi_fast"].m
        side = 1 if f > 0 else -1 if f < 0 else 0
        if not side or not self.common_ok(st, now_ms, side):
            return None
        z_obi = cs["obi_var"].z(f) * side
        z_ofi = cs["z_ofi"] * side
        persist = now_ms - cs["persist"][0 if side > 0 else 1] if cs["persist"][0 if side > 0 else 1] else 0
        mpd = mp_dev_bps(st) * side
        lv = st.bids if side > 0 else st.asks
        single = sum(1 for L in lv if L.n == 1) / len(lv) if lv else 1.0
        depth_now = min(st.depth_usd(1, 10), st.depth_usd(-1, 10))
        depth_pct = st.depth_q.cdf(depth_now) if len(st.depth_q) else 0.5
        # spoof guard: 60% of the favoured side's depth already existed ~2 s ago
        dh = cs["depth_hist"]
        old = dh[0] if dh and dh[0][0] <= now_ms - 1500 else None
        fav_now = st.depth_usd(side, 10)
        if old is None or (old[1] if side > 0 else old[2]) < self.p("depth_keep") * fav_now:
            return None
        if not (z_obi >= self.z(self.p("z_obi")) and f * side >= self.p("obi_fast")
                and persist >= self.p("persist_ms") and z_ofi >= self.z(self.p("z_ofi"))
                and mpd >= self.p("mp_frac") * st.spread_bps / 2.0
                and st.tfi(3) * side >= self.p("tfi3_min")
                and st.ret_bps(5, now_ms) * side <= st.sig(10)
                and single <= self.p("single_share_max") and depth_pct >= self.p("depth_pct_min")):
            return None
        strength = clip(0.5 * (z_obi - 1.8) / 2.2 + 0.3 * clip(z_ofi / 3.0) + 0.2 * min(persist / 5000.0, 1.0))
        edge = 0.20 * st.sig(20) * (0.5 + strength)
        return self.emit(st, now_ms, side, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                         entry_style="PI", cooldown_s=self.p("cooldown_s"),
                         force_confirm=not self.p("promote"),
                         obi_fast=round(f, 4), z_obi=round(z_obi, 3), z_ofi=round(z_ofi, 3),
                         persist_ms=persist, mp_dev_bps=round(mpd, 3), depth_pct=round(depth_pct, 3))
