"""MomentumBreakoutAgent (MOMO). Spec 7.3.

Break of a compressed range with volume and flow runs 1-5 min. Levels: micro
H5/L5 (300 s of 5 s bars, excluding the last 10 s) and macro H30/L30 (last 30
exchange 1 m candles).
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import KaufmanER, clip
from ..data.market_state import BAR, SEC, MarketState
from .base import BaseScanner


class MomentumBreakoutAgent(BaseScanner):
    name = "MomentumBreakout"
    family = "MOMO"
    triggers = BAR | SEC
    cadence_ms = 1000
    warmup_s = 600
    params = {
        "hold_ms": 3000, "vol_ratio_15": 2.0, "tfi_15": 0.3, "tight_max": 1.2, "buf_sig": 0.15,
        "max_failed": 2, "failed_window_s": 600, "trend_min": -0.2, "funding_guard_s": 20,
        "tk_strength": 0.8, "tk_edge": 10.0, "horizon_s": 120, "ttl_ms": 8000, "time_s": 300,
        "cooldown_s": 120, "micro_s": 300, "micro_skip_s": 10, "macro_n": 30,
    }

    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "hold_ms": (1500.0, 6000.0), "vol_ratio_15": (1.3, 3.5), "tfi_15": (0.15, 0.6), "tight_max": (0.7, 2.0),
        "buf_sig": (0.05, 0.3), "max_failed": (1.0, 4.0), "trend_min": (-0.5, 0.1), "tk_strength": (0.6, 0.95),
        "cooldown_s": (60.0, 240.0),
    }

    def _levels(self, st: MarketState, now_ms: int):
        """[(tag, H, L, minutes)] for the micro and macro ranges."""
        out = []
        lo_t = now_ms - (self.p("micro_s") + self.p("micro_skip_s")) * 1000
        hi_t = now_ms - self.p("micro_skip_s") * 1000
        H, L, n = -math.inf, math.inf, 0
        for b in reversed(st.bars[5000].buf):
            if b[0] < lo_t:
                break
            if b[0] + 5000 > hi_t:
                continue
            H, L, n = max(H, b[2]), min(L, b[3]), n + 1
        if n >= 30:
            out.append(("m5", H, L, self.p("micro_s") / 60.0))
        cs = list(st.candles.buf)[-self.p("macro_n"):]
        if len(cs) >= self.p("macro_n"):
            out.append(("m30", max(c.h for c in cs), min(c.l for c in cs), float(len(cs))))
        return out

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        m = st.mid
        if m <= 0:
            return None
        cs = self.cs(coin)
        hold = cs.setdefault("hold", {})       # level key -> first ms above
        fails = cs.setdefault("fails", {})     # level key -> deque of failure ms
        s60 = st.sig(60)
        buf = max(st.tick_bps if math.isfinite(st.tick_bps) else 0.0, self.p("buf_sig") * s60)
        best = None
        for tag, H, L, minutes in self._levels(st, now_ms):
            if not (H > 0 and L > 0 and H > L):
                continue
            for side, lvl in ((1, H), (-1, L)):
                key = f"{tag}:{side}:{lvl:.8g}"
                trig_px = lvl * (1 + side * buf / 1e4)
                beyond = (m - trig_px) * side > 0
                if beyond:
                    hold.setdefault(key, now_ms)
                else:
                    if key in hold:
                        t0 = hold.pop(key)
                        # crossed back inside the level: count as a failed break
                        if (m - lvl) * side < 0 or now_ms - t0 < self.p("hold_ms"):
                            fails.setdefault(key, deque()).append(now_ms)
                    continue
                if best is None:
                    best = (tag, side, lvl, L if side > 0 else H, minutes, key)
        # prune stale state
        for k in [k for k, t in hold.items() if now_ms - t > 3_600_000]:
            del hold[k]
        if best is None:
            return None
        tag, side, lvl, other, minutes, key = best
        if not self.common_ok(st, now_ms, side):
            return None
        held = now_ms - hold[key]
        fq = fails.get(key)
        while fq and fq[0] < now_ms - self.p("failed_window_s") * 1000:
            fq.popleft()
        nfail = len(fq) if fq else 0
        # funding guard (hourly)
        ph = now_ms % 3_600_000
        g = self.p("funding_guard_s") * 1000
        if ph < g or ph > 3_600_000 - g:
            return None
        rng_bps = abs(lvl - other) / m * 1e4
        sl60 = st.sig_long(60)
        tight = rng_bps / (sl60 * math.sqrt(max(minutes, 1e-9))) if sl60 > 0 else math.inf
        ext = (m / lvl - 1.0) * 1e4 * side
        volr = st.vol_ratio(15)
        tfi = st.tfi(15) * side
        tdir = self.trend(st, now_ms) * side
        if not (held >= self.p("hold_ms") and volr >= self.p("vol_ratio_15") and tfi >= self.p("tfi_15")
                and tight <= self.p("tight_max") and ext <= s60 and nfail < self.p("max_failed")
                and tdir >= self.p("trend_min")):
            return None
        er = KaufmanER(10)
        for c in list(st.candles.buf)[-11:]:
            er.add(c.c)
        er10 = er.v
        strength = clip(0.4 * clip((volr - 2.0) / 3.0) + 0.3 * clip((tfi - 0.3) / 0.5) + 0.3 * er10)
        s120 = st.sig(120)
        edge = 0.35 * s120 * (0.5 + 0.5 * strength)
        trig_px = lvl * (1 + side * buf / 1e4)
        taker = strength >= self.p("tk_strength") and edge >= self.p("tk_edge")
        # beta_driven: BTC broke out in the last 5 s (approximated as a > 1.5 sigma 5 s move)
        beta_driven = False
        if coin != "BTC":
            b = self.store.states.get("BTC") if self.store is not None else None
            if b is not None and b.mid > 0:
                beta_driven = abs(b.ret_bps(5, now_ms)) >= 1.5 * b.sig(5)
        sl = ext + 0.6 * s60   # SL at level - 0.6*sig(60)
        return self.emit(st, now_ms, side, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                         entry_style="TK" if taker else "PX", limit_px=None if taker else trig_px,
                         setup_key=key, cooldown_s=self.p("cooldown_s"),
                         tp_bps=1.2 * s120, sl_bps=sl, time_stop_s=self.p("time_s"),
                         invalid_px=lvl - side * 0.6 * s60 / 1e4 * lvl,
                         level=lvl, level_tag=tag, tight=round(tight, 3), ext_bps=round(ext, 3),
                         cancel_if_tfi15_below=0.0, beta_driven=beta_driven, er10=round(er10, 3))
