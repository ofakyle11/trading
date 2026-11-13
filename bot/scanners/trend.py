"""TrendAgent (MOMO; also the directional filter). Spec 7.3.

Publishes st.board["trend"] = (now_ms, {"dir", "strength", "state"}) every ~5 s
from exchange 1 m candles (EMA 9/21/55, ER20, ADX14), and emits pullback entries
in strong trends.
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import ADX, EMA, KaufmanER, clip
from ..data.market_state import BAR, CANDLE, SEC, MarketState
from .base import BaseScanner


class TrendAgent(BaseScanner):
    name = "Trend"
    family = "MOMO"
    triggers = CANDLE | SEC | BAR
    cadence_ms = 1000
    warmup_s = 600
    params = {
        "publish_ms": 5000, "min_candles": 30, "up": 0.4, "leave": 0.25, "er_norm": 0.4,
        "dir_min": 0.5, "adx_min": 20.0, "ext_sig": 0.8, "ext_window_s": 180, "tfi15": 0.3,
        "z_sv15_min": -2.5, "cross_bars": 2,
        "horizon_s": 180, "ttl_ms": 10_000, "time_s": 300, "cooldown_s": 180,
    }
    # learn.lab perturbation ranges: entry filters only. up/leave/er_norm/min_candles/publish_ms are
    # deliberately excluded because they shape the shared st.board["trend"] filter other scanners read.
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "dir_min": (0.3, 0.8), "adx_min": (12.0, 35.0), "ext_sig": (0.4, 1.6), "ext_window_s": (90.0, 360.0),
        "tfi15": (0.15, 0.6), "z_sv15_min": (-4.0, -1.0),
    }

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(e9=EMA(9), e21=EMA(21), e55=EMA(55), adx=ADX(14), er=KaufmanER(20),
                      e21h=deque(maxlen=4), last_c=0, n=0, f8=EMA(8), f21=EMA(21), last15=0,
                      fx=deque(maxlen=6), state="neutral", dir=0.0, pub=0)
        new = []
        for c in reversed(st.candles.buf):
            if c.t_open <= cs["last_c"] or len(new) >= 1000:
                break
            new.append(c)
        for c in reversed(new):
            cs["e9"].add(c.c)
            cs["e21"].add(c.c)
            cs["e55"].add(c.c)
            cs["adx"].add(c.h, c.l, c.c)
            cs["er"].add(c.c)
            cs["e21h"].append(cs["e21"].v)
            cs["last_c"] = c.t_open
            cs["n"] += 1
        new15 = []
        for b in reversed(st.bars[15000].buf):
            if b[0] <= cs["last15"] or len(new15) >= 1000:
                break
            new15.append(b)
        for b in reversed(new15):
            cs["fx"].append(cs["f8"].add(b[4]) - cs["f21"].add(b[4]))
            cs["last15"] = b[0]
        if cs["n"] >= self.p("min_candles") and st.mid > 0:
            cs["dir"] = self.direction(cs, st)
            d = cs["dir"]
            stt = cs["state"]
            if stt == "up" and d < self.p("leave"):
                stt = "neutral"
            elif stt == "down" and d > -self.p("leave"):
                stt = "neutral"
            if stt == "neutral":
                stt = "up" if d >= self.p("up") else "down" if d <= -self.p("up") else "neutral"
            cs["state"] = stt
            if now_ms - cs["pub"] >= self.p("publish_ms"):
                st.board["trend"] = (now_ms, {"dir": d, "strength": abs(d), "state": stt})
                cs["pub"] = now_ms

    def direction(self, cs: dict, st: MarketState) -> float:
        e9, e21, e55 = cs["e9"].v, cs["e21"].v, cs["e55"].v
        stack = 0.5 * ((1 if e9 > e21 else -1 if e9 < e21 else 0) + (1 if e21 > e55 else -1 if e21 < e55 else 0))
        h = cs["e21h"]
        s60 = st.sig(60)
        slope_z = 0.0
        if len(h) == 4 and h[0] > 0 and s60 > 0:
            slope_z = (h[-1] / h[0] - 1.0) * 1e4 / (3.0 * s60)
        d = clip(0.5 * stack + 0.5 * math.tanh(2.0 * slope_z), -1.0, 1.0) * min(1.0, cs["er"].v / self.p("er_norm"))
        return d if math.isfinite(d) else 0.0

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if cs.get("n", 0) < self.p("min_candles") or st.mid <= 0:
            return None
        d = cs["dir"]
        side = 1 if d > 0 else -1 if d < 0 else 0
        if not side or d * side < self.p("dir_min"):
            return None
        if not self.common_ok(st, now_ms, side):
            return None
        adx = cs["adx"].v
        if adx < self.p("adx_min"):
            return None
        m = st.mid
        e9, e21, e55 = cs["e9"].v, cs["e21"].v, cs["e55"].v
        lo, hi = min(e9, e21), max(e9, e21)
        if not (lo <= m <= hi):
            return None
        s60 = st.sig(60)
        cut = now_ms - self.p("ext_window_s") * 1000
        ext = max(((x / e9 - 1.0) * 1e4 * side for t, x in st.mid_1s.buf if t >= cut), default=0.0)
        if ext < self.p("ext_sig") * s60:
            return None
        fx = list(cs["fx"])
        crossed = any((fx[i - 1] * side <= 0 < fx[i] * side)
                      for i in range(max(1, len(fx) - self.p("cross_bars")), len(fx)))
        if not (crossed or st.tfi(15) * side >= self.p("tfi15")):
            return None
        if st.z_sv(15, now_ms) * side <= self.p("z_sv15_min"):
            return None
        strength = clip(0.5 * clip((abs(d) - 0.5) / 0.5) + 0.5 * clip((adx - 20.0) / 20.0))
        s180 = st.sig(180)
        edge = 0.30 * s180 * (0.5 + 0.5 * strength)
        d55 = (m / e55 - 1.0) * 1e4 * side
        sl = min(d55, 0.8 * s180) if d55 > 0 else 0.8 * s180
        return self.emit(st, now_ms, side, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                         entry_style="PT", cooldown_s=self.p("cooldown_s"), tp_bps=s180,
                         sl_bps=max(sl, 0.5), time_stop_s=self.p("time_s"),
                         trend_dir=round(d, 3), adx=round(adx, 2), ext_bps=round(ext, 3))
