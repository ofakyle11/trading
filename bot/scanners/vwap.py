"""VwapAgent. Spec 7.3.

Mode A (REVERT): stretched far below/above the rolling 60-min VWAP in a flat market.
Mode B (MOMO): pullback to the 15-min VWAP inside an established trend.

Adaptation: the spec's rolling VWAPs are built from our own bars (15 s bars for
the 15-min window, 1 m bars for the 60-min window); until 45 own 1 m bars exist
the 60-min window falls back to exchange 1 m candles (c * v notional). The UTC-day
anchor is not used by either trigger and is omitted.
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import clip
from ..data.market_state import BAR, SEC, MarketState
from .base import BaseScanner


def vwap_stats(rows: list[tuple[float, float]], cap: float = 0.10) -> tuple[float, float, float]:
    """rows = [(price, notional)] -> (vwap, volume-weighted std, total notional).
    A single row's weight is capped at ``cap`` of the window total."""
    tot = sum(v for _, v in rows if v > 0)
    if tot <= 0:
        return 0.0, 0.0, 0.0
    lim = cap * tot
    w = [(p, min(v, lim)) for p, v in rows if v > 0 and p > 0]
    sw = sum(v for _, v in w)
    if sw <= 0:
        return 0.0, 0.0, 0.0
    vw = sum(p * v for p, v in w) / sw
    var = sum(v * (p - vw) ** 2 for p, v in w) / sw
    return vw, math.sqrt(max(var, 0.0)), tot


class VwapAgent(BaseScanner):
    name = "Vwap"
    family = "REVERT"
    triggers = BAR | SEC
    cadence_ms = 1000
    warmup_s = 1200
    params = {
        "a_zv60": 2.0, "a_dev_min": 8.0, "a_slope_sig": 0.5, "z_sv15_min": -3.5,
        "a_horizon_s": 120, "a_ttl_ms": 10_000, "a_time_s": 240, "a_cooldown_s": 60,
        "b_trend": 0.4, "b_was_ext": 1.5, "b_zv15_max": 0.25, "b_z_sv15_min": -1.5, "b_tfi5_min": 0.0,
        "b_horizon_s": 120, "b_ttl_ms": 10_000, "b_time_s": 240, "b_cooldown_s": 90,
        "min_vol_frac": 0.30, "print_cap": 0.10, "slope_lookback_min": 5,
    }

    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "a_zv60": (1.4, 3.0), "a_dev_min": (5.0, 14.0), "a_slope_sig": (0.25, 1.0), "z_sv15_min": (-5.0, -2.0),
        "b_trend": (0.25, 0.7), "b_was_ext": (1.0, 2.5), "b_zv15_max": (0.1, 0.5), "b_z_sv15_min": (-2.5, -0.75),
        "b_tfi5_min": (-0.25, 0.25), "min_vol_frac": (0.15, 0.6),
    }

    def _recompute(self, cs: dict, st: MarketState, now_ms: int) -> None:
        cap = self.p("print_cap")
        b15 = list(st.bars[15000].buf)[-60:]
        rows15 = [((b[2] + b[3] + b[4]) / 3.0, b[5]) for b in b15]
        cs["v15"] = vwap_stats(rows15, cap) if len(b15) >= 30 else (0.0, 0.0, 0.0)
        b60 = list(st.bars[60000].buf)[-60:]
        if len(b60) >= 45:
            rows60 = [((b[2] + b[3] + b[4]) / 3.0, b[5]) for b in b60]
        else:
            cn = list(st.candles.buf)[-60:]
            rows60 = [((c.h + c.l + c.c) / 3.0, c.v * c.c) for c in cn] if len(cn) >= 45 else []
        cs["v60"] = vwap_stats(rows60, cap) if rows60 else (0.0, 0.0, 0.0)
        if cs["v60"][0] > 0:
            cs["v60_hist"].append((now_ms, cs["v60"][0]))

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(key=None, v15=(0.0, 0.0, 0.0), v60=(0.0, 0.0, 0.0), v60_hist=deque(maxlen=64),
                      zv15_hist=deque())
        b15 = st.bars[15000].buf
        b60 = st.bars[60000].buf
        key = (b15[-1][0] if b15 else 0, b60[-1][0] if b60 else 0, len(st.candles))
        if key != cs["key"]:
            cs["key"] = key
            self._recompute(cs, st, now_ms)
        vw, sd, _ = cs["v15"]
        if vw > 0 and sd > 0 and st.mid > 0:
            h = cs["zv15_hist"]
            h.append((now_ms, (st.mid - vw) / sd))
            while h and h[0][0] < now_ms - 300_000:
                h.popleft()

    def _slope60(self, cs: dict, now_ms: int) -> float | None:
        """VWAP-60 slope in bps per minute over ~5 min."""
        h = cs["v60_hist"]
        if len(h) < 2:
            return None
        cut = now_ms - self.p("slope_lookback_min") * 60_000
        old = h[0]
        for row in h:
            if row[0] <= cut:
                old = row
        dt_min = (h[-1][0] - old[0]) / 60_000
        if dt_min < 1.0 or old[1] <= 0:
            return None
        return (h[-1][1] / old[1] - 1.0) * 1e4 / dt_min

    def _vol_ok(self, st: MarketState, window_notional: float, minutes: float) -> bool:
        c = st.ctx
        if c is None or not c.day_ntl_vlm or c.day_ntl_vlm <= 0:
            return True   # unknown 24 h volume: guard skipped
        return window_notional >= self.p("min_vol_frac") * c.day_ntl_vlm * minutes / 1440.0

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if "v60" not in cs or st.mid <= 0:
            return None
        sig = self._mode_a(cs, now_ms, st)
        if sig is None:
            sig = self._mode_b(cs, now_ms, st)
        return sig

    def _mode_a(self, cs: dict, now_ms: int, st: MarketState):
        vw, sd, tot = cs["v60"]
        if vw <= 0 or sd <= 0:
            return None
        m = st.mid
        zv = (m - vw) / sd
        devv = (m / vw - 1.0) * 1e4
        side = 1 if zv < 0 else -1
        if not self.common_ok(st, now_ms, side):
            return None
        slope = self._slope60(cs, now_ms)
        s60, s120 = st.sig(60), st.sig(120)
        if slope is None or abs(slope) > self.p("a_slope_sig") * s60:
            return None
        zt = self.z(self.p("a_zv60"))
        if not (-zv * side >= zt and -devv * side >= max(self.p("a_dev_min"), s120)):
            return None
        if st.z_sv(15, now_ms) * side <= self.p("z_sv15_min") or not self._vol_ok(st, tot, 60):
            return None
        strength = clip((abs(zv) - zt) / 2.0)
        ad = abs(devv)
        edge = 0.35 * ad * (0.6 + 0.4 * strength)
        return self.emit(st, now_ms, side, strength, edge, self.p("a_horizon_s"), self.p("a_ttl_ms"),
                         mode="A", family="REVERT", entry_style="PT", cooldown_s=self.p("a_cooldown_s"),
                         tp_bps=0.5 * ad, sl_bps=0.8 * ad, time_stop_s=self.p("a_time_s"),
                         zv_60=round(zv, 3), devv_bps=round(devv, 3), vwap_60=vw)

    def _mode_b(self, cs: dict, now_ms: int, st: MarketState):
        v15, sd15, tot15 = cs["v15"]
        v60 = cs["v60"][0]
        if v15 <= 0 or sd15 <= 0 or v60 <= 0:
            return None
        tdir = self.trend(st, now_ms)
        side = 1 if tdir > 0 else -1 if tdir < 0 else 0
        if not side or not self.common_ok(st, now_ms, side):
            return None
        slope = self._slope60(cs, now_ms)
        if slope is None:
            return None
        m = st.mid
        zv15 = (m - v15) / sd15
        h = cs["zv15_hist"]
        was_ext = max((z * side for _, z in h), default=0.0)
        if not ((v15 - v60) * side > 0 and slope * side > 0 and tdir * side >= self.p("b_trend")
                and was_ext >= self.p("b_was_ext") and abs(zv15) <= self.p("b_zv15_max")
                and st.z_sv(15, now_ms) * side >= self.p("b_z_sv15_min")
                and st.tfi(5) * side >= self.p("b_tfi5_min") and self._vol_ok(st, tot15, 15)):
            return None
        strength = clip(0.5 * clip((was_ext - 1.5) / 1.5) + 0.5 * clip(abs(tdir)))
        s120 = st.sig(120)
        edge = 0.30 * s120 * (0.5 + 0.5 * strength)
        sl = (m / v15 - 1.0) * 1e4 * side + 0.7 * s120
        return self.emit(st, now_ms, side, strength, edge, self.p("b_horizon_s"), self.p("b_ttl_ms"),
                         mode="B", family="MOMO", entry_style="PX", limit_px=v15,
                         cooldown_s=self.p("b_cooldown_s"), tp_bps=s120, sl_bps=max(sl, 0.5),
                         time_stop_s=self.p("b_time_s"), zv_15=round(zv15, 3), was_ext=round(was_ext, 3),
                         vwap_15=v15, vwap_60=v60)
