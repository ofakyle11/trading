"""MeanReversionAgent (REVERT, main volume workhorse). Spec 7.3.

A 2.2+ sigma deviation from the 4-min mean of 1 s mids partly reverts in
30-180 s when no information is arriving (VR <= 1, no flow burst, no trend).
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import EMA, clip, variance_ratio
from ..data.market_state import SEC, MarketState
from .base import BaseScanner


class MeanReversionAgent(BaseScanner):
    name = "MeanReversion"
    family = "REVERT"
    triggers = SEC
    cadence_ms = 1000
    warmup_s = 1200
    params = {
        "window_s": 240, "z": 2.2, "dev_min_bps": 10.0, "dev_sig": 1.2, "vr_max": 1.05,
        "vr_window_s": 1200, "vr_refresh_s": 15, "slope_z_max": 1.5, "z_sv15_min": -3.5,
        "ret5_sig": 0.8, "vol_ratio_60_max": 4.0, "trend_max": 0.7, "rearm_z": 1.0,
        "horizon_s": 90, "ttl_ms": 10_000, "time_s": 180, "cooldown_s": 60,
    }

    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "z": (1.6, 3.2), "dev_min_bps": (6.0, 18.0), "dev_sig": (0.7, 2.0), "vr_max": (0.85, 1.3),
        "slope_z_max": (0.8, 2.5), "z_sv15_min": (-5.0, -2.0), "ret5_sig": (0.5, 1.5),
        "vol_ratio_60_max": (2.5, 6.0), "trend_max": (0.4, 0.95), "rearm_z": (0.5, 1.5),
    }

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(ema=EMA(300), ema_hist=deque(maxlen=120), last_t=0, armed=[True, True],
                      vr=1.0, vr_ts=-10**12)
        last = cs["last_t"]
        new = []
        for t, m in reversed(st.mid_1s.buf):
            if t <= last or len(new) >= 3600:
                break
            new.append((t, m))
        for t, m in reversed(new):
            cs["ema_hist"].append((t, cs["ema"].add(m)))
            cs["last_t"] = t
        if now_ms - cs["vr_ts"] >= self.p("vr_refresh_s") * 1000:
            cs["vr"] = self._vr(st)
            cs["vr_ts"] = now_ms

    def _vr(self, st: MarketState) -> float:
        n = int(self.p("vr_window_s"))
        mids = [m for _, m in list(st.mid_1s.buf)[-(n + 1):]][::5]
        rets = [math.log(mids[i] / mids[i - 1]) * 1e4 for i in range(1, len(mids))
                if mids[i] > 0 and mids[i - 1] > 0]
        return variance_ratio(rets, 6)   # var(30 s) / (6 * var(5 s))

    def features(self, coin: str, now_ms: int, st: MarketState) -> dict | None:
        cs = self.cs(coin)
        W = int(self.p("window_s"))
        buf = st.mid_1s.buf
        if len(buf) < W // 2 or st.mid <= 0:
            return None
        mids = [m for _, m in list(buf)[-W:]]
        n = len(mids)
        mean = sum(mids) / n
        var = sum((x - mean) ** 2 for x in mids) / (n - 1)
        sd = math.sqrt(var) if var > 0 else 0.0
        if sd <= 0 or mean <= 0:
            return None
        m = st.mid
        eh = cs.get("ema_hist")
        slope_z = 0.0
        if eh and len(eh) >= 61:
            e_now, e_old = eh[-1][1], eh[-61][1]
            s60 = st.sig(60)
            slope_z = (e_now / e_old - 1.0) * 1e4 / s60 if e_old > 0 and s60 > 0 else 0.0
        return {"z": (m - mean) / sd, "dev": (m / mean - 1.0) * 1e4, "vr": cs.get("vr", 1.0),
                "slope_z": slope_z}

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if "armed" not in cs:
            return None
        f = self.features(coin, now_ms, st)
        if f is None:
            return None
        z, dev = f["z"], f["dev"]
        armed = cs["armed"]
        if abs(z) < self.p("rearm_z"):
            armed[0] = armed[1] = True
        side = 1 if z < 0 else -1
        if not armed[0 if side > 0 else 1]:
            return None
        if not self.common_ok(st, now_ms, side):
            return None
        s60 = st.sig(60)
        zt = self.z(self.p("z"))
        if not (-z * side >= zt and -dev * side >= max(self.p("dev_min_bps"), self.p("dev_sig") * s60)):
            return None
        if not (f["vr"] <= self.p("vr_max") and abs(f["slope_z"]) <= self.p("slope_z_max")):
            return None
        if st.z_sv(15, now_ms) * side <= self.p("z_sv15_min"):
            return None
        if abs(st.ret_bps(5, now_ms)) >= self.p("ret5_sig") * st.sig(5):
            return None
        if st.vol_ratio(60) > self.p("vol_ratio_60_max"):
            return None
        if self.trend(st, now_ms) * side <= -self.p("trend_max"):
            return None
        strength = clip((abs(z) - zt) / 1.5)
        adev = abs(dev)
        edge = 0.40 * adev * (0.6 + 0.4 * strength)
        sig = self.emit(st, now_ms, side, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                        entry_style="PT", cooldown_s=self.p("cooldown_s"),
                        tp_bps=max(0.6 * adev, 4.5), sl_bps=0.8 * adev, time_stop_s=self.p("time_s"),
                        z=round(z, 3), dev_bps=round(dev, 3), vr=round(f["vr"], 3),
                        slope_z=round(f["slope_z"], 3))
        if sig is not None:
            armed[0 if side > 0 else 1] = False
        return sig
