"""OscillatorAgent (REVERT). Spec 7.3.

Extremes (RSI/stochastic) are confirm-only: same information as MeanReversion.
Divergences (new price extreme with a weaker oscillator) are the primary content.
Built on our own 15 s bars (RSI14, Stoch 14/3/3, fractal pivots k=3) plus 1 m bars for rsi1m.
"""
from __future__ import annotations

from collections import deque
from typing import ClassVar

from ..data.indicators import EMA, RSI, PivotDetector, RollingQuantile, Stochastic, clip
from ..data.market_state import BAR, MarketState
from .base import BaseScanner


def new_rows(ring, last_t: int, cap: int = 2000) -> list:
    out = []
    for b in reversed(ring.buf):
        if b[0] <= last_t or len(out) >= cap:
            break
        out.append(b)
    out.reverse()
    return out


class OscillatorAgent(BaseScanner):
    name = "Oscillator"
    family = "REVERT"
    triggers = BAR
    cadence_ms = 1000
    warmup_s = 1200
    params = {
        "lo_min": 20.0, "lo_max": 32.0, "hi_min": 68.0, "hi_max": 80.0, "q_lo": 0.05, "q_hi": 0.95,
        "q_min_n": 240, "static_lo": 30.0, "static_hi": 70.0, "stoch_cross": 30.0, "rsi1m_min": 25.0,
        "ema_dev_bps": 4.0, "piv_k": 3, "piv_min_bars": 6, "piv_max_bars": 40, "piv_fresh_bars": 6,
        "div_px_bps": 2.0, "div_rsi": 3.0, "div_rsi1": 35.0, "trend_max": 0.7, "cross_bars": 3,
        "x_horizon_s": 90, "x_ttl_ms": 10_000, "x_time_s": 180, "x_cooldown_s": 60,
        "d_horizon_s": 120, "d_ttl_ms": 10_000, "d_time_s": 240, "d_cooldown_s": 60,
    }
    # learn.lab perturbation ranges (RSI levels kept on their own side of 50; lo_max < hi_min always)
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "lo_max": (26.0, 38.0), "hi_min": (62.0, 74.0), "static_lo": (24.0, 36.0), "static_hi": (64.0, 76.0),
        "stoch_cross": (15.0, 45.0), "rsi1m_min": (12.0, 40.0), "ema_dev_bps": (2.0, 8.0),
        "div_px_bps": (1.0, 4.0), "div_rsi": (1.5, 6.0), "div_rsi1": (25.0, 45.0), "trend_max": (0.4, 1.0),
    }

    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        cs = self.cs(coin)
        if not cs:
            cs.update(rsi=RSI(14), stoch=Stochastic(14, 3, 3), piv=PivotDetector(int(self.p("piv_k"))),
                      rq=RollingQuantile(1440), ema=EMA(16), rsi1m=RSI(14), last15=0, last60=0,
                      highs=deque(maxlen=8), lows=deque(maxlen=8), kd=deque(maxlen=8), used=set(),
                      bar_t=0, close=0.0)
        for b in new_rows(st.bars[60000], cs["last60"]):
            cs["rsi1m"].add(b[4])
            cs["last60"] = b[0]
        for b in new_rows(st.bars[15000], cs["last15"]):
            t, h, l, c = b[0], b[2], b[3], b[4]
            r = cs["rsi"].add(c)
            cs["stoch"].add(h, l, c)
            cs["ema"].add(c)
            if cs["rsi"].ready:
                cs["rq"].add(r)
            cs["kd"].append((cs["stoch"].k, cs["stoch"].d))
            hp, lp = cs["piv"].add(t, h, l, r)
            if hp:
                cs["highs"].append(hp)
            if lp:
                cs["lows"].append(lp)
            cs["last15"] = t
            cs["bar_t"] = t
            cs["close"] = c

    def thresholds(self, cs: dict) -> tuple[float, float]:
        rq = cs["rq"]
        if len(rq) < self.p("q_min_n"):
            return self.p("static_lo"), self.p("static_hi")
        return (clip(rq.q(self.p("q_lo")), self.p("lo_min"), self.p("lo_max")),
                clip(rq.q(self.p("q_hi")), self.p("hi_min"), self.p("hi_max")))

    def _crossed(self, cs: dict, side: int, bars: int, level: float | None) -> bool:
        kd = list(cs["kd"])
        for i in range(max(1, len(kd) - bars), len(kd)):
            (k0, d0), (k1, d1) = kd[i - 1], kd[i]
            if side > 0 and k0 <= d0 and k1 > d1 and (level is None or k1 < level):
                return True
            if side < 0 and k0 >= d0 and k1 < d1 and (level is None or k1 > 100 - level):
                return True
        return False

    def evaluate(self, coin: str, now_ms: int, st: MarketState):
        cs = self.cs(coin)
        if "rsi" not in cs or st.mid <= 0 or not cs["rsi"].ready or not cs["stoch"].ready:
            return None
        sig = self._divergence(coin, cs, now_ms, st)
        if sig is None:
            sig = self._extreme(coin, cs, now_ms, st)
        return sig

    def _extreme(self, coin: str, cs: dict, now_ms: int, st: MarketState):
        lo, hi = self.thresholds(cs)
        r = cs["rsi"].v
        side = 1 if r <= lo else -1 if r >= hi else 0
        if not side or not self.common_ok(st, now_ms, side):
            return None
        e = cs["ema"].v
        if e <= 0:
            return None
        dev = (st.mid / e - 1.0) * 1e4
        r1 = cs["rsi1m"].v if cs["rsi1m"].ready else 50.0
        if not (self._crossed(cs, side, 1, self.p("stoch_cross")) and -dev * side >= self.p("ema_dev_bps")
                and (r1 if side > 0 else 100 - r1) >= self.p("rsi1m_min")):
            return None
        s90 = st.sig(90)
        strength = clip(((lo - r) if side > 0 else (r - hi)) / 10.0 + 0.3)
        return self.emit(st, now_ms, side, strength, 0.15 * s90, self.p("x_horizon_s"), self.p("x_ttl_ms"),
                         mode="X", entry_style="PT", force_confirm=True, setup_key=f"x{cs['bar_t']}",
                         cooldown_s=self.p("x_cooldown_s"), tp_bps=max(0.6 * abs(dev), 4.5),
                         sl_bps=max(abs(dev), 0.8 * s90), time_stop_s=self.p("x_time_s"),
                         rsi15=round(r, 2), rsi1m=round(r1, 2), ema_dev_bps=round(dev, 3))

    def _divergence(self, coin: str, cs: dict, now_ms: int, st: MarketState):
        bar_t = cs["bar_t"]
        for side, piv in ((1, cs["lows"]), (-1, cs["highs"])):
            if len(piv) < 2:
                continue
            p1, p2 = piv[-2], piv[-1]
            if p2[0] in cs["used"]:
                continue
            # P2 confirmation lags k bars; require it to be recent
            if (bar_t - p2[0]) / 15000 > self.p("piv_k") + self.p("piv_fresh_bars"):
                continue
            gap = (p2[0] - p1[0]) / 15000
            if not (self.p("piv_min_bars") <= gap <= self.p("piv_max_bars")):
                continue
            px1, px2, r1, r2 = p1[1], p2[1], p1[2], p2[2]
            if px1 <= 0:
                continue
            if side > 0:
                ok = (px2 / px1 - 1) * 1e4 < -self.p("div_px_bps") and r2 >= r1 + self.p("div_rsi") \
                    and r1 <= self.p("div_rsi1")
            else:
                ok = (px2 / px1 - 1) * 1e4 > self.p("div_px_bps") and r2 <= r1 - self.p("div_rsi") \
                    and r1 >= 100 - self.p("div_rsi1")
            if not ok or not self._crossed(cs, side, self.p("cross_bars"), None):
                continue
            if self.trend(st, now_ms) * side <= -self.p("trend_max"):
                continue
            if not self.common_ok(st, now_ms, side):
                continue
            s60, s120 = st.sig(60), st.sig(120)
            strength = clip(0.5 * clip((abs(r2 - r1) - 3.0) / 10.0)
                            + 0.5 * clip(((35 - r1) if side > 0 else (r1 - 65)) / 15.0))
            edge = 0.30 * s120 * (0.5 + 0.5 * strength)
            sl = (st.mid / px2 - 1.0) * 1e4 * side + 0.3 * s60
            sig = self.emit(st, now_ms, side, strength, edge, self.p("d_horizon_s"), self.p("d_ttl_ms"),
                            mode="D", entry_style="PT", setup_key=f"d{p2[0]}",
                            cooldown_s=self.p("d_cooldown_s"), tp_bps=0.8 * s120, sl_bps=max(sl, 0.5),
                            time_stop_s=self.p("d_time_s"), invalid_px=px2,
                            p1_px=px1, p2_px=px2, rsi_p1=round(r1, 2), rsi_p2=round(r2, 2))
            if sig is not None:
                cs["used"].add(p2[0])
                if len(cs["used"]) > 64:
                    cs["used"] = set(sorted(cs["used"])[-32:])
                return sig
        return None
