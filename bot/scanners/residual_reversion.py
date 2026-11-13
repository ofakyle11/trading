"""ResidualReversionAgent (REVERT): fade a coin's 5-min residual vs the
volume-weighted universe basket (ex the coin), after stripping market beta.

Beta: reuses LeadLag's ``st.board["beta_btc"]`` when fresh (<= 5 s) and
otherwise an own EW regression of the coin's 1 s returns on the basket's 1 s
returns (half-life 30 min). Note: the board beta is vs BTC rather than vs the
basket; for this universe the two are close, and the spec asks for reuse.
Basket totals and the own regressions are recomputed at most once per second
for the whole universe (amortised).
"""
from __future__ import annotations

import math
from typing import ClassVar

from ..data.indicators import EWRegression, EWVar, clip
from ..data.market_state import SEC
from .base import BaseScanner


class ResidualReversionAgent(BaseScanner):
    name = "ResidualReversion"
    family = "REVERT"
    triggers = SEC
    cadence_ms = 1000
    warmup_s = 1800
    needs_book = False
    allow_in_cascade = False
    params = {
        "window_s": 300, "z_entry": 2.5, "min_resid": 8.0, "min_resid_sig": 1.0, "max_zsv_15": 2.0,
        "ret5_sig": 0.8, "min_rho": 0.3, "news_block": 0.3, "resid_hl_s": 7200, "min_resid_n": 300,
        "beta_hl_s": 1800, "min_beta_n": 300, "board_max_age_ms": 5000, "min_basket": 3,
        "edge_k": 0.35, "horizon_s": 120, "ttl_ms": 10000, "tp_k": 0.5, "tp_min": 4.5, "sl_k": 0.8,
        "time_stop_s": 240, "cooldown_s": 90,
    }
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "z_entry": (1.5, 4.0), "min_resid": (4.0, 16.0), "min_resid_sig": (0.5, 2.0), "max_zsv_15": (1.0, 4.0),
        "ret5_sig": (0.4, 1.6), "min_rho": (0.15, 0.6), "news_block": (0.15, 0.6),
    }   # edge_k/tp_k/sl_k are not tunable: they never change emission or the mid markout the lab scores

    def __init__(self, cfg, store, tracker, now_ms):
        super().__init__(cfg, store, tracker, now_ms)
        self._sec = -1
        self._tot = (0.0, 0.0, 0)             # sum w*r5, sum w, n
        self._r5: dict[str, tuple[float, float]] = {}   # coin -> (w, r5)
        self._tot1 = (0.0, 0.0)
        self._r1: dict[str, tuple[float, float]] = {}
        self._last1: dict[str, int] = {}
        self._reg: dict[str, EWRegression] = {}

    def _weight(self, st) -> float:
        if st.ctx is not None and st.ctx.day_ntl_vlm > 0:
            return st.ctx.day_ntl_vlm
        v = st.flow_sums(300)[1]
        return v if v > 0 else 1.0

    def _step(self, now_ms: int) -> None:
        r5: dict[str, tuple[float, float]] = {}
        r1: dict[str, tuple[float, float]] = {}
        sw = sw_r = sw1 = sw1_r = 0.0
        for coin in self.store.universe:
            st = self.store.states.get(coin)
            if st is None or st.mid <= 0 or len(st.mid_1s) < 2:
                continue
            w = self._weight(st)
            r = st.ret_bps(self.p("window_s"), now_ms)
            if not math.isfinite(r):
                continue
            r5[coin] = (w, r)
            sw += w
            sw_r += w * r
            (t0, m0), (t1, m1) = st.mid_1s.buf[-2], st.mid_1s.buf[-1]
            if self._last1.get(coin) != t1 and t1 - t0 == 1000 and m0 > 0 and m1 > 0:
                self._last1[coin] = t1
                x = math.log(m1 / m0) * 1e4
                r1[coin] = (w, x)
                sw1 += w
                sw1_r += w * x
        self._r5, self._tot = r5, (sw_r, sw, len(r5))
        # own beta regressions vs the ex-coin basket 1 s return
        hl = self.p("beta_hl_s")
        for coin, (w, x) in r1.items():
            if sw1 - w <= 0:
                continue
            b = (sw1_r - w * x) / (sw1 - w)
            reg = self._reg.get(coin)
            if reg is None:
                reg = self._reg[coin] = EWRegression(hl)
            reg.add(b, x)

    def basket_ret(self, coin: str) -> float | None:
        sw_r, sw, n = self._tot
        own = self._r5.get(coin)
        if own is not None:
            sw_r, sw, n = sw_r - own[0] * own[1], sw - own[0], n - 1
        if n < self.p("min_basket") or sw <= 0:
            return None
        return sw_r / sw

    def beta_rho(self, coin: str, st, now_ms: int) -> tuple[float, float]:
        bb = st.board_get("beta_btc", now_ms, self.p("board_max_age_ms"))
        if isinstance(bb, dict) and "beta" in bb:
            return float(bb["beta"]), float(bb.get("rho", 0.0))
        reg = self._reg.get(coin)
        if reg is None or reg.n < self.p("min_beta_n"):
            return 0.0, 0.0
        return reg.beta, reg.corr

    def evaluate(self, coin, now_ms, st):
        sec = now_ms // 1000
        if sec != self._sec:
            self._sec = sec
            self._step(now_ms)
        s = self.cs(coin)
        if "rv" not in s:
            s["rv"] = EWVar(self.p("resid_hl_s"))
            s["last"] = -1
        rb = self.basket_ret(coin)
        own = self._r5.get(coin)
        if rb is None or own is None:
            return None
        beta, rho = self.beta_rho(coin, st, now_ms)
        resid = own[1] - beta * rb
        if s["last"] != sec:
            s["rv"].add(resid, now_ms)
            s["last"] = sec
        rv = s["rv"]
        if rv.n < self.p("min_resid_n"):
            return None
        sd = max(rv.std, 0.5)
        z = resid / sd
        if abs(z) < self.z(self.p("z_entry")) or rho < self.p("min_rho"):
            return None
        if abs(resid) < max(self.p("min_resid"), self.p("min_resid_sig") * st.sig(120)):
            return None
        d = -1 if resid > 0 else 1
        if abs(st.z_sv(15, now_ms)) >= self.p("max_zsv_15"):
            return None
        if abs(st.ret_bps(5, now_ms)) >= self.p("ret5_sig") * st.sig(5):
            return None
        nb = st.board_get("news_bias", now_ms, 600_000)
        if isinstance(nb, (int, float)) and nb * d <= -self.p("news_block"):
            return None
        if not self.common_ok(st, now_ms, d):
            return None
        strength = clip((abs(z) - 2.5) / 1.5)
        edge = self.p("edge_k") * abs(resid) * (0.6 + 0.4 * strength)
        return self.emit(st, now_ms, d, strength, edge, self.p("horizon_s"), self.p("ttl_ms"), mode="resid",
                         entry_style="PT", setup_key="resid", cooldown_s=self.p("cooldown_s"),
                         tp_bps=max(self.p("tp_min"), self.p("tp_k") * abs(resid)), sl_bps=self.p("sl_k") * abs(resid),
                         time_stop_s=self.p("time_stop_s"), z_res=round(z, 3), resid_5m=round(resid, 3),
                         beta=round(beta, 3), rho=round(rho, 3), basket_5m=round(rb, 3))
