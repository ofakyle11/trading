"""SqueezeAgent (MOMO): Bollinger-inside-Keltner compression on 15 s bars, traded
on release in the direction of the first flow burst. Publishes ``ctx.squeeze``
(st.board["squeeze"]) only while a squeeze is on."""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import ATR, RollingQuantile, bollinger, clip, linreg
from ..data.market_state import BAR, SEC
from .base import BaseScanner

BAR_MS = 15000


class SqueezeAgent(BaseScanner):
    name = "Squeeze"
    family = "MOMO"
    triggers = BAR | SEC
    cadence_ms = 1000
    warmup_s = 1200
    needs_book = False
    allow_in_cascade = False
    params = {
        "n": 20, "bb_k": 2.0, "kc_k": 1.5,
        "min_sq_bars": 8, "max_bbw_pct": 0.20, "bbw_window_bars": 1440,   # 6 h of 15 s bars
        "ret_mult": 1.5, "min_vol_ratio_15": 1.8, "min_tfi_15": 0.3,
        "edge_k": 0.30, "horizon_s": 180, "ttl_ms": 6000,
        "tp_k": 1.5, "sl_k": 0.8, "time_stop_s": 300, "cooldown_s": 300,
        "taker_strength": 0.85, "cand_ttl_ms": 15000,
    }
    # learn.lab perturbation ranges: release/entry thresholds only. n/bb_k/kc_k/bbw_window_bars are
    # deliberately excluded because they define the squeeze state published on st.board["squeeze"].
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "min_sq_bars": (4.0, 16.0), "max_bbw_pct": (0.10, 0.40), "ret_mult": (0.8, 3.0),
        "min_vol_ratio_15": (1.2, 3.6), "min_tfi_15": (0.15, 0.6),
        "cand_ttl_ms": (7500.0, 30000.0),
    }   # tp_k/sl_k are not tunable: they only shape exit features the lab's markout cannot score

    def _sq(self, coin: str) -> dict:
        s = self.cs(coin)
        if "closes" not in s:
            n = int(self.p("n"))
            s.update(last_t=-1, closes=deque(maxlen=n + 1), atr=ATR(n), bbw=RollingQuantile(int(self.p("bbw_window_bars"))),
                     sq_bars=0, box_hi=-math.inf, box_lo=math.inf, bbw_pct_on=1.0, mom=deque(maxlen=3),
                     rets=deque(maxlen=n), cand=None, on=False)
        return s

    def _process_bar(self, s: dict, st, bar: tuple, now_ms: int) -> None:
        t, o, h, l, c = bar[0], bar[1], bar[2], bar[3], bar[4]
        n = int(self.p("n"))
        prev_c = s["closes"][-1] if s["closes"] else o
        s["closes"].append(c)
        atr = s["atr"].add(h, l, c)
        r = math.log(c / prev_c) * 1e4 if prev_c > 0 and c > 0 else 0.0
        ret_sd_prev = _sd(s["rets"])
        s["rets"].append(r)
        if len(s["closes"]) < n or c <= 0:
            return
        closes = list(s["closes"])[-n:]
        lo, mid, hi = bollinger(closes, float(self.p("bb_k")))
        kc = float(self.p("kc_k")) * atr
        on = hi < mid + kc and lo > mid - kc and atr > 0
        bbw = (hi - lo) / mid if mid > 0 else 0.0
        bbw_pct = s["bbw"].cdf(bbw) if len(s["bbw"]) >= 40 else 0.5
        s["bbw"].add(bbw)
        slope, _, _ = linreg([x / mid * 1e4 for x in closes])
        s["mom"].append(slope)
        was_on, run = s["on"], s["sq_bars"]
        s["cand"] = None
        box_hi, box_lo, bbw_on = s["box_hi"], s["box_lo"], s["bbw_pct_on"]   # box/width BEFORE this bar
        if on:
            if not was_on:
                s["box_hi"], s["box_lo"] = h, l
            else:
                s["box_hi"], s["box_lo"] = max(s["box_hi"], h), min(s["box_lo"], l)
            s["sq_bars"] += 1
            s["bbw_pct_on"] = bbw_pct
        # release candidate: squeeze just turned off, or still on but closed outside the box
        just_off = was_on and not on
        if (just_off and run >= self.p("min_sq_bars")) or (was_on and on and run >= self.p("min_sq_bars")):
            d = 0
            if c > box_hi or (just_off and r > 0):
                d = 1
            if c < box_lo or (just_off and r < 0):
                d = -1 if d == 0 else d
            if on and box_lo <= c <= box_hi:
                d = 0
            sq_sigma = max(ret_sd_prev, 0.1)
            mom = s["mom"]
            mom_ok = d != 0 and len(mom) == 3 and mom[-1] * d > 0 and (mom[-1] - mom[-2]) * d > 0 and (mom[-2] - mom[-3]) * d > 0
            if d and bbw_on <= self.p("max_bbw_pct") and r * d >= self.p("ret_mult") * sq_sigma and mom_ok:
                s["cand"] = {"t": t, "d": d, "ret_x": r * d / sq_sigma, "box_hi": box_hi, "box_lo": box_lo,
                             "run": max(run, s["sq_bars"]), "bbw_pct": bbw_on}
        if not on:
            s["sq_bars"] = 0
        s["on"] = on

    def update(self, coin, st, now_ms) -> None:
        s = self._sq(coin)
        ring = st.bars.get(BAR_MS)
        if ring is None or not len(ring):
            return
        new = []
        for b in reversed(ring.buf):
            if b[0] <= s["last_t"]:
                break
            new.append(b)
        for b in reversed(new):
            self._process_bar(s, st, b, now_ms)
            s["last_t"] = b[0]
        if s["on"] and s["sq_bars"] >= 1:
            st.board["squeeze"] = (now_ms, {"bars": s["sq_bars"], "box_hi": s["box_hi"], "box_lo": s["box_lo"],
                                            "bbw_pct": s["bbw_pct_on"]})
        else:
            st.board.pop("squeeze", None)

    def evaluate(self, coin, now_ms, st):
        s = self._sq(coin)
        cand = s.get("cand")
        if not cand or now_ms - (cand["t"] + BAR_MS) > self.p("cand_ttl_ms"):
            return None
        d = cand["d"]
        if not self.common_ok(st, now_ms, d):
            return None
        vr = st.vol_ratio(15)
        tfi = st.tfi(15)
        if vr < self.p("min_vol_ratio_15") or tfi * d < self.p("min_tfi_15"):
            return None
        s["cand"] = None
        strength = clip(0.4 * clip((cand["ret_x"] - 1.5) / 2.0) + 0.3 * clip((vr - 1.8) / 2.0)
                        + 0.3 * clip((tfi * d - 0.3) / 0.5))
        sl120, sl60 = st.sig_long(120), st.sig_long(60)
        edge = self.p("edge_k") * sl120 * (0.5 + 0.5 * strength)
        box_mid = (cand["box_hi"] + cand["box_lo"]) / 2.0
        mid = st.mid
        box_sl = (mid - box_mid) * d / mid * 1e4 if mid > 0 else 0.0
        sl = self.p("sl_k") * sl60
        if box_sl > 1.0:
            sl = min(sl, box_sl)   # "SL box mid or 0.8*sig_long(60)": take the nearer
        style = "TK" if strength >= self.p("taker_strength") and edge >= self.min_edge_taker else "PI"
        return self.emit(st, now_ms, d, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                         mode="release", entry_style=style, setup_key=f"sq{cand['t']}",
                         cooldown_s=self.p("cooldown_s"), tp_bps=self.p("tp_k") * sl120, sl_bps=max(sl, 2.0),
                         time_stop_s=self.p("time_stop_s"), invalid_px=box_mid,
                         sq_bars=cand["run"], bbw_pct=round(cand["bbw_pct"], 3), vol_ratio_15=round(vr, 3),
                         tfi_15=round(tfi, 3))


def _sd(xs) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)
