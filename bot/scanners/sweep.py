"""LiquiditySweepAgent (SWEEP): stops cluster beyond obvious highs/lows; a run
through a level is forced flow that tends to reverse once absorbed.

Level store (per coin): 1 m fractal pivots over 120 min, prior-hour and UTC-day
high/low, 30-min Donchian. Levels within ``merge_bps`` are merged (oldest birth,
max touches); a level is eligible when >= 5 min old with <= 2 prior touches;
at most 40 kept (nearest to mid). Levels are retired after use (fire) or after
a break that ran too far, and retired prices are not re-added for 2 h.
"""
from __future__ import annotations

import math
from typing import ClassVar

from ..data.indicators import clip
from ..data.market_state import BAR, CANDLE, SEC, TRADE
from .base import BaseScanner

DAY_MS = 86_400_000
HOUR_MS = 3_600_000


class LiquiditySweepAgent(BaseScanner):
    name = "LiquiditySweep"
    family = "SWEEP"
    triggers = TRADE | SEC | BAR | CANDLE
    cadence_ms = 250
    warmup_s = 3600          # spec: 60 min (levels come from the REST-seeded 1 m candles)
    needs_book = False
    allow_in_cascade = False
    params = {
        "pivot_k": 3, "pivot_lookback_min": 120, "donchian_min": 30, "merge_bps": 2.0,
        "min_age_s": 300, "max_touches": 2, "max_levels": 40, "rebuild_s": 60, "retire_ttl_s": 7200,
        "pen_min_bps": 1.0, "pen_max_bps": 12.0, "pen_max_sig": 1.5,
        "min_vol_ratio_5": 2.5, "min_tfi_break": 0.3, "min_prints_beyond": 3,
        "fire_window_s": 20, "back_inside_bps": 0.5, "flip_z": 1.0,
        "trend_block_dir": 0.7, "trend_block_er": 0.5, "btc_move_sig": 1.5, "max_doi_30s": 0.003,
        "edge_k": 0.45, "horizon_s": 90, "ttl_ms": 5000, "tp_min": 5.0, "sl_pad_min": 1.5, "sl_pad_k": 0.2,
        "time_stop_s": 180, "taker_strength": 0.8, "cooldown_s": 60,
    }
    # learn.lab perturbation ranges (trend_block_dir capped at 1.0: |dir| <= 1, so above that disables the block)
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "pen_min_bps": (0.5, 2.5), "pen_max_bps": (6.0, 24.0), "pen_max_sig": (0.8, 3.0),
        "min_vol_ratio_5": (1.5, 5.0), "min_tfi_break": (0.15, 0.6), "back_inside_bps": (0.25, 1.5),
        "flip_z": (0.5, 2.0), "trend_block_dir": (0.4, 1.0), "btc_move_sig": (0.8, 3.0),   # tp_min: exit only, not tunable
    }

    # ------------------------------------------------------------- level store
    def _st(self, coin: str) -> dict:
        s = self.cs(coin)
        if "levels" not in s:
            s.update(levels=[], built=-10**15, armed={}, retired={})
        return s

    def build_levels(self, coin: str, st, now_ms: int) -> list[dict]:
        s = self._st(coin)
        s["built"] = now_ms
        cands = list(st.candles.buf)
        lb = int(self.p("pivot_lookback_min"))
        cands = [c for c in cands if c.t_open >= now_ms - lb * 60_000 - 60_000 and c.t_close <= now_ms]
        raw: list[tuple[float, int, int, str]] = []   # px, side(+1 high / -1 low), born_ms, kind
        k = int(self.p("pivot_k"))
        for i in range(k, len(cands) - k):
            c = cands[i]
            nb = cands[i - k:i] + cands[i + 1:i + 1 + k]
            if all(c.h > o.h for o in nb):
                raw.append((c.h, 1, c.t_close, "pivot"))
            if all(c.l < o.l for o in nb):
                raw.append((c.l, -1, c.t_close, "pivot"))
        hour0 = now_ms - now_ms % HOUR_MS
        ph = [c for c in cands if hour0 - HOUR_MS <= c.t_open < hour0]
        if ph:
            hi = max(ph, key=lambda c: c.h)
            lo = min(ph, key=lambda c: c.l)
            raw.append((hi.h, 1, hi.t_close, "prev_hour"))
            raw.append((lo.l, -1, lo.t_close, "prev_hour"))
        day0 = now_ms - now_ms % DAY_MS
        dc = [c for c in st.candles.buf if c.t_open >= day0 and c.t_close <= now_ms]
        if dc:
            hi = max(dc, key=lambda c: c.h)
            lo = min(dc, key=lambda c: c.l)
            raw.append((hi.h, 1, hi.t_close, "day"))
            raw.append((lo.l, -1, lo.t_close, "day"))
        dn = cands[-int(self.p("donchian_min")):]
        if dn:
            hi = max(dn, key=lambda c: c.h)
            lo = min(dn, key=lambda c: c.l)
            raw.append((hi.h, 1, hi.t_close, "donchian"))
            raw.append((lo.l, -1, lo.t_close, "donchian"))
        # drop retired
        ttl = self.p("retire_ttl_s") * 1000
        retired = {kk: v for kk, v in s["retired"].items() if now_ms - v < ttl}
        s["retired"] = retired
        mb = float(self.p("merge_bps"))
        levels: list[dict] = []
        for px, side, born, kind in sorted(raw, key=lambda r: (r[1], r[0])):
            if px <= 0 or any(rs == side and abs(px / rp - 1) * 1e4 <= mb for (rp, rs) in retired):
                continue
            hit = None
            for L in levels:
                if L["side"] == side and abs(px / L["px"] - 1) * 1e4 <= mb:
                    hit = L
                    break
            if hit:
                hit["born"] = min(hit["born"], born)
                hit["kinds"].add(kind)
            else:
                levels.append({"px": px, "side": side, "born": born, "kinds": {kind}, "touches": 0})
        # touches: later candles that reached the level without closing beyond it
        for L in levels:
            tol = L["px"] * mb / 1e4
            t = 0
            for c in cands:
                if c.t_open < L["born"]:
                    continue
                if (L["side"] > 0 and c.h >= L["px"] - tol) or (L["side"] < 0 and c.l <= L["px"] + tol):
                    t += 1
            L["touches"] = t
        m = st.mid if st.mid > 0 else (cands[-1].c if cands else 0.0)
        if m > 0:
            levels.sort(key=lambda L: abs(L["px"] - m))
        s["levels"] = levels[:int(self.p("max_levels"))]
        return s["levels"]

    def retire(self, coin: str, level: dict, now_ms: int) -> None:
        s = self._st(coin)
        if level in s["levels"]:
            s["levels"].remove(level)
        s["retired"][(level["px"], level["side"])] = now_ms

    # ------------------------------------------------------------- evaluate
    def evaluate(self, coin, now_ms, st):
        s = self._st(coin)
        mid = st.mid
        if mid <= 0:
            return None
        if now_ms - s["built"] >= self.p("rebuild_s") * 1000:
            self.build_levels(coin, st, now_ms)
        sig60 = st.sig(60)
        pen_max = max(self.p("pen_max_bps"), self.p("pen_max_sig") * sig60)
        min_age = self.p("min_age_s") * 1000
        # arm on break
        for L in list(s["levels"]):
            key = (L["px"], L["side"])
            if key in s["armed"]:
                continue
            if now_ms - L["born"] < min_age or L["touches"] > self.p("max_touches"):
                continue
            pen = (mid / L["px"] - 1.0) * 1e4 * L["side"]
            if pen < self.p("pen_min_bps"):
                continue
            if pen > pen_max:
                self.retire(coin, L, now_ms)     # ran through: a real break, not a sweep
                continue
            if st.vol_ratio(5) < self.p("min_vol_ratio_5") or st.tfi(10) * L["side"] < self.p("min_tfi_break"):
                continue
            beyond = 0
            for t in reversed(st.trades.buf):
                if t.ts < now_ms - 10_000:
                    break
                if (t.px - L["px"]) * L["side"] > 0:
                    beyond += 1
            if beyond < self.p("min_prints_beyond"):
                continue
            s["armed"][key] = {"level": L, "ts": now_ms, "ext": mid, "pen": pen, "vr": st.vol_ratio(5)}
        # manage armed / fire
        out = None
        for key, a in list(s["armed"].items()):
            L = a["level"]
            side_lv = L["side"]
            a["ext"] = max(a["ext"], mid) if side_lv > 0 else min(a["ext"], mid)
            ext_pen = (a["ext"] / L["px"] - 1.0) * 1e4 * side_lv
            a["pen"] = max(a["pen"], ext_pen)
            if ext_pen > pen_max:
                del s["armed"][key]
                self.retire(coin, L, now_ms)
                continue
            if now_ms - a["ts"] > self.p("fire_window_s") * 1000:
                del s["armed"][key]
                L["touches"] += 1
                continue
            if out is not None:
                continue
            sig = self._try_fire(coin, now_ms, st, a, sig60, pen_max)
            if sig is not None:
                del s["armed"][key]
                self.retire(coin, L, now_ms)
                out = sig
        return out

    def _try_fire(self, coin, now_ms, st, a, sig60, pen_max):
        L = a["level"]
        d = -L["side"]           # sweep of highs -> short
        mid = st.mid
        inside = (L["px"] - mid) / mid * 1e4 * L["side"]
        if inside < max(self.p("back_inside_bps"), st.tick_bps):
            return None
        tfi5 = st.tfi(5)
        zsv5 = st.z_sv(5, now_ms)
        if not (tfi5 * d >= 0 or zsv5 * d >= self.z(self.p("flip_z"))):
            return None
        tr = st.board_get("trend", now_ms, 30_000)
        if tr:
            tdir = float(tr.get("dir", 0.0)) if isinstance(tr, dict) else 0.0
            er = float(tr.get("er", 1.0)) if isinstance(tr, dict) else 1.0   # ER unknown -> assume efficient
            if tdir * L["side"] >= self.p("trend_block_dir") and er >= self.p("trend_block_er"):
                return None
        if coin != "BTC":
            b = self.store.states.get("BTC")
            if b is not None and b.mid > 0 and abs(b.ret_bps(30, now_ms)) >= self.p("btc_move_sig") * b.sig(30):
                return None
        if st.oi_change(30, now_ms) > self.p("max_doi_30s"):
            return None
        if not self.common_ok(st, now_ms, d):
            return None
        flip = clip(max(-tfi5 * L["side"], -zsv5 * L["side"] / 3.0))
        strength = clip(0.4 * clip((a["vr"] - 2.5) / 3.0) + 0.3 * flip + 0.3 * clip(a["pen"] / pen_max))
        edge = self.p("edge_k") * st.sig(90) * (0.5 + 0.5 * strength)
        tp = max(self.p("tp_min"), sig60)
        sl = abs(a["ext"] - mid) / mid * 1e4 + max(self.p("sl_pad_min"), self.p("sl_pad_k") * sig60)
        style = "TK" if strength >= self.p("taker_strength") and tp / max(sl, 1e-9) >= 2.0 else "PT"
        return self.emit(st, now_ms, d, strength, edge, self.p("horizon_s"), self.p("ttl_ms"),
                         mode="sweep", entry_style=style, setup_key=f"lv{L['px']:.8g}{L['side']}",
                         cooldown_s=self.p("cooldown_s"), tp_bps=tp, sl_bps=sl, time_stop_s=self.p("time_stop_s"),
                         limit_px=L["px"], invalid_px=a["ext"], level_px=L["px"], level_kinds=sorted(L["kinds"]),
                         pen_bps=round(a["pen"], 3), tfi_5=round(tfi5, 3), z_sv_5=round(zsv5, 3))
