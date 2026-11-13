"""FundingSkewAgent (CARRY; mostly a bias provider).

Publishes ``st.board["crowding"] = (ts, float)`` every 30 s (aggregator tilt).
S1 premium snap-back: short the rich perp (long the cheap one).
S2 crowded unwind: continuation against the crowd once its 15-min extreme breaks.
S3 pre-funding drift: off by default (``s3_enabled``; not implemented, reserved).
"""
from __future__ import annotations

import math
from typing import ClassVar

from ..data.indicators import EWMean, EWVar, RollingQuantile, clip
from ..data.market_state import CTX, SEC
from .base import BaseScanner


def crowding_score(f_z: float, z_doi_1h: float, ret_1h: float, prem_dev: float) -> float:
    sgn = 1.0 if ret_1h > 0 else -1.0 if ret_1h < 0 else 0.0
    x = 0.5 * math.tanh(f_z / 2.0) + 0.3 * math.tanh(z_doi_1h / 2.0) * sgn + 0.2 * math.tanh(prem_dev / 5.0)
    return clip(x, -1.0, 1.0) if math.isfinite(x) else 0.0


class FundingSkewAgent(BaseScanner):
    name = "FundingSkew"
    family = "CARRY"
    triggers = CTX | SEC
    cadence_ms = 1000
    warmup_s = 1200
    needs_book = False
    allow_in_cascade = False
    params = {
        "publish_s": 30, "fund_sample_s": 60, "fund_window": 10080,   # 7 days of 1-min samples
        "prem_hl_s": 1800, "gap_hl_s": 1800, "doi_hl_s": 86400,
        # S1
        "s1_prem_z": 2.5, "s1_prem_dev": 4.0, "s1_gap_z": 2.0, "s1_btc_quiet_sig": 1.5, "s1_edge_k": 0.5,
        "s1_horizon_s": 300, "s1_ttl_ms": 10000, "s1_time_stop_s": 600, "s1_cooldown_s": 300,
        # S2
        "s2_crowding": 0.7, "s2_doi_60s": -0.002, "s2_z_sv_15": 2.0, "s2_low_window_s": 900, "s2_edge_k": 0.30,
        "s2_horizon_s": 180, "s2_ttl_ms": 5000, "s2_time_stop_s": 300, "s2_cooldown_s": 600,
        "s3_enabled": False,
        "max_ref_age_ms": 2000,
    }
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "s1_prem_z": (1.5, 4.0), "s1_prem_dev": (2.0, 8.0), "s1_gap_z": (1.0, 3.5),
        "s1_btc_quiet_sig": (0.75, 3.0), "s1_cooldown_s": (150, 600),
        "s2_crowding": (0.45, 0.95), "s2_doi_60s": (-0.004, -0.001), "s2_z_sv_15": (1.0, 3.5),
    }   # s1/s2_edge_k are not tunable: they only scale the claimed edge, which the lab's markout cannot score

    def _st(self, coin: str) -> dict:
        s = self.cs(coin)
        if "fund" not in s:
            s.update(fund=RollingQuantile(int(self.p("fund_window"))), fund_last=-10**15,
                     prem=EWMean(self.p("prem_hl_s")), prem_v=EWVar(self.p("prem_hl_s")),
                     gap=EWVar(self.p("gap_hl_s")), doi=EWVar(self.p("doi_hl_s")), doi_last=-10**15,
                     pub=-10**15, last_ctx_ts=-1, crowding=0.0, feats={})
        return s

    def features(self, coin: str, now_ms: int, st) -> dict:
        """Update the per-coin estimators (cheap) and return the current feature dict."""
        s = self._st(coin)
        f = {"f_z": 0.0, "z_doi_1h": 0.0, "ret_1h": 0.0, "prem_dev": 0.0, "prem_z": 0.0, "gap_z": 0.0, "ok_ctx": False}
        ctx = st.ctx
        if ctx is not None and ctx.oracle_px > 0 and ctx.mark_px > 0:
            f["ok_ctx"] = True
            fund = ctx.funding_hr
            if now_ms - s["fund_last"] >= self.p("fund_sample_s") * 1000:
                s["fund"].add(fund)
                s["fund_last"] = now_ms
            q = s["fund"]
            if len(q) >= 60:
                mad = max(q.mad(), 1e-7)
                f["f_z"] = (fund - q.median()) / (1.4826 * mad)
            elif st.funding is not None:
                f["f_z"] = float(st.funding.funding_z or 0.0)
            prem = (ctx.mark_px - ctx.oracle_px) / ctx.oracle_px * 1e4
            if ctx.ts != s["last_ctx_ts"]:
                s["last_ctx_ts"] = ctx.ts
                s["prem"].add(prem, ctx.ts)
                s["prem_v"].add(prem, ctx.ts)
            f["prem_dev"] = prem - s["prem"].m if s["prem"].n > 1 else 0.0
            sd = s["prem_v"].std
            f["prem_z"] = f["prem_dev"] / sd if s["prem_v"].n >= 30 and sd > 1e-6 else 0.0
            doi = st.oi_change(3600, now_ms)
            if now_ms - s["doi_last"] >= 60_000:
                s["doi"].add(doi, now_ms)
                s["doi_last"] = now_ms
            f["z_doi_1h"] = doi / max(s["doi"].std if s["doi"].n >= 30 else 0.0, 0.005)
        f["ret_1h"] = st.ret_bps(3600, now_ms)
        if st.ref_mid > 0 and st.mid > 0 and st.ref_age_ms(now_ms) <= self.p("max_ref_age_ms"):
            g = (math.log(st.ref_mid) - math.log(st.mid)) * 1e4   # >0: HL cheap vs Binance
            s["gap"].add(g, now_ms)
            f["gap_z"] = s["gap"].z(g, 0.05) if s["gap"].n >= 30 else 0.0
        else:
            f["gap_z"] = float("nan")
        f["crowding"] = crowding_score(f["f_z"], f["z_doi_1h"], f["ret_1h"], f["prem_dev"])
        s["crowding"] = f["crowding"]
        s["feats"] = f
        return f

    def evaluate(self, coin, now_ms, st):
        s = self._st(coin)
        f = self.features(coin, now_ms, st)
        if now_ms - s["pub"] >= self.p("publish_s") * 1000 and f["ok_ctx"]:
            st.board["crowding"] = (now_ms, f["crowding"])
            s["pub"] = now_ms
        if not self.common_ok(st, now_ms):
            return None
        sig = self._s1(coin, now_ms, st, f)
        if sig is None:
            sig = self._s2(coin, now_ms, st, f)
        return sig

    def _s1(self, coin, now_ms, st, f):
        pd = f["prem_dev"]
        if not f["ok_ctx"] or abs(pd) < self.p("s1_prem_dev") or abs(f["prem_z"]) < self.z(self.p("s1_prem_z")):
            return None
        d = -1 if pd > 0 else 1                       # short the rich perp
        gz = f["gap_z"]
        # rich HL perp -> Binance below HL -> g negative: require gap z on the same side
        if not math.isfinite(gz) or gz * d < self.z(self.p("s1_gap_z")):
            return None
        if f["prem_z"] * (-d) < self.z(self.p("s1_prem_z")):
            return None
        b = self.store.states.get("BTC")
        if b is not None and b.mid > 0 and abs(b.ret_bps(60, now_ms)) >= self.p("s1_btc_quiet_sig") * b.sig(60):
            return None
        if self.in_cooldown(coin, d, now_ms):
            return None
        strength = clip((abs(f["prem_z"]) - 2.5) / 2.0)
        edge = self.p("s1_edge_k") * abs(pd)
        return self.emit(st, now_ms, d, strength, edge, self.p("s1_horizon_s"), self.p("s1_ttl_ms"),
                         mode="S1", entry_style="PT", setup_key="S1", cooldown_s=self.p("s1_cooldown_s"),
                         tp_bps=max(4.5, 0.6 * abs(pd)), sl_bps=max(4.0, 0.8 * st.sig(120)),
                         time_stop_s=self.p("s1_time_stop_s"), prem_dev=round(pd, 3), prem_z=round(f["prem_z"], 3),
                         gap_z=round(gz, 3), crowding=round(f["crowding"], 3))

    def _s2(self, coin, now_ms, st, f):
        c = f["crowding"]
        if abs(c) < self.p("s2_crowding"):
            return None
        d = -1 if c > 0 else 1                        # longs crowded -> short the unwind
        if st.oi_change(60, now_ms) > self.p("s2_doi_60s"):
            return None
        if st.z_sv(15, now_ms) * d < self.z(self.p("s2_z_sv_15")):
            return None
        # 15-min extreme on the crowd's side broken (exclude the last 10 s)
        cut_hi = now_ms - 10_000
        cut_lo = now_ms - int(self.p("s2_low_window_s") * 1000)
        ext = None
        for t, m in reversed(st.mid_1s.buf):
            if t < cut_lo:
                break
            if t > cut_hi:
                continue
            ext = m if ext is None else (min(ext, m) if d < 0 else max(ext, m))
        if ext is None or (st.mid - ext) * d <= 0:
            return None
        if self.in_cooldown(coin, d, now_ms):
            return None
        s180 = st.sig(180)
        strength = clip((abs(c) - 0.7) / 0.3)
        return self.emit(st, now_ms, d, strength, self.p("s2_edge_k") * s180, self.p("s2_horizon_s"),
                         self.p("s2_ttl_ms"), mode="S2", entry_style="PI", setup_key="S2",
                         cooldown_s=self.p("s2_cooldown_s"), tp_bps=max(4.5, s180), sl_bps=max(3.0, 0.8 * s180),
                         time_stop_s=self.p("s2_time_stop_s"), crowding=round(c, 3), level_px=ext)
