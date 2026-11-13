"""LeadLagAgent (XASSET).

Mode "X" (cross-venue): Binance moved, Hyperliquid has not yet. Gap
``g = (ln mid_bn - ln mid_hl)*1e4`` sampled on a 250 ms grid using LOCAL receive
timestamps; ``basis = EWmean(g, 60 s)`` (10 s half-life for 60 s after each hour);
``gap_dev = g - basis``. Disabled for a coin while ref data is older than 500 ms.

Mode "L" (leader -> alt): BTC/ETH 3 s impulse, alt residual ``beta*r_L - r_i``.
Betas are estimated online from 1 s mid returns once per second for the whole
universe (amortised), as a Dimson beta (sum of lagged betas, lags 0-5 s), plus
the best-lag correlation. The leader per alt is the one with the higher rho.
Publishes ``st.board["beta_btc"] = (ts, {"beta", "rho", "lag"})`` per alt.

Adaptation: the spec's 250 ms grid is used for the cross-venue gap; leader/alt
betas use the 1 s mid ring (the finest shared history MarketState keeps).
Per-impulse cap: at most 5 coins per (leader, direction, impulse second); since
signals are emitted sequentially, ranking is first-come within the cap.
"""
from __future__ import annotations

import math
from collections import deque
from typing import ClassVar

from ..data.indicators import EWMean, EWRegression, EWVar, clip
from ..data.market_state import BBO, REF, SEC
from .base import BaseScanner

LEADERS = ("BTC", "ETH")
LAGS = (0, 1, 2, 3, 4, 5)


class _Pair:
    __slots__ = ("regs",)

    def __init__(self, hl: float):
        self.regs = {k: EWRegression(hl) for k in LAGS}

    def stats(self) -> tuple[float, float, int, int]:
        beta = sum(r.beta for r in self.regs.values())
        best_k, best_r = 0, 0.0
        for k, r in self.regs.items():
            c = r.corr
            if c > best_r:
                best_k, best_r = k, c
        return beta, best_r, best_k, self.regs[0].n


class LeadLagAgent(BaseScanner):
    name = "LeadLag"
    family = "XASSET"
    triggers = BBO | REF | SEC
    cadence_ms = 250
    warmup_s = 1800
    needs_book = False
    allow_in_cascade = False
    params = {
        "beta_hl_s": 1800, "min_pairs_n": 300, "board_s": 1.0,
        # L
        "rl_window_s": 3, "rl_sig": 3.0, "resid_min": 3.0, "resid_beta_frac": 0.5, "min_rho": 0.3,
        "lag_min": 1, "lag_max": 5, "max_leader_reversal": 0.3,
        "c_prior": 0.6, "c_lo": 0.2, "c_hi": 0.9, "c_prior_n": 300, "c_hl_s": 3600, "c_horizon_s": 10,
        # X
        "grid_ms": 250, "basis_hl_s": 60, "basis_hl_reset_s": 10, "basis_reset_window_s": 60,
        "gap_sig_hl_s": 300, "gap_min": 2.5, "gap_sig_k": 2.5, "bn_move_frac": 0.7, "hl_move_frac": 0.3,
        "max_ref_age_ms": 500, "min_ref_trades": 3, "c_x": 0.5,
        # out
        "ttl_ms": 1200, "tp_k": 0.8, "tp_min": 4.5, "time_stop_s": 30, "cooldown_s": 10,
        "impulse_cap": 5,
    }
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {
        "rl_sig": (1.5, 5.0), "resid_min": (1.5, 6.0), "resid_beta_frac": (0.25, 0.9), "min_rho": (0.15, 0.6),
        "max_leader_reversal": (0.15, 0.6), "gap_min": (1.25, 5.0), "gap_sig_k": (1.25, 4.0),
        "bn_move_frac": (0.4, 1.0), "c_x": (0.25, 0.9),
    }   # tp_k is not tunable: it only shapes the exit feature, which the lab's markout cannot score

    def __init__(self, cfg, store, tracker, now_ms):
        super().__init__(cfg, store, tracker, now_ms)
        self._sec = -1
        self._pairs: dict[tuple[str, str], _Pair] = {}
        self._last1s: dict[str, tuple[int, float]] = {}
        self._c: dict[str, EWRegression] = {}
        self._resid_hist: dict[str, deque] = {}
        self._impulses: dict[tuple, int] = {}

    # ------------------------------------------------------------- once-per-second cross-coin step
    def _step(self, now_ms: int) -> None:
        states = self.store.states
        rets: dict[str, float] = {}
        ts_now = None
        for coin in set(self.store.universe) | set(LEADERS):
            st = states.get(coin)
            if st is None or len(st.mid_1s) < 2:
                continue
            (t0, m0), (t1, m1) = st.mid_1s.buf[-2], st.mid_1s.buf[-1]
            prev = self._last1s.get(coin)
            if prev is not None and prev[0] == t1:
                continue          # no new second for this coin
            self._last1s[coin] = (t1, m1)
            if t1 - t0 != 1000 or m0 <= 0 or m1 <= 0:
                continue
            rets[coin] = (math.log(m1 / m0) * 1e4, t1)
            ts_now = t1
        if not rets:
            return
        hl = self.p("beta_hl_s")
        for L in LEADERS:
            lr = rets.get(L)
            if lr is None:
                continue
            hist = self._leader_hist(L)
            hist.append(lr[0])            # hist[-1] = current second, hist[-1-k] = k seconds ago
            for coin, (r, t) in rets.items():
                if coin in LEADERS or t != lr[1]:
                    continue
                pr = self._pairs.get((coin, L))
                if pr is None:
                    pr = self._pairs[(coin, L)] = _Pair(hl)
                for k, reg in pr.regs.items():
                    if len(hist) > k:
                        reg.add(hist[-1 - k], r)
        # publish beta_btc and update the c_i regressions
        for coin, (r, t) in rets.items():
            if coin in LEADERS:
                continue
            beta, rho, lag, n = self.pair_stats(coin, "BTC")
            st = states.get(coin)
            # shadows walk the whole universe here, outside the per-coin board guard: never publish
            if st is not None and n >= self.p("min_pairs_n") and not self.shadow:
                st.board["beta_btc"] = (now_ms, {"beta": beta, "rho": rho, "lag": lag})
            self._update_c(coin, st, t)

    def _leader_hist(self, L: str) -> deque:
        h = getattr(self, "_lh", None)
        if h is None:
            h = self._lh = {}
        d = h.get(L)
        if d is None:
            d = h[L] = deque(maxlen=len(LAGS) + 1)
        return d

    def _update_c(self, coin: str, st, t: int) -> None:
        if st is None:
            return
        hist = self._resid_hist.setdefault(coin, deque(maxlen=64))
        L, (beta, rho, lag, n) = self.best_leader(coin)
        Ls = self.store.states.get(L) if L else None
        if Ls is None or n < self.p("min_pairs_n"):
            return
        r_i = st.ret_bps(3)
        r_L = Ls.ret_bps(3)
        hist.append((t, beta * r_L - r_i, st.mid))
        h = int(self.p("c_horizon_s") * 1000)
        reg = self._c.get(coin)
        if reg is None:
            reg = self._c[coin] = EWRegression(self.p("c_hl_s"))
        while hist and t - hist[0][0] >= h:
            t0, res0, m0 = hist.popleft()
            if t - t0 == h and m0 > 0 and st.mid > 0:
                reg.add(res0, math.log(st.mid / m0) * 1e4)

    # ------------------------------------------------------------- stats API (tests may override)
    def pair_stats(self, coin: str, leader: str) -> tuple[float, float, int, int]:
        pr = self._pairs.get((coin, leader))
        return pr.stats() if pr else (0.0, 0.0, 0, 0)

    def best_leader(self, coin: str):
        best = (None, (0.0, 0.0, 0, 0))
        for L in LEADERS:
            if L == coin:
                continue
            s = self.pair_stats(coin, L)
            if best[0] is None or s[1] > best[1][1]:
                best = (L, s)
        return best

    def c_coef(self, coin: str) -> float:
        reg = self._c.get(coin)
        prior, n0 = self.p("c_prior"), self.p("c_prior_n")
        if reg is None or reg.n < 30:
            c = prior
        else:
            c = (n0 * prior + reg.n * reg.beta) / (n0 + reg.n)
        return clip(c, self.p("c_lo"), self.p("c_hi"))

    # ------------------------------------------------------------- per-coin
    def update(self, coin, st, now_ms) -> None:
        s = self.cs(coin)
        if "basis" not in s:
            s.update(basis=EWMean(self.p("basis_hl_s")), basis_fast=EWMean(self.p("basis_hl_reset_s")),
                     gsd=EWVar(self.p("gap_sig_hl_s")), next_grid=0, persist=0, gap_dev=0.0)
        if st.ref_mid <= 0 or st.mid <= 0 or st.ref_age_ms(now_ms) > self.p("max_ref_age_ms"):
            s["persist"] = 0
            return
        if now_ms < s["next_grid"]:
            return
        grid = int(self.p("grid_ms"))
        s["next_grid"] = now_ms - now_ms % grid + grid
        g = (math.log(st.ref_mid) - math.log(st.mid)) * 1e4
        s["basis"].add(g, now_ms)
        s["basis_fast"].add(g, now_ms)
        in_reset = (now_ms % 3_600_000) < self.p("basis_reset_window_s") * 1000
        basis = s["basis_fast"].m if in_reset else s["basis"].m
        if not in_reset:
            s["basis_fast"].m = s["basis"].m   # keep the fast one anchored outside the reset window
        dev = g - basis if s["basis"].n > 1 else 0.0
        s["gsd"].add(dev, now_ms)
        s["gap_dev"] = dev

    def evaluate(self, coin, now_ms, st):
        sec = now_ms // 1000
        if sec != self._sec:
            self._sec = sec
            self._step(now_ms)
        if st.mid <= 0:
            return None
        sig = None
        if coin not in LEADERS:
            sig = self._mode_l(coin, now_ms, st)
        if sig is None:
            sig = self._mode_x(coin, now_ms, st)
        return sig

    def _out(self, st, now_ms, d, strength, edge, resid, lag, mode, persisted, **feat):
        horizon = clip(2 * lag + 5, 5, 30)
        style = "TK" if edge >= self.min_edge_taker and persisted >= 2 else "PI"
        return self.emit(st, now_ms, d, strength, edge, horizon, self.p("ttl_ms"), mode=mode, entry_style=style,
                         setup_key=mode, cooldown_s=self.p("cooldown_s"),
                         tp_bps=max(self.p("tp_min"), self.p("tp_k") * abs(resid)), sl_bps=max(2.0, st.sig(15)),
                         time_stop_s=self.p("time_stop_s"), **feat)

    def _impulse_ok(self, key: tuple) -> bool:
        return self._impulses.get(key, 0) < self.p("impulse_cap")

    def _impulse_add(self, key: tuple) -> None:
        if len(self._impulses) > 512:
            self._impulses.clear()
        self._impulses[key] = self._impulses.get(key, 0) + 1

    def _mode_l(self, coin, now_ms, st):
        L, (beta, rho, lag, n) = self.best_leader(coin)
        if L is None or n < self.p("min_pairs_n"):
            return None
        Ls = self.store.states.get(L)
        if Ls is None or Ls.mid <= 0:
            return None
        w = self.p("rl_window_s")
        r_L = Ls.ret_bps(w, now_ms)
        sig_L = Ls.sig(w)
        if abs(r_L) < self.z(self.p("rl_sig")) * sig_L or rho < self.p("min_rho"):
            return None
        if not (self.p("lag_min") <= lag <= self.p("lag_max")):
            return None
        d = 1 if r_L > 0 else -1
        # leader not reversed > 30% of its move: compare with its peak over the window
        start = Ls.mid_at(Ls.mid_1s.buf[-1][0] - int(w * 1000)) if len(Ls.mid_1s) else 0.0
        if start > 0:
            peak = Ls.mid
            for t, m in reversed(Ls.mid_1s.buf):
                if t < now_ms - w * 1000:
                    break
                peak = max(peak, m) if d > 0 else min(peak, m)
            mv = (peak - start) * d
            if mv > 0 and (peak - Ls.mid) * d > self.p("max_leader_reversal") * mv:
                return None
        r_i = st.ret_bps(w, now_ms)
        resid = beta * r_L - r_i
        if resid * d < max(self.p("resid_min"), self.p("resid_beta_frac") * abs(beta * r_L)):
            return None
        imp = (L, d, int(Ls.mid_1s.buf[-1][0] // 1000) if len(Ls.mid_1s) else now_ms // 1000)
        if not self._impulse_ok(imp):
            return None
        if not self.common_ok(st, now_ms, d):
            return None
        c = self.c_coef(coin)
        edge = c * abs(resid)
        strength = clip(0.5 * clip((abs(r_L) / max(sig_L, 1e-9) - 3.0) / 3.0) + 0.5 * clip((rho - 0.3) / 0.5))
        sig = self._out(st, now_ms, d, strength, edge, resid, lag, "L", 0, leader=L, r_leader=round(r_L, 3),
                        beta=round(beta, 3), rho=round(rho, 3), lag_s=lag, resid_bps=round(resid, 3), c=round(c, 3))
        if sig is not None:
            self._impulse_add(imp)
        return sig

    def _mode_x(self, coin, now_ms, st):
        s = self.cs(coin)
        if "gsd" not in s or st.ref_age_ms(now_ms) > self.p("max_ref_age_ms") or st.ref_mid <= 0:
            if s:
                s["persist"] = 0
            return None
        dev = s["gap_dev"]
        sg = s["gsd"].std if s["gsd"].n >= 30 else 0.0
        if abs(dev) < max(self.p("gap_min"), self.p("gap_sig_k") * sg):
            s["persist"] = 0
            return None
        d = 1 if dev > 0 else -1          # Binance above HL -> HL should go up
        bn = st.ref_ret_bps(2, now_ms)
        hl = st.ret_bps(2, now_ms)
        if bn * d < self.p("bn_move_frac") * abs(dev) or hl * d > self.p("hl_move_frac") * bn * d:
            s["persist"] = 0
            return None
        cnt = 0
        for row in reversed(st.ref_trades.buf):
            if row[0] < now_ms - 2000:
                break
            if row[3] == d:
                cnt += 1
        if cnt < self.p("min_ref_trades"):
            return None
        s["persist"] += 1
        if not self.common_ok(st, now_ms, d):
            return None
        edge = self.p("c_x") * abs(dev)
        strength = clip((abs(dev) / max(self.p("gap_min"), self.p("gap_sig_k") * sg) - 1.0) / 1.5)
        return self._out(st, now_ms, d, strength, edge, dev, 1, "X", s["persist"], gap_dev=round(dev, 3),
                         sig_gap=round(sg, 3), bn_ret_2s=round(bn, 3), hl_ret_2s=round(hl, 3), ref_trades=cnt)
