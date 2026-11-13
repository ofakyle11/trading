"""EdgeBook: hierarchical, time-decayed record of realised signal edge.

Every resolved signal (see MarkoutTracker OUTCOME) is folded into four levels of
decayed sufficient statistics (weight W, sum, sum of squares):

    family  ->  strategy:mode  ->  strategy:mode+regime  ->  cell

where cell = ``cell_key(strategy, mode, coin, regime, trend)``. Weights decay
lazily by ``2 ** (-dt / half_life_s)``, so old evidence fades.

Prediction (``predict``) walks down the chain with shrinkage:

    root mean   = prior_kappa * clamp(claimed_bps, -cap_bps, +cap_bps)
    root var    = max(min_sd_bps, cap_bps / 2) ** 2
    level mean  = (W * m_level   + prior_n * parent_mean) / (W + prior_n)
    level var   = (W * var_level + prior_n * parent_var)  / (W + prior_n)
    level n_eff = W + prior_n * n_parent / (n_parent + prior_n)     (root n_eff = 0)

so an empty level returns its parent and a sibling cell borrows from its parent.
Returned values for the cell level:

    mean_bps = level mean clamped to +-cap_bps
    sd_bps   = max(max(sqrt(level var), min_sd_bps) / sqrt(n_eff + prior_n),
                   min_sd_bps / sqrt(n_eff + 1))                       (sd of the mean, floored)
    n_eff    = level n_eff (own weight plus the shrunk evidence inherited from the parents)

``sample`` is a Thompson draw ``gauss(mean_bps, sd_bps)``. Realised inputs are
winsorised to +-4*cap_bps so a single print cannot dominate.

Per-trade results (``observe_trade``) are kept separately per cell with
``trade_half_life_s``: ``trade_stats`` returns (mean, sd, n_eff, p_positive) with
sd floored at min_sd_bps and p_positive = Phi(mean / (sd / sqrt(n_eff))).

Memory is bounded: at most ``max_cells`` (20000) entries per table; when exceeded
the lowest-decayed-weight entries are evicted down to 90% of the cap.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Any

MAX_CELLS = 20000


def trend_rel(side: int, trend_dir: float) -> str:
    x = side * (trend_dir or 0.0)
    return "with" if x >= 0.3 else "against" if x <= -0.3 else "flat"


def cell_key(strategy: str, mode: str, coin: str, regime: str, trend: str) -> str:
    return f"{strategy}:{mode}|{coin}|{regime}|{trend}"


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass(slots=True)
class _Stat:
    w: float = 0.0
    s: float = 0.0
    ss: float = 0.0
    c: float = 0.0        # decayed sum of claimed_bps (for dashboards)
    t: int = 0            # ms of last decay
    meta: list | None = None   # cells only: [strategy, mode, family, coin, regime, trend]

    def view(self, now_ms: int, hl_ms: float) -> tuple[float, float, float, float]:
        f = 2.0 ** (-(now_ms - self.t) / hl_ms) if now_ms > self.t else 1.0
        return self.w * f, self.s * f, self.ss * f, self.c * f

    def add(self, x: float, claimed: float, now_ms: int, hl_ms: float) -> None:
        self.w, self.s, self.ss, self.c = self.view(now_ms, hl_ms)
        self.t = max(self.t, now_ms)
        self.w += 1.0
        self.s += x
        self.ss += x * x
        self.c += claimed

    def to_list(self) -> list:
        return [self.w, self.s, self.ss, self.c, self.t, self.meta]

    @classmethod
    def from_list(cls, v: list) -> "_Stat":
        return cls(float(v[0]), float(v[1]), float(v[2]), float(v[3]), int(v[4]), v[5] if len(v) > 5 else None)


def _moments(w: float, s: float, ss: float) -> tuple[float, float]:
    if w <= 1e-12:
        return 0.0, 0.0
    m = s / w
    return m, max(ss / w - m * m, 0.0)


class EdgeBook:
    def __init__(self, cfg, seed: int = 11, max_cells: int = MAX_CELLS):
        e = cfg.learn.edge
        self.hl_ms = float(e.half_life_s) * 1000.0
        self.trade_hl_ms = float(e.trade_half_life_s) * 1000.0
        self.n0 = float(e.prior_n)
        self.kappa = float(e.prior_kappa)
        self.cap = float(e.cap_bps)
        self.min_sd = float(e.min_sd_bps)
        self.root_var = max(self.min_sd, self.cap / 2.0) ** 2
        self.max_cells = max_cells
        self.rng = random.Random(seed)
        self._stats: dict[str, _Stat] = {}
        self._trades: dict[str, _Stat] = {}

    # ---- keys -------------------------------------------------------------
    @staticmethod
    def _keys(strategy, mode, family, coin, regime, trend) -> list[str]:
        sm = f"{strategy}:{mode}"
        return [f"F|{family}", f"S|{sm}", f"R|{sm}|{regime or ''}",
                "C|" + cell_key(strategy, mode, coin, regime or "", trend or "")]

    # ---- signal edge ------------------------------------------------------
    def observe_signal(self, strategy, mode, family, coin, regime, trend,
                       claimed_bps, realised_bps, now_ms) -> None:
        if realised_bps is None or not math.isfinite(realised_bps):
            return
        lim = 4.0 * self.cap
        x = min(max(float(realised_bps), -lim), lim)
        claimed = float(claimed_bps or 0.0)
        keys = self._keys(strategy, mode, family, coin, regime, trend)
        for k in keys:
            st = self._stats.get(k)
            if st is None:
                st = self._stats[k] = _Stat(t=int(now_ms))
                if k[0] == "C":
                    st.meta = [strategy, mode, family, coin, regime or "", trend or ""]
            st.add(x, claimed, int(now_ms), self.hl_ms)
        self._bound(self._stats, now_ms, self.hl_ms)

    def _chain(self, keys: list[str], claimed_bps, now_ms) -> tuple[float, float, float]:
        c = float(claimed_bps or 0.0)
        mean = self.kappa * min(max(c, -self.cap), self.cap)
        var, n_eff = self.root_var, 0.0
        n0 = self.n0
        for k in keys:
            st = self._stats.get(k)
            if st is None:
                w = 0.0
            else:
                w, s, ss, _ = st.view(now_ms, self.hl_ms)
            if w > 1e-12:
                m, v = _moments(w, s, ss)
                mean = (w * m + n0 * mean) / (w + n0)
                var = (w * v + n0 * var) / (w + n0)
            n_eff = w + n0 * n_eff / (n_eff + n0)
        return mean, var, n_eff

    def predict(self, strategy, mode, family, coin, regime, trend, claimed_bps, now_ms) -> tuple[float, float, float]:
        mean, var, n_eff = self._chain(self._keys(strategy, mode, family, coin, regime, trend), claimed_bps, now_ms)
        # n_eff already carries the inherited prior mass: floor at the contract's min_sd / sqrt(n_eff + 1)
        sd = max(max(math.sqrt(var), self.min_sd) / math.sqrt(n_eff + self.n0), self.min_sd / math.sqrt(n_eff + 1.0))
        return min(max(mean, -self.cap), self.cap), sd, n_eff

    def sample(self, strategy, mode, family, coin, regime, trend, claimed_bps, now_ms) -> float:
        mean, sd, _ = self.predict(strategy, mode, family, coin, regime, trend, claimed_bps, now_ms)
        return self.rng.gauss(mean, sd)

    def cell_weight(self, cell: str, now_ms: int) -> float:
        st = self._stats.get("C|" + cell)
        return st.view(now_ms, self.hl_ms)[0] if st else 0.0

    # ---- per-trade results --------------------------------------------------
    def observe_trade(self, cell: str, net_bps: float, now_ms) -> None:
        if net_bps is None or not math.isfinite(net_bps):
            return
        st = self._trades.get(cell)
        if st is None:
            st = self._trades[cell] = _Stat(t=int(now_ms))
        st.add(float(net_bps), 0.0, int(now_ms), self.trade_hl_ms)
        self._bound(self._trades, now_ms, self.trade_hl_ms)

    def trade_stats(self, cell: str, now_ms) -> tuple[float, float, float, float]:
        st = self._trades.get(cell)
        if st is None:
            return 0.0, self.min_sd, 0.0, 0.5
        w, s, ss, _ = st.view(now_ms, self.trade_hl_ms)
        if w <= 1e-12:
            return 0.0, self.min_sd, 0.0, 0.5
        m, v = _moments(w, s, ss)
        sd = max(math.sqrt(v), self.min_sd)
        return m, sd, w, _phi(m / (sd / math.sqrt(w)))

    # ---- reporting ----------------------------------------------------------
    def _cell_rows(self, now_ms) -> list[dict]:
        rows = []
        for k, st in self._stats.items():
            if k[0] != "C" or not st.meta:
                continue
            w, s, _, c = st.view(now_ms, self.hl_ms)
            if w < 1.0:
                continue
            strategy, mode, family, coin, regime, trend = st.meta
            claimed = c / w
            mean, sd, n_eff = self.predict(strategy, mode, family, coin, regime, trend, claimed, now_ms)
            cell = k[2:]
            tm, _, tn, tp = self.trade_stats(cell, now_ms)
            rows.append({"cell": cell, "strategy": strategy, "mode": mode, "family": family, "coin": coin,
                         "regime": regime, "trend": trend, "n": round(w, 2), "raw_mean_bps": round(s / w, 3),
                         "claimed_bps": round(claimed, 3), "mean_bps": round(mean, 3), "sd_bps": round(sd, 3),
                         "n_eff": round(n_eff, 2), "trade_n": round(tn, 2), "trade_mean_bps": round(tm, 3),
                         "trade_p_positive": round(tp, 4)})
        return rows

    def top_cells(self, now_ms, n: int = 10) -> list[dict]:
        return heapq.nlargest(n, self._cell_rows(now_ms), key=lambda r: r["mean_bps"])

    def bottom_cells(self, now_ms, n: int = 10) -> list[dict]:
        return heapq.nsmallest(n, self._cell_rows(now_ms), key=lambda r: r["mean_bps"])

    def extremes(self, now_ms, n: int = 10) -> tuple[list[dict], list[dict]]:
        """(top_cells, bottom_cells) from one O(cells) scan."""
        rows = self._cell_rows(now_ms)
        key = lambda r: r["mean_bps"]   # noqa: E731
        return heapq.nlargest(n, rows, key=key), heapq.nsmallest(n, rows, key=key)

    # ---- memory / persistence -------------------------------------------------
    def _bound(self, table: dict[str, _Stat], now_ms, hl_ms: float) -> None:
        if len(table) <= self.max_cells:
            return
        keep = int(self.max_cells * 0.9)
        ranked = sorted(table.items(), key=lambda kv: kv[1].view(now_ms, hl_ms)[0], reverse=True)
        table.clear()
        table.update(ranked[:keep])

    def export_state(self) -> dict:
        return {"v": 1, "stats": {k: st.to_list() for k, st in self._stats.items()},
                "trades": {k: st.to_list() for k, st in self._trades.items()}}

    def import_state(self, d: dict) -> None:
        if not isinstance(d, dict):
            return
        self._stats = {k: _Stat.from_list(v) for k, v in (d.get("stats") or {}).items()}
        self._trades = {k: _Stat.from_list(v) for k, v in (d.get("trades") or {}).items()}

    def summary(self) -> dict[str, Any]:
        return {"entries": len(self._stats), "trade_cells": len(self._trades)}
