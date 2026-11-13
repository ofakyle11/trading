"""Exit-profile learner: picks a (tp, sl, hold) multiplier profile per strategy family.

Each (family, profile) pair keeps exponentially decayed Normal stats of net trade bps
(half-life 6 h). The posterior mean is shrunk towards 0 with a prior of PRIOR_N
pseudo-trades; the sd of a single trade is floored at SD_FLOOR_BPS, so the sd of the
mean is sd / sqrt(n_eff + PRIOR_N).

choose(explore=True)  -> Thompson draw over profiles, highest draw wins.
choose(explore=False) -> best posterior-mean profile once the family has >= min_n
                         trades in total (raw count), else "base".
Only exit multipliers are learned; risk limits, fees and the fill model are untouched.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

PROFILES: dict[str, tuple[float, float, float]] = {
    "base": (1.0, 1.0, 1.0),
    "tight": (0.7, 0.8, 0.6),
    "wide": (1.4, 1.2, 1.3),
    "quick": (0.6, 0.6, 0.4),
}   # (tp_mult, sl_mult, hold_mult)

HALF_LIFE_S = 6 * 3600
PRIOR_N = 10.0
PRIOR_MEAN = 0.0
SD_FLOOR_BPS = 8.0


@dataclass
class _Stat:
    w: float = 0.0       # decayed weight (n_eff)
    s: float = 0.0       # decayed sum of x
    ss: float = 0.0      # decayed sum of x^2
    last_ms: int = 0
    count: int = 0       # raw, undecayed trade count

    def decayed(self, now_ms: int) -> tuple[float, float, float]:
        if self.w <= 0.0:
            return 0.0, 0.0, 0.0
        f = 0.5 ** (max(0, now_ms - self.last_ms) / (HALF_LIFE_S * 1000.0))
        return self.w * f, self.s * f, self.ss * f

    def add(self, x: float, now_ms: int) -> None:
        self.w, self.s, self.ss = self.decayed(now_ms)
        self.w += 1.0
        self.s += x
        self.ss += x * x
        self.last_ms = max(self.last_ms, now_ms)
        self.count += 1

    def posterior(self, now_ms: int) -> tuple[float, float, float]:
        """(mean, sd_of_mean, n_eff) with prior shrinkage and sd floor."""
        w, s, ss = self.decayed(now_ms)
        n = w + PRIOR_N
        mean = (s + PRIOR_N * PRIOR_MEAN) / n
        var = (ss / w - (s / w) ** 2) if w > 1.0 else 0.0
        sd = max(SD_FLOOR_BPS, math.sqrt(max(0.0, var)))
        return mean, sd / math.sqrt(n), w


class ExitProfiles:
    def __init__(self, cfg, seed: int = 17):
        self.min_n = int(cfg.learn.exits.min_n)
        self.enabled = bool(cfg.learn.exits.enabled)
        self._rng = random.Random(seed)
        self._stats: dict[str, dict[str, _Stat]] = {}

    def _fam(self, family: str) -> dict[str, _Stat]:
        fam = self._stats.get(family)
        if fam is None:
            fam = self._stats[family] = self._fam_template()
        return fam

    def family_n(self, family: str) -> int:
        return sum(st.count for st in self._stats.get(family, {}).values())

    def choose(self, family: str, explore: bool, now_ms: int) -> str:
        if not self.enabled:
            return "base"
        fam = self._fam(family)
        if explore:
            best, best_v = "base", -math.inf
            for p in PROFILES:
                mean, sdm, _ = fam[p].posterior(now_ms)
                v = self._rng.gauss(mean, sdm)
                if v > best_v:
                    best, best_v = p, v
            return best
        if self.family_n(family) < self.min_n:
            return "base"
        return max(PROFILES, key=lambda p: (fam[p].posterior(now_ms)[0], p == "base"))

    def observe(self, family: str, profile: str, net_bps: float, now_ms: int) -> None:
        if profile not in PROFILES or not math.isfinite(net_bps):
            return
        self._fam(family)[profile].add(float(net_bps), int(now_ms))

    def stats(self, now_ms: int | None = None) -> dict:
        """{family: {profile: {mean, sd, n_eff, count}}, plus "_n": family total}."""
        out: dict[str, Any] = {}
        for family, fam in self._stats.items():
            row: dict[str, Any] = {"_n": self.family_n(family)}
            for p, st in fam.items():
                t = st.last_ms if now_ms is None else now_ms
                mean, sdm, n_eff = st.posterior(t)
                row[p] = {"mean": round(mean, 3), "sd": round(sdm, 3),
                          "n_eff": round(n_eff, 2), "count": st.count}
            out[family] = row
        return out

    def export_state(self) -> dict:
        return {"v": 1, "stats": {f: {p: [st.w, st.s, st.ss, st.last_ms, st.count]
                                      for p, st in fam.items()}
                                  for f, fam in self._stats.items()}}

    def import_state(self, d: dict) -> None:
        if not isinstance(d, dict):
            return
        stats: dict[str, dict[str, _Stat]] = {}
        for f, fam in (d.get("stats") or {}).items():
            row = self._fam_template()
            for p, vals in (fam or {}).items():
                if p in PROFILES and isinstance(vals, (list, tuple)) and len(vals) == 5:
                    row[p] = _Stat(float(vals[0]), float(vals[1]), float(vals[2]),
                                   int(vals[3]), int(vals[4]))
            stats[str(f)] = row
        self._stats = stats

    @staticmethod
    def _fam_template() -> dict[str, _Stat]:
        return {p: _Stat() for p in PROFILES}
