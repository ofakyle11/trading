"""Allocator: Thompson admission for exploratory signals and an evidence-based size ladder.

explore_admit draws once from the predictive edge gauss(mean, sd) and admits when the draw clears
the threshold, so a cell is admitted with probability Phi((mean - theta) / sd): promising but
uncertain cells still get explored, clearly negative ones almost never.

size_usd climbs cfg.learn.allocator.ladder ([p_positive, n, usd] steps, ascending) once a cell's
trade record is strong enough. A negative mean over the recent demote_window trades drops one step.
The result is never below base_usd. The ladder only scales the order size the caller proposes;
risk limits and breakers still apply downstream and are never touched here.
"""
from __future__ import annotations

import random
from typing import Any


class Allocator:
    def __init__(self, cfg, seed: int = 13):
        a = cfg.learn.allocator
        self.thompson = bool(a.thompson)
        self.ladder: list[tuple[float, float, float]] = sorted(
            (float(p), float(n), float(usd)) for p, n, usd in a.ladder)
        self.demote_window = int(a.demote_window)
        self._rng = random.Random(seed)

    def explore_admit(self, mean_bps: float, sd_bps: float, theta_bps: float) -> bool:
        """Thompson: admit when one draw from gauss(mean, sd) >= theta (posterior mean if thompson is off)."""
        if not self.thompson or sd_bps <= 0:
            return mean_bps >= theta_bps
        return self._rng.gauss(mean_bps, sd_bps) >= theta_bps

    def step(self, p_positive: float, n_eff: float, recent_mean_bps: float | None = None) -> int:
        """Ladder step reached: 0 = base, k = ladder[k-1]; a negative recent mean drops one step."""
        k = 0
        for i, (p, n, _usd) in enumerate(self.ladder):
            if p_positive >= p and n_eff >= n:
                k = i + 1
        if recent_mean_bps is not None and recent_mean_bps < 0:
            k = max(0, k - 1)
        return k

    def size_usd(self, base_usd: float, p_positive: float, n_eff: float,
                 recent_mean_bps: float | None) -> float:
        k = self.step(p_positive, n_eff, recent_mean_bps)
        return base_usd if k == 0 else max(base_usd, self.ladder[k - 1][2])

    def export_state(self) -> dict[str, Any]:
        return {"version": 1}       # stateless apart from the rng, which is deliberately not persisted

    def import_state(self, d: dict[str, Any]) -> None:
        return None
