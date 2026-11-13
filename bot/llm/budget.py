"""BudgetGuard: rolling 24 h spend per agent and in total.

Cost is computed from the response ``usage`` block:
  input_tokens * in + output_tokens * out
  + cache_read_input_tokens * in * cache_read_mult
  + cache_creation_input_tokens * in * cache_write_mult      (1 h TTL writes = 2x)
all per million tokens, prices from ``cfg.llm.prices_per_mtok``.
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any, Mapping

log = logging.getLogger("bot.llm.budget")

DAY_MS = 86_400_000


class BudgetGuard:
    def __init__(self, llm_cfg: Any, clock: Any):
        self.clock = clock
        self.hard_cap = float(llm_cfg.hard_cap_usd_24h)
        caps = llm_cfg.agent_caps_usd
        self.caps = {str(k).lower(): float(caps[k]) for k in caps.keys()}
        self.degrade_frac = float(llm_cfg.degrade_at_fraction)
        pr = llm_cfg.prices_per_mtok
        self.prices: dict[str, dict[str, float]] = {}
        for m in pr.keys():
            p = pr[m]
            self.prices[m] = {k: float(p[k]) for k in p.keys()}
        self._spend: deque[tuple[int, str, float]] = deque()

    # ------------------------------------------------------------ pricing
    def cost(self, model: str, usage: Mapping[str, Any] | None) -> float:
        if not usage:
            return 0.0
        p = self.prices.get(model)
        if p is None:
            log.warning("no price for model %s; assuming sonnet-class prices", model)
            p = {"input": 2.0, "output": 10.0, "cache_read_mult": 0.1, "cache_write_mult": 2.0}
        i = float(usage.get("input_tokens") or 0)
        o = float(usage.get("output_tokens") or 0)
        cr = float(usage.get("cache_read_input_tokens") or 0)
        cw = float(usage.get("cache_creation_input_tokens") or 0)
        pin = p["input"]
        usd = (i * pin + o * p["output"] + cr * pin * p.get("cache_read_mult", 0.1)
               + cw * pin * p.get("cache_write_mult", 2.0))
        return usd / 1e6

    def worst_case(self, model: str, input_tokens: int, max_tokens: int) -> float:
        """Upper bound for one call: every input token billed as a cache write."""
        p = self.prices.get(model) or {"input": 2.0, "output": 10.0, "cache_write_mult": 2.0}
        return (input_tokens * p["input"] * max(1.0, p.get("cache_write_mult", 2.0))
                + max_tokens * p["output"]) / 1e6

    # ------------------------------------------------------------ accounting
    def _prune(self) -> None:
        cut = self.clock.now_ms() - DAY_MS
        while self._spend and self._spend[0][0] < cut:
            self._spend.popleft()

    def record(self, agent: str, usd: float) -> None:
        if usd > 0:
            self._spend.append((self.clock.now_ms(), agent.lower(), usd))

    def spent(self, agent: str | None = None) -> float:
        self._prune()
        if agent is None:
            return sum(x[2] for x in self._spend)
        a = agent.lower()
        return sum(x[2] for x in self._spend if x[1] == a)

    def cap(self, agent: str) -> float:
        return self.caps.get(agent.lower(), self.hard_cap)

    def allow(self, agent: str, worst_case_usd: float = 0.0) -> bool:
        if self.spent() + worst_case_usd > self.hard_cap:
            return False
        return self.spent(agent) + worst_case_usd <= self.cap(agent)

    def degraded(self, agent: str) -> bool:
        return (self.spent(agent) >= self.degrade_frac * self.cap(agent)
                or self.spent() >= self.degrade_frac * self.hard_cap)

    def exhausted(self, agent: str) -> bool:
        return self.spent(agent) >= self.cap(agent) or self.spent() >= self.hard_cap

    def snapshot(self) -> dict[str, float]:
        out = {a: round(self.spent(a), 4) for a in self.caps}
        out["total"] = round(self.spent(), 4)
        return out
