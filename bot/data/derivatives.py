"""DerivativesAgent: funding, predicted funding, open interest, OI caps.

The websocket activeAssetCtx (~1/s, written by MarketData) is primary; REST
metaAndAssetCtxs every 15 s is the fallback and gives the cross-section.
Publishes FundingInfo per coin on deriv.funding.{coin} and on the coin state.
"""
from __future__ import annotations

import statistics
from typing import Any

from ..core.agent import BaseAgent
from ..core.models import FundingInfo
from . import hl_parse
from .hl_rest import HlRest


class DerivativesAgent(BaseAgent):
    name = "Derivatives"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c = self.cfg.derivatives
        self.store = ctx.market
        self.rest: HlRest = ctx.services["hl_rest"]
        self.hist: dict[str, list[float]] = {}         # hourly funding history (fractions)
        self.predicted: dict[str, tuple[float | None, float | None, int]] = {}
        self.oi_caps: set[str] = set()

    async def on_start(self) -> None:
        self.every(self.c.ctx_poll_s, self._poll_ctx, "ctx", initial_delay_s=2)
        self.every(self.c.predicted_poll_s, self._poll_predicted, "predicted", initial_delay_s=3)
        self.spawn(self._load_history(), "history")

    async def _load_history(self) -> None:
        now = self.clock.now_ms()
        for coin in list(self.store.universe):
            try:
                rows = await self.rest.funding_history(coin, now - self.c.funding_hist_hours * 3_600_000)
                self.hist[coin] = [float(r["fundingRate"]) for r in rows]
            except Exception as e:
                self.log.debug("funding history %s: %s", coin, e)

    async def _poll_ctx(self) -> None:
        uni, ctxs = await self.rest.meta_and_ctxs()
        now = self.clock.now_ms()
        self.oi_caps = set(await self.rest.oi_caps())
        for u, x in zip(uni, ctxs):
            coin = u["name"]
            st = self.store.states.get(coin)
            if st is None or coin not in self.store.universe and coin not in self.store.draining:
                continue
            if st.ctx is None or now - st.ctx.ts > self.c.ws_ctx_fallback_age_s * 1000:
                ctx = hl_parse.parse_ctx(coin, x, now, "rest")
                st.apply_ctx(ctx)
                self.publish(f"md.ctx.{coin}", ctx)
            self._publish_funding(coin, now)

    async def _poll_predicted(self) -> None:
        try:
            rows = await self.rest.predicted_fundings()
        except Exception as e:
            self.log.debug("predicted fundings: %s", e)
            return
        for coin, venues in rows or []:
            hl = bn = None
            nxt = 0
            for v, d in venues:
                if not d:
                    continue
                if v == "HlPerp":
                    hl = float(d["fundingRate"])
                    nxt = int(d.get("nextFundingTime", 0))
                elif v == "BinPerp":
                    bn = float(d["fundingRate"])
            self.predicted[coin] = (hl, bn, nxt)

    def _publish_funding(self, coin: str, now: int) -> None:
        st = self.store.states[coin]
        if st.ctx is None:
            return
        f = st.ctx.funding_hr
        h = self.hist.get(coin, [])
        if len(h) >= 24:
            med = statistics.median(h)
            mad = statistics.median(abs(x - med) for x in h) or 1e-9
            z = (f - med) / (1.4826 * mad)
        else:
            z = 0.0
        hl, bn, nxt = self.predicted.get(coin, (None, None, now - now % 3_600_000 + 3_600_000))
        fi = FundingInfo(coin, now, f, max(-10.0, min(10.0, z)), hl, bn, nxt or (now - now % 3_600_000 + 3_600_000),
                         st.oi_change(300, now), st.oi_change(3600, now), coin in self.oi_caps)
        st.funding = fi
        self.publish(f"deriv.funding.{coin}", fi)

    def status(self) -> dict[str, Any]:
        return {"hist_coins": len(self.hist), "oi_caps": len(self.oi_caps)}
