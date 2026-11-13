"""Hyperliquid REST info client with a weight-based token bucket.

Documented limit: 1200 weight/min per IP. l2Book/allMids weigh 2, other info
requests 20, candleSnapshot +1 per 60 items, fundingHistory +1 per 20 items.
We budget 75% of the limit.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

import httpx

from ..core.models import Candle
from .spec import AssetSpec

log = logging.getLogger("bot.hl_rest")


class RestBudget:
    def __init__(self, per_min: float, burst: float):
        self.rate = per_min / 60.0
        self.cap = burst
        self.tokens = burst
        self.t = time.monotonic()
        self.penalty_until = 0.0
        self.lock = asyncio.Lock()

    async def take(self, w: float) -> None:
        async with self.lock:
            while True:
                now = time.monotonic()
                rate = self.rate / 2 if now < self.penalty_until else self.rate
                self.tokens = min(self.cap, self.tokens + (now - self.t) * rate)
                self.t = now
                if self.tokens >= w:
                    self.tokens -= w
                    return
                await asyncio.sleep((w - self.tokens) / rate)

    def penalize(self, seconds: float = 300) -> None:
        self.penalty_until = time.monotonic() + seconds
        self.tokens = 0


class HlRest:
    def __init__(self, url: str, per_min: float = 900, burst: float = 600, timeout_s: float = 5.0):
        self.url = url
        self.budget = RestBudget(per_min, burst)
        self.client = httpx.AsyncClient(timeout=timeout_s, limits=httpx.Limits(max_connections=4))
        self.calls = 0
        self.errors = 0

    async def close(self) -> None:
        await self.client.aclose()

    async def info(self, body: dict, weight: float = 20) -> Any:
        await self.budget.take(weight)
        delay = 0.5
        for attempt in range(4):
            try:
                self.calls += 1
                r = await self.client.post(self.url, json=body)
                if r.status_code == 429:
                    self.budget.penalize()
                    log.warning("HL REST 429; halving budget for 5 min")
                    await asyncio.sleep(2 + delay)
                elif r.status_code >= 500:
                    await asyncio.sleep(delay)
                else:
                    r.raise_for_status()
                    return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                self.errors += 1
                if attempt == 3:
                    raise
                log.debug("HL REST retry %s: %s", body.get("type"), e)
                await asyncio.sleep(delay)
            delay *= 2
        raise RuntimeError(f"HL REST failed: {body.get('type')}")

    # ------------------------------------------------------------ typed calls
    async def meta_and_ctxs(self) -> tuple[list[dict], list[dict]]:
        meta, ctxs = await self.info({"type": "metaAndAssetCtxs"}, 20)
        return meta["universe"], ctxs

    async def l2book(self, coin: str) -> dict:
        return await self.info({"type": "l2Book", "coin": coin}, 2)

    async def candles(self, coin: str, interval: str, start_ms: int, end_ms: int) -> list[Candle]:
        per = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
               "1d": 86_400_000}.get(interval, 60_000)
        n_est = max(1, min(5000, (end_ms - start_ms) // per))
        raw = await self.info({"type": "candleSnapshot",
                               "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": end_ms}},
                              20 + math.ceil(n_est / 60))
        out = []
        for c in raw or []:
            out.append(Candle(coin, interval, int(c["t"]), int(c["T"]), float(c["o"]), float(c["h"]),
                              float(c["l"]), float(c["c"]), float(c["v"]), int(c.get("n", 0)), True, "rest"))
        return out

    async def funding_history(self, coin: str, start_ms: int) -> list[dict]:
        rows: list[dict] = []
        while True:
            page = await self.info({"type": "fundingHistory", "coin": coin, "startTime": start_ms}, 20 + 25)
            if not page:
                break
            rows.extend(page)
            if len(page) < 500:
                break
            start_ms = int(page[-1]["time"]) + 1
        return rows

    async def predicted_fundings(self) -> list:
        return await self.info({"type": "predictedFundings"}, 20)

    async def oi_caps(self) -> list[str]:
        try:
            return await self.info({"type": "perpsAtOpenInterestCap"}, 20) or []
        except Exception:
            return []


def specs_from_meta(universe: list[dict]) -> dict[str, AssetSpec]:
    out = {}
    for u in universe:
        out[u["name"]] = AssetSpec(u["name"], int(u["szDecimals"]), int(u.get("maxLeverage", 20)))
    return out
