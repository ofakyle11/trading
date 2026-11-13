"""WhaleAgent: large single prints / same-address clusters on HL trades -> IntelItem(source="whale")."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from statistics import median
from typing import Any

from bot.core.agent import BaseAgent
from bot.core.models import IntelItem, Trade, TradeBatch
from bot.intel.headline import item_id

DAY_MS = 86_400_000


def median_1m_notional(bucket_vals: list[float]) -> float:
    """Median of 60-second notional sums from 1 s buckets (complete minutes only)."""
    n = len(bucket_vals) // 60
    if n == 0:
        return 0.0
    start = len(bucket_vals) - n * 60
    mins = [sum(bucket_vals[start + i * 60:start + (i + 1) * 60]) for i in range(n)]
    return float(median(mins))


class WhaleDetector:
    def __init__(self, min_usd: float, vol_mult: float, cluster_window_s: float, cooldown_s: float = 60.0):
        self.min_usd = float(min_usd)
        self.vol_mult = float(vol_mult)
        self.win_ms = int(cluster_window_s * 1000)
        self.cool_ms = int(cooldown_s * 1000)
        self._cluster: dict[tuple[str, str, int], deque] = defaultdict(deque)  # (coin,addr,side)->(ts,ntl,px)
        self._last_emit: dict[tuple[str, str], int] = {}
        self._repeat: dict[str, deque] = defaultdict(deque)

    def threshold(self, med_1m: float) -> float:
        return max(self.min_usd, self.vol_mult * med_1m)

    def on_trade(self, t: Trade, med_1m: float) -> dict | None:
        ntl = t.px * t.sz
        addr = (t.buyer if t.side > 0 else t.seller) or ""
        thr = self.threshold(med_1m)
        total, kind, n = ntl, "print", 1
        if addr:
            q = self._cluster[(t.coin, addr, t.side)]
            q.append((t.ts, ntl, t.px))
            while q and t.ts - q[0][0] > self.win_ms:
                q.popleft()
            ctot = sum(x[1] for x in q)
            if ctot > total:
                total, kind, n = ctot, "cluster", len(q)
        if total < thr:
            return None
        ck = (t.coin, addr or f"anon:{t.tid}")
        if t.ts - self._last_emit.get(ck, -10**15) < self.cool_ms:
            return None
        self._last_emit[ck] = t.ts
        rep = 0
        if addr:
            rq = self._repeat[addr]
            rq.append(t.ts)
            while rq and t.ts - rq[0] > DAY_MS:
                rq.popleft()
            rep = len(rq)
            self._cluster[(t.coin, addr, t.side)].clear()
        return {"coin": t.coin, "side": "BUY" if t.side > 0 else "SELL", "notional": total, "px": t.px,
                "address": addr or "unknown", "repeat": rep, "kind": kind, "n": n, "ts": t.ts,
                "threshold": thr}

    def prune(self, now_ms: int) -> None:
        for k in [k for k, q in self._cluster.items() if not q or now_ms - q[-1][0] > self.win_ms]:
            del self._cluster[k]
        for k in [k for k, ts in self._last_emit.items() if now_ms - ts > self.cool_ms]:
            del self._last_emit[k]
        for k in [k for k, q in self._repeat.items() if not q or now_ms - q[-1] > DAY_MS]:
            del self._repeat[k]


def whale_item(ev: dict, now_ms: int) -> IntelItem:
    body = (f"side={ev['side']} notional={int(ev['notional'])} coin={ev['coin']} px={ev['px']:g} "
            f"address={ev['address']} repeat={ev['repeat']} kind={ev['kind']} n={ev['n']}")
    title = (f"Whale {ev['side'].lower()} on {ev['coin']}: ${ev['notional'] / 1e6:.2f}M "
             f"{'cluster of ' + str(ev['n']) + ' prints' if ev['kind'] == 'cluster' else 'single print'} "
             f"@ {ev['px']:g}" + (f" (address seen {ev['repeat']}x in 24h)" if ev['repeat'] > 1 else ""))
    return IntelItem(id=item_id("whale", ev["coin"], ev["address"], ev["ts"]), ts=now_ms, source="whale",
                     title=title, body=body, coins_hint=(ev["coin"],), domain="hyperliquid",
                     published_ms=ev["ts"])


class WhaleAgent(BaseAgent):
    name = "Whale"

    async def on_start(self) -> None:
        c = self.cfg.intel.whale
        self.det = WhaleDetector(c.min_usd, c.vol_mult, c.cluster_window_s)
        self.sub = self.bus.subscribe("md.trade.*", name="whale", maxsize=8192)
        self._med: dict[str, tuple[int, float]] = {}
        self.gauges["emitted"] = 0
        self.every(60, lambda: self.det.prune(self.clock.now_ms()), "prune")

    def _median(self, coin: str, now_ms: int) -> float:
        c = self._med.get(coin)
        if c and now_ms - c[0] < 30_000:
            return c[1]
        m = 0.0
        try:
            st = self.ctx.market.states.get(coin) if hasattr(self.ctx.market, "states") else None
            if st is not None:
                m = median_1m_notional(st.flow.buckets(3600, 1))
        except Exception:
            m = 0.0
        self._med[coin] = (now_ms, m)
        return m

    def handle_batch(self, b: TradeBatch) -> list[IntelItem]:
        out = []
        now = self.clock.now_ms()
        for t in b.trades:
            if t.backfill:
                continue
            ev = self.det.on_trade(t, self._median(t.coin, now))
            if ev:
                out.append(whale_item(ev, now))
        return out

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(512, max_wait_ms=1000)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                t0 = time.perf_counter_ns()
                try:
                    msg = env.msg
                    if isinstance(msg, TradeBatch):
                        items = self.handle_batch(msg)
                    elif isinstance(msg, Trade):
                        items = self.handle_batch(TradeBatch(msg.coin, msg.recv_ms, (msg,)))
                    else:
                        items = []
                    for it in items:
                        self.publish("intel.item", it)
                        self.gauges["emitted"] += 1
                except Exception as e:
                    self.record_error(e, "whale")
                self.timed(t0)
