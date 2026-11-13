"""ReferenceFeedAgent: Binance USD-M futures public data (the leading venue).

Routed paths: /public for bookTicker, /market for aggTrade, forceOrder,
markPrice. bookTicker is conflated to ``conflate_ms`` per symbol. All times are
LOCAL receive times (never compare exchange clocks across venues).
forceOrder pushes at most one liquidation per symbol per second: a lower bound.
"""
from __future__ import annotations

import json
import time
from typing import Any

from ..core.agent import BaseAgent
from ..core.models import RefLiquidation, Universe
from .market_state import REF
from .ws import ConnLimiter, WsConn


class ReferenceFeedAgent(BaseAgent):
    name = "ReferenceFeed"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c = self.cfg.reference
        self.store = ctx.market
        self.sym2coin: dict[str, str] = {}
        self.conns: list[WsConn] = []
        self.last_bt: dict[str, int] = {}
        self.limiter = ConnLimiter(10)
        self.counts = {"bt": 0, "agg": 0, "liq": 0}

    def symbol(self, coin: str) -> str:
        m = self.c.symbol_map
        if coin in m.keys():
            return str(m[coin]).lower()
        if coin.startswith("k") and coin[1:].isupper():
            return f"1000{coin[1:]}{self.c.default_suffix}".lower()
        return f"{coin}{self.c.default_suffix}".lower()

    async def on_start(self) -> None:
        if not self.c.enabled:
            self.gauges["state"] = "disabled"
            return
        self.usub = self.bus.subscribe("universe", name="ref.universe")
        u = self.bus.last("universe")
        if u:
            self._connect(u)

    async def run(self) -> None:
        if not self.c.enabled:
            return
        while True:
            env = await self.usub.get()
            self.beat()
            self._connect(env.msg)

    def _connect(self, u: Universe) -> None:
        coins = u.all()
        new = {self.symbol(c): c for c in coins}
        if set(new) == set(self.sym2coin):
            return
        self.sym2coin = new
        for ws in self.conns:
            self.spawn(ws.stop(), "stop")
        syms = list(new)
        pub = "/".join(f"{s}@bookTicker" for s in syms)
        mkt = "/".join([f"{s}@aggTrade" for s in syms] + [f"{s}@forceOrder" for s in syms])
        base = self.c.ws_base
        self.conns = [
            WsConn("bn-public", f"{base}/public/stream?streams={pub}", self._on_msg, app_ping_s=None, lib_ping=True,
                   limiter=self.limiter, max_life_s=23 * 3600),
            WsConn("bn-market", f"{base}/market/stream?streams={mkt}", self._on_msg, app_ping_s=None, lib_ping=True,
                   limiter=self.limiter, max_life_s=23 * 3600),
        ]
        for ws in self.conns:
            self.spawn(ws.run(), ws.name)

    def _on_msg(self, raw: str, recv_ns: int) -> None:
        self.msgs_in += 1
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            return
        stream = d.get("stream", "")
        data = d.get("data") or {}
        recv_ms = recv_ns // 1_000_000
        sym = stream.split("@", 1)[0]
        coin = self.sym2coin.get(sym)
        if coin is None:
            return
        st = self.store.states.get(coin)
        if st is None:
            return
        if stream.endswith("@bookTicker"):
            if recv_ms - self.last_bt.get(sym, 0) < self.c.conflate_ms:
                # keep the latest values but do not mark dirty more often than conflate_ms
                st.ref_bid, st.ref_ask, st.ref_ts = float(data["b"]), float(data["a"]), recv_ms
                return
            self.last_bt[sym] = recv_ms
            st.apply_ref_bbo(recv_ms, float(data["b"]), float(data["a"]))
            self.counts["bt"] += 1
        elif "@aggTrade" in stream:
            px, q = float(data["p"]), float(data["q"])
            side = -1 if data.get("m") else 1
            st.ref_trades.append((recv_ms, px, px * q, side))
            st.dirty |= REF
            self.counts["agg"] += 1
        elif "@forceOrder" in stream:
            o = data.get("o", {})
            px = float(o.get("ap") or o.get("p") or 0)
            q = float(o.get("z") or o.get("q") or 0)
            side = 1 if o.get("S") == "BUY" else -1
            liq = RefLiquidation(coin, recv_ms, side, px, q, px * q)
            st.ref_liqs.append(liq)
            st.dirty |= REF
            self.counts["liq"] += 1
            self.publish(f"ref.liq.{coin}", liq)

    async def on_stop(self) -> None:
        for ws in self.conns:
            await ws.stop()

    def status(self) -> dict[str, Any]:
        return {"conns": {w.name: w.state for w in self.conns}, **self.counts}
