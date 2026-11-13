"""MarketDataAgent: Hyperliquid sockets -> MarketState + md.* topics.

Topology: hot-0 / hot-1 carry fast 5-level l2Book, bbo and trades for half the
coins each (a coin's book, bbo and trades share a socket so the broker never
sees cross-socket reordering); ``slow`` carries 1m candles, activeAssetCtx and
the 20-level book. Data-quality checks: staleness, trade-stream reconciliation
against exchange candles, trade-side agreement, per-channel latency.
"""
from __future__ import annotations

import asyncio
import json
import time
import zlib
from collections import defaultdict, deque
from typing import Any

from ..core.agent import BaseAgent
from ..core.clock import ExchTime
from ..core.models import Candle, CoinStatus, Universe
from . import hl_parse
from .capture import RawCapture
from .hl_rest import HlRest, specs_from_meta
from .market_state import MarketStore
from .ws import ConnLimiter, WsConn


def _hot_index(coin: str, n: int) -> int:
    return zlib.crc32(coin.encode()) % n


class MarketDataAgent(BaseAgent):
    name = "MarketData"
    critical = True
    start_timeout_s = 240.0

    def __init__(self, ctx):
        super().__init__(ctx)
        c = self.cfg.md
        self.c = c
        self.store: MarketStore = ctx.market
        self.rest: HlRest = ctx.services.get("hl_rest") or HlRest(c.rest_url, c.rest_weight_per_min, c.rest_burst,
                                                                 c.http_timeout_s)
        ctx.services["hl_rest"] = self.rest
        self.exch = ExchTime(self.clock, self.cfg.clock.skew_ms)
        ctx.services["exch_time"] = self.exch
        self.limiter = ConnLimiter(c.max_new_conn_per_min)
        self.hot: list[WsConn] = []
        self.slow: WsConn | None = None
        self.coins: set[str] = set()
        self.need_backfill_flag: dict[str, bool] = {}
        self.cur_candle: dict[str, Candle] = {}
        self.local_min: dict[str, dict[int, list[float]]] = defaultdict(dict)  # coin -> t_open -> [sz, n]
        self.side_check: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
        self.lat: dict[str, deque] = defaultdict(lambda: deque(maxlen=2000))
        self.counters: dict[str, int] = defaultdict(int)
        self.recon: deque = deque(maxlen=5000)   # (coin, ok)
        self.seen_tids: dict[str, deque] = defaultdict(lambda: deque(maxlen=4096))
        self.seen_tid_set: dict[str, set] = defaultdict(set)
        self.capture: RawCapture | None = None
        self.full_book_ws_ok = c.full_book_on_ws
        self.quality_rows: list[dict] = []
        self.recon_from: dict[str, int] = {}

    # ----------------------------------------------------------------- start
    async def on_start(self) -> None:
        universe, ctxs = await self.rest.meta_and_ctxs()
        self.store.specs.update(specs_from_meta(universe))
        if self.c.capture.enabled:
            from ..core.config import data_dir
            self.capture = RawCapture(data_dir(self.cfg) / "runs" / self.ctx.run_id / "capture",
                                      self.c.capture.rotate_min, self.c.capture.max_gb)
            self.ctx.services["capture"] = self.capture
        n = self.c.hot_sockets
        for i in range(n):
            ws = WsConn(f"hot-{i}", self.c.ws_url, self._make_handler(f"hot-{i}"), app_ping_s=self.c.ping_s,
                        pong_timeout_s=self.c.pong_timeout_s, sub_rate_per_s=self.c.sub_rate_per_s,
                        reconnect_base_s=self.c.reconnect_base_s, reconnect_max_s=self.c.reconnect_max_s,
                        limiter=self.limiter, on_state=self._on_ws_state)
            self.hot.append(ws)
        self.slow = WsConn("slow", self.c.ws_url, self._make_handler("slow"), app_ping_s=self.c.ping_s,
                           pong_timeout_s=self.c.pong_timeout_s, sub_rate_per_s=self.c.sub_rate_per_s,
                           reconnect_base_s=self.c.reconnect_base_s, reconnect_max_s=self.c.reconnect_max_s,
                           limiter=self.limiter, on_state=self._on_ws_state)
        self.universe_sub = self.bus.subscribe("universe", name="md.universe")
        for ws in self.hot + [self.slow]:
            self.spawn(ws.run(), ws.name)
        # wait for the first universe so the system starts with data flowing
        u = self.bus.last("universe")
        if u is None:
            env = await self.universe_sub.get()
            u = env.msg
        await self._apply_universe(u)
        self.every(1.0, self._on_second, "second")
        self.every(0.25, self._staleness, "stale")
        self.every(60.0, self._quality_minute, "quality")
        self.every(self.c.full_book_rest_poll_s, self._full_book_fallback, "fullbook")

    async def run(self) -> None:
        while True:
            env = await self.universe_sub.get()
            self.beat()
            await self._apply_universe(env.msg)

    async def on_stop(self) -> None:
        for ws in self.hot + ([self.slow] if self.slow else []):
            await ws.stop()
        if self.capture:
            self.capture.close()

    # ----------------------------------------------------------------- universe
    def _subs_for(self, coin: str) -> tuple[list[dict], list[dict]]:
        hot = [{"method": "subscribe", "subscription": {"type": "l2Book", "coin": coin, "fast": True}},
               {"method": "subscribe", "subscription": {"type": "bbo", "coin": coin}},
               {"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}]
        slow = [{"method": "subscribe", "subscription": {"type": "candle", "coin": coin, "interval": "1m"}},
                {"method": "subscribe", "subscription": {"type": "activeAssetCtx", "coin": coin}}]
        if self.full_book_ws_ok:
            slow.append({"method": "subscribe", "subscription": {"type": "l2Book", "coin": coin}})
        return hot, slow

    async def _apply_universe(self, u: Universe) -> None:
        wanted = set(u.all())
        self.store.universe = u.active()
        self.store.draining = {m.coin for m in u.members if m.state == "DRAINING"}
        add = wanted - self.coins
        remove = self.coins - wanted
        for coin in sorted(add):
            st = self.store.get(coin)
            if coin in self.store.specs:
                st.spec = self.store.specs[coin]
            hot, slow = self._subs_for(coin)
            ws = self.hot[_hot_index(coin, len(self.hot))]
            ws.subscriptions.extend(hot)
            self.slow.subscriptions.extend(slow)
            if ws.state == "LIVE":
                for s in hot:
                    await ws.send(s)
            if self.slow.state == "LIVE":
                for s in slow:
                    await self.slow.send(s)
            self.coins.add(coin)
            now = self.clock.now_ms()
            self.recon_from[coin] = now - now % 60_000 + 120_000   # first fully observed minute
            self.spawn(self._warm(coin), f"warm:{coin}")
        for coin in remove:
            hot, slow = self._subs_for(coin)
            ws = self.hot[_hot_index(coin, len(self.hot))]
            for s, conn in [(x, ws) for x in hot] + [(x, self.slow) for x in slow]:
                if s in conn.subscriptions:
                    conn.subscriptions.remove(s)
                if conn.state == "LIVE":
                    await conn.send({"method": "unsubscribe", "subscription": s["subscription"]})
            self.coins.discard(coin)
            self._set_status(coin, "REMOVED", "left universe")
        for coin in self.store.draining:
            if coin in self.coins:
                self._set_status(coin, "DRAINING", "draining")

    async def _warm(self, coin: str) -> None:
        st = self.store.get(coin)
        now = self.clock.now_ms()
        try:
            cs = await self.rest.candles(coin, "1m", now - self.c.warmup_candles * 60_000, now)
            for c in cs[:-1]:  # the last one is still open
                st.apply_candle(c)
            st.warm_candles = True
        except Exception as e:
            self.log.warning("candle warm-up failed for %s: %s", coin, e)
            st.warm_candles = True  # proceed; scanners have their own warm-up gates

    # ----------------------------------------------------------------- frames
    def _make_handler(self, src: str):
        def handler(raw: str, recv_ns: int) -> None:
            if self.capture:
                self.capture.put(src, recv_ns, raw)
            self.msgs_in += 1
            if raw.startswith("Websocket connection established"):
                return
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                self.counters["bad_json"] += 1
                return
            ch = d.get("channel")
            data = d.get("data")
            recv_ms = recv_ns // 1_000_000
            t0 = time.perf_counter_ns()
            try:
                if ch == "bbo":
                    self._on_bbo(data, recv_ms)
                elif ch == "trades":
                    self._on_trades(data, recv_ms, src)
                elif ch == "l2Book":
                    self._on_book(data, recv_ms, "full" if src == "slow" else "fast")
                elif ch == "candle":
                    self._on_candle(data)
                elif ch == "activeAssetCtx":
                    self._on_ctx(data, recv_ms)
                elif ch == "subscriptionResponse":
                    self.counters["sub_acks"] += 1
                    if src == "slow":
                        sub = (data or {}).get("subscription", {})
                        if sub.get("type") == "trades":
                            self.need_backfill_flag[sub.get("coin")] = True
                    else:
                        sub = (data or {}).get("subscription", {})
                        if sub.get("type") == "trades":
                            self.need_backfill_flag[sub.get("coin")] = True
                elif ch == "pong":
                    pass
                elif ch == "error":
                    self.counters["ws_error"] += 1
                    msg = str(data)
                    if src == "slow" and "l2Book" in msg and self.full_book_ws_ok:
                        self.full_book_ws_ok = False
                        self.log.warning("20-level book on ws refused (%s); falling back to REST polling", msg[:200])
                    else:
                        self.log.warning("ws error on %s: %s", src, msg[:300])
            except hl_parse.BadFrame as e:
                self.counters["bad_book"] += 1
                self.log.debug("bad frame: %s", e)
            except Exception as e:
                self.record_error(e, f"frame:{ch}")
            self.timed(t0)
        return handler

    def _obs_lat(self, ch: str, recv_ms: int, exch_ms: int) -> None:
        self.lat[ch].append(recv_ms - exch_ms)

    def _on_bbo(self, d: dict, recv_ms: int) -> None:
        q = hl_parse.parse_bbo(d, recv_ms)
        if q.coin not in self.coins:
            return
        self.exch.observe(q.ts)
        self._obs_lat("bbo", recv_ms, q.ts)
        st = self.store.get(q.coin)
        if st.apply_bbo(q):
            self.bus.publish(f"md.bbo.{q.coin}", q)
        else:
            self.counters["ooo"] += 1

    def _on_book(self, d: dict, recv_ms: int, depth: str) -> None:
        b = hl_parse.parse_book(d, recv_ms, depth)
        if b.coin not in self.coins:
            return
        self.exch.observe(b.ts)
        self._obs_lat(f"book_{depth}", recv_ms, b.ts)
        st = self.store.get(b.coin)
        if st.apply_book(b):
            if depth == "fast":
                self.bus.publish(f"md.book.{b.coin}", b)
        else:
            self.counters["ooo"] += 1

    def _on_trades(self, arr: list, recv_ms: int, src: str) -> None:
        if not arr:
            return
        coin = arr[0]["coin"]
        if coin not in self.coins:
            return
        backfill = self.need_backfill_flag.pop(coin, False)
        batch = hl_parse.parse_trades(arr, recv_ms, self.c.trade_side_buy_code, backfill)
        st = self.store.get(coin)
        seen, seen_set = self.seen_tids[coin], self.seen_tid_set[coin]
        fresh = []
        for t in batch.trades:
            key = (t.ts, t.tid)
            if key in seen_set:
                self.counters["dup_trade"] += 1
                continue
            if len(seen) == seen.maxlen:
                seen_set.discard(seen[0])
            seen.append(key)
            seen_set.add(key)
            if backfill and (st.last_trade_ts == 0 or t.ts <= st.last_trade_ts):
                continue   # snapshot replay on (re)subscribe: never treat old prints as live
            self.exch.observe(t.ts)
            if not backfill:
                self._obs_lat("trades", recv_ms, t.ts)
                # trade-side self-check against the top of book from an earlier block
                prior = None
                for row in reversed(st.bbo_ring.buf):
                    if row[0] < t.ts:
                        prior = row
                        break
                if prior is not None and prior[1] > 0 and prior[3] > 0:
                    pmid = (prior[1] + prior[3]) / 2
                    if t.side > 0:
                        self.side_check[coin].append(t.px >= prior[3] - 1e-12 or t.px > pmid)
                    else:
                        self.side_check[coin].append(t.px <= prior[1] + 1e-12 or t.px < pmid)
            st.apply_trade(t)
            if not backfill and t.ts >= self.recon_from.get(coin, 0):
                m = self.local_min[coin].setdefault(t.ts - t.ts % 60_000, [0.0, 0])
                m[0] += t.sz
                m[1] += 1
            fresh.append(t)
        if fresh:
            from ..core.models import TradeBatch
            self.bus.publish(f"md.trade.{coin}", TradeBatch(coin, recv_ms, tuple(fresh)))

    def _on_candle(self, d: dict) -> None:
        c = hl_parse.parse_candle(d)
        if c.coin not in self.coins or c.interval != "1m":
            return
        prev = self.cur_candle.get(c.coin)
        if prev is not None and c.t_open > prev.t_open:
            self._close_candle(prev)
        self.cur_candle[c.coin] = c

    def _close_candle(self, c: Candle) -> None:
        from dataclasses import replace
        c = replace(c, closed=True)
        st = self.store.get(c.coin)
        st.apply_candle(c)
        self.bus.publish(f"md.candle.1m.{c.coin}", c)
        loc = self.local_min[c.coin].pop(c.t_open, None)
        for t in [k for k in self.local_min[c.coin] if k < c.t_open]:
            self.local_min[c.coin].pop(t, None)
        if c.t_open >= self.recon_from.get(c.coin, 1 << 62) and c.n > 0:
            loc = loc or [0.0, 0]
            dv = abs(loc[0] - c.v) / c.v if c.v > 0 else 0.0
            dn = abs(loc[1] - c.n)
            ok = dv <= self.c.recon_tolerance and dn <= max(2, 0.01 * c.n)
            self.recon.append((c.coin, ok))
            if not ok:
                self.counters["recon_fail"] += 1
                self.bus.publish("md.gap", {"coin": c.coin, "minute": c.t_open, "dv": dv, "dn": dn})

    def _on_ctx(self, d: dict, recv_ms: int) -> None:
        coin = d.get("coin")
        if coin not in self.coins:
            return
        ctx = hl_parse.parse_ctx(coin, d.get("ctx", {}), recv_ms, "ws")
        self.store.get(coin).apply_ctx(ctx)
        self.bus.publish(f"md.ctx.{coin}", ctx)

    # ----------------------------------------------------------------- timers
    def _on_second(self) -> None:
        now = self.clock.now_ms()
        for coin in list(self.coins):
            st = self.store.get(coin)
            st.on_second(now)
            # close candles whose period ended without a new frame (grace)
            cc = self.cur_candle.get(coin)
            if cc and self.exch.now() >= cc.t_close + self.c.candle_close_grace_ms + 60_000:
                self._close_candle(cc)
                self.cur_candle.pop(coin, None)

    def _set_status(self, coin: str, state: str, reason: str = "") -> None:
        st = self.store.get(coin)
        if st.status == state:
            return
        st.status = state
        self.bus.publish(f"md.status.{coin}",
                         CoinStatus(coin, self.clock.now_ms(), state, st.book_age_ms(self.exch.now()), reason))

    def _staleness(self) -> None:
        now = self.exch.now()
        for coin in list(self.coins):
            st = self.store.get(coin)
            if st.status in ("REMOVED",):
                continue
            age = st.book_age_ms(now)
            draining = coin in self.store.draining
            if not st.warm_candles or st.mid <= 0:
                self._set_status(coin, "WARMING", "warming")
            elif age > self.c.stale_book_ms:
                self._set_status(coin, "STALE", f"book age {age} ms")
            else:
                self._set_status(coin, "DRAINING" if draining else "OK")
        n = len(self.coins) or 1
        stale = sum(1 for c in self.coins if self.store.get(c).status == "STALE")
        self.gauges["stale_frac"] = round(stale / n, 3)

    async def _full_book_fallback(self) -> None:
        now = self.exch.now()
        for coin in list(self.coins):
            st = self.store.get(coin)
            if now - st.full_book_ts > 15_000:
                try:
                    d = await self.rest.l2book(coin)
                    st.apply_book(hl_parse.parse_book(d, self.clock.now_ms(), "full"))
                except Exception as e:
                    self.log.debug("full book REST failed %s: %s", coin, e)

    def _pct(self, xs, p):
        if not xs:
            return None
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    def _quality_minute(self) -> None:
        q = {ch: {"p50": self._pct(list(v), 0.5), "p99": self._pct(list(v), 0.99), "floor": min(v) if v else None}
             for ch, v in self.lat.items()}
        side = {c: (sum(v) / len(v)) for c, v in self.side_check.items() if len(v) >= 50}
        recon = list(self.recon)
        pooled = [x for v in self.side_check.values() for x in v]
        row = {"ts": self.clock.now_ms(), "latency": q, "side_agree_min": min(side.values()) if side else None,
               "side_agree_pooled": (sum(pooled) / len(pooled)) if len(pooled) >= 100 else None,
               "side_agree": side, "recon_pass": (sum(1 for _, ok in recon if ok) / len(recon)) if recon else None,
               "counters": dict(self.counters),
               "sockets": {ws.name: {"state": ws.state, "reconnects": ws.reconnects, "msgs": ws.msgs}
                           for ws in self.hot + [self.slow]}}
        self.bus.publish("md.quality", row)

    def status(self) -> dict[str, Any]:
        side = [sum(v) / len(v) for v in self.side_check.values() if len(v) >= 50]
        recon = list(self.recon)
        return {"coins": len(self.coins),
                "sockets": {ws.name: ws.state for ws in self.hot + ([self.slow] if self.slow else [])},
                "side_agree_min": round(min(side), 3) if side else None,
                "recon_pass": round(sum(1 for _, ok in recon if ok) / len(recon), 3) if recon else None,
                **{k: v for k, v in self.counters.items()}}

    def _on_ws_state(self, name: str, state: str) -> None:
        self.bus.publish("md.ws", {"socket": name, "state": state, "ts": self.clock.now_ms()})
