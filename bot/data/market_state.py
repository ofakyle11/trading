"""Per-coin market state. MarketDataAgent is the single writer; every other
agent reads it synchronously. Shared features (volatility, signed flow, bars,
spread medians) are computed here once per coin instead of once per scanner.
"""
from __future__ import annotations

import math
from typing import Any

from ..core.models import AssetCtx, Bbo, BookSnapshot, Candle, FundingInfo, Level, Trade
from .indicators import (BarBuilder, EWMean, EWZero, Ring, RollingQuantile, TimeBucketSum, clip)
from .spec import AssetSpec, default_spec

# dirty bits
BOOK, BBO, TRADE, SEC, CANDLE, CTX, REF, BAR = 1, 2, 4, 8, 16, 32, 64, 128

BAR_INTERVALS_MS = (1000, 5000, 15000, 60000)


class MarketState:
    def __init__(self, coin: str, spec: AssetSpec | None = None, cfg_state: Any = None):
        self.coin = coin
        self.spec = spec or default_spec(coin)
        cs = cfg_state
        g = (lambda k, d: getattr(cs, k, d)) if cs is not None else (lambda k, d: d)
        # top of book (bbo overlay on the fast book)
        self.bid = self.ask = 0.0
        self.bid_sz = self.ask_sz = 0.0
        self.bids: tuple[Level, ...] = ()
        self.asks: tuple[Level, ...] = ()
        self.full_bids: tuple[Level, ...] = ()
        self.full_asks: tuple[Level, ...] = ()
        self.book_ts = 0          # exchange ts of the fast book snapshot
        self.full_book_ts = 0
        self.bbo_ts = 0
        self.last_recv_ms = 0     # any hot-channel message
        self.last_trade_ts = 0
        self.status = "WARMING"
        self.dirty = 0
        self.version = 0
        self.warm_candles = False
        # rings
        self.trades = Ring(g("trade_ring", 8192))
        self.bbo_ring = Ring(g("bbo_ring", 4096))          # (ts, bid, bsz, ask, asz)
        self.mid_1s = Ring(g("mid_1s", 3600))              # (ts, mid)
        self.candles = Ring(g("candles_1m", 720))          # Candle (exchange 1m, closed)
        self.ctx_ring = Ring(g("ctx_ring", 720))           # (ts, mark, oracle, funding, oi)
        self.ctx: AssetCtx | None = None
        self.funding: FundingInfo | None = None
        # bars from our own data
        self.bars: dict[int, Ring] = {ms: Ring(g("sec_bars", 900) if ms == 1000 else 720)
                                      for ms in BAR_INTERVALS_MS}
        self._bb = {ms: BarBuilder(ms, self._bar_closer(ms)) for ms in BAR_INTERVALS_MS}
        self.new_bars: set[int] = set()
        # flow: fields = signed notional, abs notional, count, max print notional
        self.flow = TimeBucketSum(3600, fields=4)
        # volatility of 1 s log mid returns (bps)
        self.vol_fast = EWZero(300.0)
        self.vol_long = EWZero(1800.0)
        self.spread_q = RollingQuantile(600)               # 10 min of 1 s samples
        self.spread_1h = RollingQuantile(3600)
        self.depth_q = RollingQuantile(3600)
        self.vol_baseline = {w: EWMean(1800.0) for w in (5, 15, 60)}
        self._flow_cache: dict[int, tuple[int, float]] = {}
        self._last_sec_mid = 0.0
        # reference venue (Binance)
        self.ref_bid = self.ref_ask = 0.0
        self.ref_ts = 0              # local receive ms
        self.ref_mid_ring = Ring(g("ref_ring", 4096))     # (recv_ms, mid)
        self.ref_trades = Ring(2048)                      # (recv_ms, px, notional, side)
        self.ref_liqs = Ring(512)                         # RefLiquidation
        # context board written by scanners: key -> (ts, value)
        self.board: dict[str, tuple[int, Any]] = {}
        # shared indicator registry
        self.ind: dict[str, Any] = {}

    # ------------------------------------------------------------- derived
    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2.0
        return 0.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return (self.ask - self.bid) / m * 1e4 if m > 0 else float("inf")

    @property
    def half_spread_bps(self) -> float:
        return self.spread_bps / 2.0

    @property
    def microprice(self) -> float:
        t = self.bid_sz + self.ask_sz
        return (self.ask * self.bid_sz + self.bid * self.ask_sz) / t if t > 0 else self.mid

    @property
    def tick(self) -> float:
        return self.spec.tick(self.mid) if self.mid > 0 else 0.0

    @property
    def tick_bps(self) -> float:
        m = self.mid
        return self.spec.tick(m) / m * 1e4 if m > 0 else float("inf")

    @property
    def spread_med(self) -> float:
        return self.spread_q.median() if len(self.spread_q) else self.spread_bps

    @property
    def sig1(self) -> float:
        """EW std of 1 s mid log returns in bps, floored."""
        return max(self.vol_fast.rms, 0.3, self.tick_bps / 2.0 if self.mid > 0 else 0.3)

    @property
    def sig1_long(self) -> float:
        return max(self.vol_long.rms, 0.3)

    def sig(self, h_s: float) -> float:
        return self.sig1 * math.sqrt(max(h_s, 0.0))

    def sig_long(self, h_s: float) -> float:
        return self.sig1_long * math.sqrt(max(h_s, 0.0))

    @property
    def sigma_1m_bps(self) -> float:
        return self.sig(60)

    @property
    def ref_mid(self) -> float:
        return (self.ref_bid + self.ref_ask) / 2.0 if self.ref_bid > 0 and self.ref_ask > 0 else 0.0

    def ref_age_ms(self, now_ms: int) -> int:
        return now_ms - self.ref_ts if self.ref_ts else 10**9

    def book_age_ms(self, now_ms: int) -> int:
        last = max(self.book_ts, self.bbo_ts)
        return now_ms - last if last else 10**9

    # ------------------------------------------------------------- queries
    def mid_at(self, ts: int) -> float:
        """Mid at or just before ts from the 1 s ring (0 if unknown)."""
        best = 0.0
        for t, m in reversed(self.mid_1s.buf):
            if t <= ts:
                return m
            best = m
        return best

    def ret_bps(self, w_s: float, now_ms: int | None = None) -> float:
        if not self.mid_1s.buf:
            return 0.0
        now_ts, now_mid = self.mid_1s.buf[-1]
        if now_ms is not None and self.mid > 0:
            now_mid = self.mid
        past = self.mid_at(now_ts - int(w_s * 1000))
        if past <= 0 or now_mid <= 0:
            return 0.0
        return math.log(now_mid / past) * 1e4

    def ref_ret_bps(self, w_s: float, now_ms: int) -> float:
        if not self.ref_mid_ring.buf or self.ref_mid <= 0:
            return 0.0
        cut = now_ms - int(w_s * 1000)
        past = 0.0
        for t, m in reversed(self.ref_mid_ring.buf):
            past = m
            if t <= cut:
                break
        return math.log(self.ref_mid / past) * 1e4 if past > 0 else 0.0

    def flow_sums(self, w_s: float) -> tuple[float, float, float, float]:
        """(signed notional, abs notional, trade count, max print) over w seconds."""
        return (self.flow.sum(w_s, 0), self.flow.sum(w_s, 1), self.flow.sum(w_s, 2),
                max(self.flow.buckets(w_s, 3) or [0.0]))

    def tfi(self, w_s: float) -> float:
        sv, v, _, _ = self.flow_sums(w_s)
        return sv / v if v > 0 else 0.0

    def flow_scale(self, w_s: int, now_ms: int) -> float:
        """Robust scale (1.4826 * MAD, mean forced to 0) of non-overlapping
        w-second signed-flow sums over the last hour; cached for 30 s."""
        c = self._flow_cache.get(w_s)
        if c and now_ms - c[0] < 30_000:
            return c[1]
        b = self.flow.buckets(3600, 0)
        sums = [sum(b[i:i + w_s]) for i in range(0, len(b) - w_s + 1, w_s)]
        if len(sums) < 10:
            scale = 0.0
        else:
            devs = sorted(abs(s) for s in sums)
            mad = devs[len(devs) // 2]
            floor = 0.2 * (sum(devs) / len(devs))
            scale = 1.4826 * max(mad, floor)
        self._flow_cache[w_s] = (now_ms, scale)
        return scale

    def z_sv(self, w_s: int, now_ms: int) -> float:
        sc = self.flow_scale(w_s, now_ms)
        if sc <= 0:
            return 0.0
        return self.flow.sum(w_s, 0) / sc

    def vol_ratio(self, w_s: int) -> float:
        base = self.vol_baseline.get(w_s)
        v = self.flow.sum(w_s, 1)
        if base is None or not base.ready or base.m <= 0:
            return 1.0
        return v / base.m

    def depth_usd(self, side: int, within_bps: float, full: bool = False) -> float:
        m = self.mid
        if m <= 0:
            return 0.0
        lv = (self.full_bids if full else self.bids) if side > 0 else (self.full_asks if full else self.asks)
        tot = 0.0
        for L in lv:
            if abs(L.px - m) / m * 1e4 > within_bps:
                break
            tot += L.px * L.sz
        return tot

    def board_get(self, key: str, now_ms: int, max_age_ms: int = 15_000, default: Any = None) -> Any:
        v = self.board.get(key)
        if v is None or now_ms - v[0] > max_age_ms:
            return default
        return v[1]

    # ------------------------------------------------------------- writers
    def _bar_closer(self, ms: int):
        def close(bar: tuple) -> None:
            self.bars[ms].append(bar)
            self.new_bars.add(ms)
            self.dirty |= BAR
        return close

    def apply_book(self, b: BookSnapshot) -> bool:
        if b.depth == "full":
            if b.ts < self.full_book_ts:
                return False
            self.full_bids, self.full_asks, self.full_book_ts = b.bids, b.asks, b.ts
            if not self.bids or b.ts > self.book_ts + 1000:
                # no fast book yet: use the full one for the top as well
                self.bids, self.asks = b.bids[:5], b.asks[:5]
                self.book_ts = b.ts
                self._top_from_book()
            return True
        if b.ts < self.book_ts:
            return False
        self.bids, self.asks, self.book_ts = b.bids, b.asks, b.ts
        if b.ts >= self.bbo_ts:
            self._top_from_book()
        self.last_recv_ms = max(self.last_recv_ms, b.recv_ms)
        self.dirty |= BOOK
        self.version += 1
        return True

    def _top_from_book(self) -> None:
        if self.bids and self.asks:
            self.bid, self.bid_sz = self.bids[0].px, self.bids[0].sz
            self.ask, self.ask_sz = self.asks[0].px, self.asks[0].sz

    def apply_bbo(self, q: Bbo) -> bool:
        if q.ts < self.bbo_ts:
            return False
        self.bbo_ts = q.ts
        self.last_recv_ms = max(self.last_recv_ms, q.recv_ms)
        if q.bid_px > 0 and q.ask_px > 0 and q.bid_px < q.ask_px:
            self.bid, self.bid_sz, self.ask, self.ask_sz = q.bid_px, q.bid_sz, q.ask_px, q.ask_sz
            # overlay on the fast book: trim levels beyond the new best
            if self.bids:
                n0 = next((L.n for L in self.bids if L.px == q.bid_px), 0)
                bl = [L for L in self.bids if L.px < q.bid_px]
                self.bids = (Level(q.bid_px, q.bid_sz, n0),) + tuple(bl[:4])
            if self.asks:
                n0 = next((L.n for L in self.asks if L.px == q.ask_px), 0)
                al = [L for L in self.asks if L.px > q.ask_px]
                self.asks = (Level(q.ask_px, q.ask_sz, n0),) + tuple(al[:4])
        self.bbo_ring.append((q.ts, q.bid_px, q.bid_sz, q.ask_px, q.ask_sz))
        m = self.mid
        if m > 0:
            for bb in self._bb.values():
                bb.mid(q.ts, m)
        self.dirty |= BBO
        self.version += 1
        return True

    def apply_trade(self, t: Trade) -> None:
        self.trades.append(t)
        notional = t.px * t.sz
        self.flow.add(t.ts, t.side * notional, notional, 1.0, 0.0)
        cur = self.flow.vals[-1]
        if notional > cur[3]:
            cur[3] = notional
        for bb in self._bb.values():
            bb.trade(t.ts, t.px, notional, t.side)
        if t.ts > self.last_trade_ts:
            self.last_trade_ts = t.ts
        self.last_recv_ms = max(self.last_recv_ms, t.recv_ms)
        self.dirty |= TRADE

    def apply_candle(self, c: Candle) -> None:
        if self.candles.buf and self.candles.buf[-1].t_open >= c.t_open:
            if self.candles.buf[-1].t_open == c.t_open:
                self.candles.buf[-1] = c
            return
        self.candles.append(c)
        self.dirty |= CANDLE

    def apply_ctx(self, c: AssetCtx) -> None:
        self.ctx = c
        self.ctx_ring.append((c.ts, c.mark_px, c.oracle_px, c.funding_hr, c.open_interest))
        self.dirty |= CTX

    def apply_ref_bbo(self, recv_ms: int, bid: float, ask: float) -> None:
        self.ref_bid, self.ref_ask, self.ref_ts = bid, ask, recv_ms
        if bid > 0 and ask > 0:
            self.ref_mid_ring.append((recv_ms, (bid + ask) / 2.0))
        self.dirty |= REF

    def on_second(self, now_ms: int) -> None:
        """1 Hz housekeeping (driven by MarketDataAgent)."""
        m = self.mid
        if m <= 0:
            return
        ts = now_ms - now_ms % 1000
        if self._last_sec_mid > 0:
            r = math.log(m / self._last_sec_mid) * 1e4
            self.vol_fast.add(r, ts)
            self.vol_long.add(r, ts)
        self._last_sec_mid = m
        self.mid_1s.append((ts, m))
        sp = self.spread_bps
        if math.isfinite(sp):
            self.spread_q.add(sp)
            self.spread_1h.add(sp)
        d = min(self.depth_usd(1, 10), self.depth_usd(-1, 10))
        if d > 0:
            self.depth_q.add(d)
        self.flow.advance(now_ms)
        for w, base in self.vol_baseline.items():
            if ts % (w * 1000) == 0:
                base.add(self.flow.sum(w, 1), ts)
        for bb in self._bb.values():
            bb.tick(now_ms)
        self.dirty |= SEC

    # ------------------------------------------------------------- oi helpers
    def oi_change(self, window_s: float, now_ms: int) -> float:
        """Fractional change in open interest over the window (0 if unknown)."""
        if not self.ctx_ring.buf:
            return 0.0
        last = self.ctx_ring.buf[-1]
        cut = now_ms - int(window_s * 1000)
        past = None
        for row in reversed(self.ctx_ring.buf):
            past = row
            if row[0] <= cut:
                break
        if past is None or past[4] <= 0 or past is last:
            return 0.0
        return last[4] / past[4] - 1.0


class MarketStore:
    def __init__(self, cfg_state: Any = None):
        self.cfg_state = cfg_state
        self.states: dict[str, MarketState] = {}
        self.specs: dict[str, AssetSpec] = {}
        self.universe: list[str] = []       # ACTIVE members
        self.draining: set[str] = set()

    def get(self, coin: str) -> MarketState:
        st = self.states.get(coin)
        if st is None:
            st = MarketState(coin, self.specs.get(coin), self.cfg_state)
            self.states[coin] = st
        return st

    def __contains__(self, coin: str) -> bool:
        return coin in self.states

    def coins(self) -> list[str]:
        return list(self.states.keys())

    def tradable(self, coin: str) -> bool:
        st = self.states.get(coin)
        return bool(st) and coin in self.universe and coin not in self.draining and st.status == "OK"

    def sigma_median(self) -> float:
        vals = sorted(self.states[c].sigma_1m_bps for c in self.universe if c in self.states)
        return vals[len(vals) // 2] if vals else 5.0
