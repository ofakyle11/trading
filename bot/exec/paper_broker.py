"""Paper broker: simulated Hyperliquid matching against live public data.

Principle: when in doubt the simulator makes our fills WORSE, never better.

Time: an order sent at local time t goes live at t + L (L ~ lognormal, median
400 ms, cap 1.5 s). Market events carry exchange timestamps; an event is fill
evidence only if its exchange ts is strictly after the order's live time (and,
after a cancel, not after cancel-effective time). Because we observe exchange
events ~300 ms after they happen, this is conservative.

Passive fill rules (resting buy at P; sells mirror):
 1. queue_ahead at activation = displayed size at P (join the back). Inside the
    spread: 0 but un-anchored; re-anchored to the first post-live snapshot's
    size at P. No anchor within anchor_timeout -> cancel (DATA_STALE).
 2. queue advances only by sell-aggressor prints at P after live.
 3. unexplained size decreases come from behind us: queue = min(queue, shown).
 4. fill once cumulative sell volume at P exceeds queue_ahead (partial fills).
 5. trade-through: a sell print >= through_ticks below P fills us at P (capped).
 6. book cross without prints (ask >= 1 tick below P): fill up to displayed
    size, reason BOOK_CROSS. A lock (ask == P) never fills.
 7. touching without a trade never fills.
Pessimistic twin (stricter: 2x queue, 2-tick through, +400 ms, no BOOK_CROSS)
runs on every passive order; each real fill carries ``pess_confirmed``.
"""
from __future__ import annotations

import heapq
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.agent import BaseAgent
from ..core.bus import Mode, Overflow
from ..core.ids import ids
from ..core.models import (AccountState, Bbo, BookSnapshot, ControlMsg, Fill, FillMarkout, OrderRequest,
                           OrderUpdate, TradeBatch)
from ..data.market_state import MarketStore
from ..data.spec import AssetSpec
from .ledger import Ledger

EPS = 1e-9


@dataclass
class SimOrder:
    req: OrderRequest
    spec: AssetSpec
    send_ms: int
    live_ms: int
    status: str = "PENDING"         # PENDING|LIVE|CANCEL_PENDING|DONE
    qty: float = 0.0
    filled: float = 0.0
    cost: float = 0.0               # sum px*qty of fills
    fees: float = 0.0
    queue_ahead: float = 0.0
    anchored: bool = False
    cancel_eff_ms: int | None = None
    cancel_reason: str = ""
    # pessimistic twin
    tw_live_ms: int = 0
    tw_queue: float = 0.0
    tw_anchored: bool = False
    tw_filled: float = 0.0
    opt_touched: bool = False
    ref_mid_at_place: float = 0.0
    mid_at_place: float = 0.0
    queue_at_place: float = 0.0

    @property
    def remaining(self) -> float:
        return max(0.0, self.qty - self.filled)

    @property
    def side(self) -> int:
        return self.req.side

    @property
    def px(self) -> float:
        return self.req.price or 0.0


class LatencyModel:
    def __init__(self, median_ms: float, sigma: float, cap_ms: float, seed: int):
        self.mu = math.log(median_ms)
        self.sigma = sigma
        self.cap = cap_ms
        self.rng = random.Random(seed)

    def draw(self) -> int:
        return int(min(self.cap, max(50.0, self.rng.lognormvariate(self.mu, self.sigma))))


class PaperExchange:
    """Synchronous matching core (unit-testable without asyncio)."""

    def __init__(self, cfg, store: MarketStore, publish: Callable[[str, Any], None], now_fn: Callable[[], int]):
        self.cfg = cfg
        b = cfg.broker
        self.b = b
        self.store = store
        self.publish = publish
        self.now = now_fn
        self.maker_fee = cfg.fees.maker_bps / 1e4
        self.taker_fee = cfg.fees.taker_bps / 1e4
        self.lat = LatencyModel(b.latency.median_ms, b.latency.sigma, b.latency.cap_ms, b.latency.seed)
        self.grace = b.latency.late_event_grace_ms
        self.ledger = Ledger(cfg.account.initial_capital_usd)
        self.orders: dict[str, SimOrder] = {}
        self.by_coin: dict[str, dict[str, SimOrder]] = defaultdict(dict)
        self.pending: list[tuple[int, int, str]] = []   # (live_ms, seq, cloid)
        self._seq = 0
        self.done_ids: deque[str] = deque(maxlen=50_000)
        self.done_set: set[str] = set()
        self.markouts: list[tuple[int, int, str, Fill, float, float]] = []   # heap of due checks
        self.unfilled_marks: list = []
        self.order_stamps: deque[int] = deque()
        self.hwm_ts: dict[str, int] = {}
        self.last_funding_hour: int | None = None
        self.stats = defaultdict(int)
        self.address_actions = 0
        self.invariant_violations: list[str] = []
        self.max_lev = cfg.account.max_total_leverage

    # ------------------------------------------------------------ helpers
    def marks(self) -> dict[str, float]:
        out = {}
        now = self.now()
        for c, p in self.ledger.positions.items():
            if not p.szi:
                continue
            st = self.store.states.get(c)
            m = 0.0
            if st:
                if st.ctx and now - st.ctx.ts < 5000 and st.ctx.mark_px > 0:
                    m = st.ctx.mark_px
                elif st.mid > 0:
                    m = st.mid
            out[c] = m or p.avg_px
        return out

    def equity_liq(self) -> float:
        eq = self.ledger.cash
        for c, p in self.ledger.positions.items():
            if not p.szi:
                continue
            st = self.store.states.get(c)
            exit_px = (st.bid if p.szi > 0 else st.ask) if st and st.bid > 0 else p.avg_px
            eq += p.szi * (exit_px - p.avg_px) - abs(p.szi) * exit_px * self.taker_fee
        return eq

    def account(self) -> AccountState:
        marks = self.marks()
        eq = self.ledger.equity(marks)
        gross = self.ledger.gross(marks)
        mm = 0.0
        for c, p in self.ledger.positions.items():
            if p.szi:
                spec = self.store.specs.get(c) or self.store.get(c).spec
                mm += abs(p.szi) * marks.get(c, p.avg_px) * spec.mm_frac
        return AccountState(
            ts=self.now(), cash=self.ledger.cash, equity_mark=eq, equity_liq=self.equity_liq(), gross_notional=gross,
            net_notional=self.ledger.net(marks), leverage=gross / eq if eq > 0 else float("inf"), maint_margin=mm,
            open_orders=sum(1 for o in self.orders.values() if o.status != "DONE"),
            open_positions=len(self.ledger.open_coins()), realized_pnl=self.ledger.realized,
            fees_usd=self.ledger.fees, funding_usd=self.ledger.funding,
            positions={c: p.szi for c, p in self.ledger.positions.items() if p.szi})

    def snapshot(self) -> dict:
        return {"positions": {c: (p.szi, p.avg_px) for c, p in self.ledger.positions.items() if p.szi},
                "orders": {k: (o.req.coin, o.side, o.remaining, o.px, o.req.role, o.status)
                           for k, o in self.orders.items() if o.status != "DONE"}}

    def _update(self, o: SimOrder, status: str, ts: int, reject: str | None = None, cancel: str | None = None) -> None:
        avg = o.cost / o.filled if o.filled > 0 else 0.0
        self.publish("order.update", OrderUpdate(o.req.cloid, o.req.coin, status, o.filled, o.remaining, avg, ts,
                                                 reject, cancel, o.req.role))

    def _finish(self, o: SimOrder) -> None:
        o.status = "DONE"
        self.by_coin[o.req.coin].pop(o.req.cloid, None)
        self.done_ids.append(o.req.cloid)
        self.done_set.add(o.req.cloid)
        if len(self.done_set) > self.done_ids.maxlen:
            self.done_set = set(self.done_ids)
        self.orders.pop(o.req.cloid, None)

    # ------------------------------------------------------------ intake
    def submit(self, r: OrderRequest) -> None:
        now = self.now()
        self.address_actions += 1
        if r.action == "CANCEL":
            o = self.orders.get(r.target_cloid or r.cloid)
            if o is None or o.status == "DONE" or o.cancel_eff_ms is not None:
                return
            o.cancel_eff_ms = now + self.lat.draw()
            o.cancel_reason = "REQUESTED"
            if o.status == "LIVE":
                o.status = "CANCEL_PENDING"
            return
        if r.cloid in self.orders or r.cloid in self.done_set:
            self.stats["dup_cloid"] += 1
            return
        st = self.store.states.get(r.coin)
        spec = (st.spec if st else None) or self.store.specs.get(r.coin)
        if spec is None:
            self.publish("order.update", OrderUpdate(r.cloid, r.coin, "REJECTED", 0, r.qty, 0, now, "UNKNOWN_COIN", None, r.role))
            return
        lat = self.lat.draw()
        o = SimOrder(r, spec, now, now + lat, qty=r.qty)
        o.tw_live_ms = o.live_ms + int(self.b.pessimistic.extra_latency_ms)
        if st:
            o.mid_at_place = st.mid
            o.ref_mid_at_place = st.ref_mid
        self.orders[r.cloid] = o
        self._seq += 1
        heapq.heappush(self.pending, (o.live_ms, self._seq, r.cloid))
        self.stats["submitted"] += 1

    # ------------------------------------------------------------ activation
    def tick(self) -> None:
        """Called frequently: activate due orders, finalize cancels, markouts, funding."""
        now = self.now()
        while self.pending and self.pending[0][0] <= now:
            _, _, cid = heapq.heappop(self.pending)
            o = self.orders.get(cid)
            if o and o.status == "PENDING":
                self._activate(o)
        for o in list(self.orders.values()):
            if o.status == "DONE":
                continue
            if o.cancel_eff_ms is not None:
                if o.status == "PENDING":
                    continue
                hwm = self.hwm_ts.get(o.req.coin, 0)
                if now >= o.cancel_eff_ms + self.grace and (hwm >= o.cancel_eff_ms or now >= o.cancel_eff_ms + 3000):
                    self._update(o, "CANCELED", now, cancel=o.cancel_reason)
                    self._unfilled_markout(o)
                    self._finish(o)
            elif o.status == "LIVE" and not o.anchored and now - o.live_ms > self.b.passive.anchor_timeout_ms:
                o.cancel_eff_ms = now
                o.cancel_reason = "DATA_STALE"
        self._markouts(now)
        self._funding(now)

    def _reject(self, o: SimOrder, reason: str) -> None:
        self.stats[f"reject_{reason}"] += 1
        self._update(o, "REJECTED", self.now(), reject=reason)
        self._finish(o)

    def _activate(self, o: SimOrder) -> None:
        r = o.req
        st = self.store.states.get(r.coin)
        now = self.now()
        if o.cancel_eff_ms is not None and o.cancel_eff_ms <= o.live_ms:
            self._update(o, "CANCELED", now, cancel=o.cancel_reason)
            self._finish(o)
            return
        if st is None or st.mid <= 0 or st.status not in ("OK", "DRAINING"):
            return self._reject(o, "DATA_STALE")
        if st.status == "DRAINING" or r.coin not in self.store.universe:
            if not r.reduce_only:
                return self._reject(o, "COIN_NOT_TRADABLE")
        # rate limit
        self.order_stamps.append(now)
        while self.order_stamps and now - self.order_stamps[0] > 1000:
            self.order_stamps.popleft()
        if len(self.order_stamps) > self.b.limits.max_orders_per_s and r.role not in ("STOP", "FLATTEN"):
            return self._reject(o, "RATE_LIMIT")
        spec = o.spec
        pos = self.ledger.pos(r.coin).szi
        # reduce-only clip
        if r.reduce_only:
            if pos == 0 or (pos > 0) == (r.side > 0):
                return self._reject(o, "REDUCE_ONLY_WOULD_INCREASE")
            o.qty = min(o.qty, abs(pos))
        q = spec.round_sz(o.qty)
        if q <= 0:
            return self._reject(o, "LOT")
        o.qty = q
        full_close = r.reduce_only and abs(abs(pos) - q) < spec.lot / 2
        px_ref = r.price if r.price else st.mid
        if q * px_ref < self.b.limits.min_notional_usd and not full_close:
            return self._reject(o, "MIN_NOTIONAL")
        if r.price is not None:
            if not spec.valid_px(r.price):
                return self._reject(o, "TICK")
            if abs(r.price / st.mid - 1) > self.b.limits.price_band_frac:
                return self._reject(o, "PRICE_BAND")
        if not r.reduce_only:
            acct_marks = self.marks()
            eq = self.ledger.equity(acct_marks)
            gross_after = self.ledger.gross(acct_marks) + q * px_ref
            if eq <= 0 or gross_after / eq > self.max_lev + 1e-9:
                return self._reject(o, "INSUFFICIENT_MARGIN")
            if sum(1 for x in self.by_coin[r.coin].values()) >= self.b.limits.max_open_orders_per_coin:
                return self._reject(o, "MAX_OPEN_ORDERS")
        if r.tif == "ALO":
            crosses = (r.side > 0 and r.price >= st.ask - EPS) or (r.side < 0 and r.price <= st.bid + EPS)
            if crosses:
                return self._reject(o, "BadAloPx")
            o.status = "LIVE" if o.cancel_eff_ms is None else "CANCEL_PENDING"
            self.by_coin[r.coin][r.cloid] = o
            self._anchor_initial(o, st)
            self._update(o, "ACK", now)
            self.stats["acked"] += 1
        elif r.tif == "IOC":
            self.by_coin[r.coin][r.cloid] = o
            self._taker(o, st)
        else:
            return self._reject(o, "UNSUPPORTED_TIF")

    def _level_size(self, st, side: int, px: float) -> float | None:
        """Displayed size at px on our side of the book; None if beyond visible depth."""
        levels = st.bids if side > 0 else st.asks
        full = st.full_bids if side > 0 else st.full_asks
        for lv_set in (levels, full):
            if not lv_set:
                continue
            for L in lv_set:
                if abs(L.px - px) < EPS * max(1.0, px):
                    return L.sz
            last = lv_set[-1].px
            beyond = px < last if side > 0 else px > last
            if not beyond:
                # inside visible range but no level at px
                best = lv_set[0].px
                inside_spread = px > best if side > 0 else px < best
                return None if inside_spread else 0.0
        return None

    def _anchor_initial(self, o: SimOrder, st) -> None:
        best = st.bid if o.side > 0 else st.ask
        inside = (o.px > best + EPS) if o.side > 0 else (o.px < best - EPS)
        if inside:
            o.queue_ahead, o.anchored = 0.0, False
        else:
            s = self._level_size(st, o.side, o.px)
            if s is None:
                o.queue_ahead, o.anchored = float("inf"), True   # beyond visible depth: only trade-through fills
            else:
                o.queue_ahead, o.anchored = s, True
        o.queue_at_place = o.queue_ahead
        pm = self.b.pessimistic.queue_mult
        o.tw_queue = o.queue_ahead * pm if math.isfinite(o.queue_ahead) else float("inf")
        o.tw_anchored = o.anchored

    # ------------------------------------------------------------ taker
    def _taker(self, o: SimOrder, st) -> None:
        r = o.req
        tb = self.b.taker
        levels = st.asks if r.side > 0 else st.bids
        full = st.full_asks if r.side > 0 else st.full_bids
        book = list(levels)
        if full:
            last = book[-1].px if book else None
            for L in full:
                if last is None or (r.side > 0 and L.px > last + EPS) or (r.side < 0 and L.px < last - EPS):
                    book.append(L)
        if not book:
            self._update(o, "CANCELED", self.now(), cancel="IOC_NO_LIQUIDITY")
            return self._finish(o)
        touch = book[0].px
        max_slip = r.max_slippage_bps if r.max_slippage_bps is not None else tb.default_max_slippage_bps
        limit = touch * (1 + r.side * max_slip / 1e4)
        if r.price is not None:
            limit = min(limit, r.price) if r.side > 0 else max(limit, r.price)
        tick = o.spec.tick(touch)
        extra = tb.extra_ticks
        # one more adverse tick when the spread widened within the last second
        recent = [row for row in st.bbo_ring.buf if row[0] >= st.bbo_ts - 1000] if st.bbo_ring.buf else []
        if recent:
            min_sp = min(row[3] - row[1] for row in recent if row[1] > 0 and row[3] > 0) if any(
                row[1] > 0 and row[3] > 0 for row in recent) else 0
            if st.ask - st.bid > min_sp + EPS:
                extra += tb.widen_extra_ticks
        need = o.qty
        cost = got = 0.0
        for L in book:
            if (r.side > 0 and L.px > limit + EPS) or (r.side < 0 and L.px < limit - EPS):
                break
            avail = L.sz * tb.depth_haircut
            take = min(avail, need - got)
            if take <= 0:
                continue
            cost += take * L.px
            got += take
            if got >= need - EPS:
                break
        got = o.spec.round_sz(got)
        if got <= 0:
            self._update(o, "CANCELED", self.now(), cancel="IOC_NO_LIQUIDITY")
            return self._finish(o)
        vwap = cost / max(got, EPS)
        px = vwap + r.side * extra * tick
        self._fill(o, got, px, "TAKER", "TAKER_WALK", self.now(), None)
        if o.remaining > EPS:
            self._update(o, "CANCELED", self.now(), cancel="IOC_REMAINDER")
        self._finish(o)

    # ------------------------------------------------------------ fills
    def _fill(self, o: SimOrder, qty: float, px: float, liq: str, reason: str, ts: int, pess: bool | None) -> None:
        qty = min(qty, o.remaining)
        r = o.req
        if r.reduce_only:
            # a resting reduce-only order must never increase or flip the position
            pos = self.ledger.pos(r.coin).szi
            if pos == 0 or (pos > 0) == (r.side > 0):
                qty = 0.0
                if o.status != "DONE":
                    o.cancel_eff_ms = o.cancel_eff_ms or self.now()
                    o.cancel_reason = o.cancel_reason or "REDUCE_ONLY_FLAT"
            else:
                qty = min(qty, abs(pos))
        if qty <= EPS:
            return
        fee = qty * px * (self.maker_fee if liq == "MAKER" else self.taker_fee)
        st = self.store.states.get(r.coin)
        self.ledger.apply_fill(r.coin, r.side, qty, px, fee, o.spec.lot)
        o.filled += qty
        o.cost += qty * px
        o.fees += fee
        f = Fill(ids("F"), r.cloid, r.coin, r.side, qty, px, fee, liq, "TRADE", reason, st.mid if st else 0.0, ts,
                 r.role, pess, r.intent_id)
        self.stats[f"fill_{reason}"] += 1
        self.publish("fill", f)
        self._update(o, "FILLED" if o.remaining <= EPS else "PARTIAL", ts)
        ref0 = st.ref_mid if st else 0.0
        for h in self.b.markout_horizons_s:
            heapq.heappush(self.markouts, (self.now() + int(h * 1000), id(f) + h, f.fill_id, h, f, ref0))
        self.publish("account", self.account())

    def _passive_fill(self, o: SimOrder, qty: float, ts: int, reason: str) -> None:
        pess = None
        if o.req.tif == "ALO":
            pess = o.tw_filled >= o.filled + min(qty, o.remaining) - EPS
        self._fill(o, qty, o.px, "MAKER", reason, ts, pess)
        if o.remaining <= EPS:
            self._finish(o)

    def _eligible(self, o: SimOrder, ts: int) -> bool:
        if o.status not in ("LIVE", "CANCEL_PENDING"):
            return False
        if ts <= o.live_ms:
            return False
        if o.cancel_eff_ms is not None and ts > o.cancel_eff_ms:
            return False
        return True

    def on_trades(self, b: TradeBatch) -> None:
        orders = self.by_coin.get(b.coin)
        for t in b.trades:
            if t.ts > self.hwm_ts.get(b.coin, 0):
                self.hwm_ts[b.coin] = t.ts
        if not orders:
            return
        for o in list(orders.values()):
            if o.req.tif != "ALO":
                continue
            tick = o.spec.tick(o.px)
            for t in b.trades:
                if t.backfill or o.status == "DONE":
                    continue
                if t.side == o.side:      # same-side aggressor never fills a resting order on our side
                    continue
                # optimistic shadow: any print at or through our price
                through_px = (o.px - t.px) * o.side       # >0 means through
                if self._eligible(o, t.ts) and through_px >= -EPS:
                    o.opt_touched = True
                # pessimistic twin progress
                self._twin_trade(o, t, tick)
                if not self._eligible(o, t.ts):
                    continue
                if through_px >= self.b.passive.through_ticks * tick - EPS:
                    self._passive_fill(o, min(t.sz, o.remaining), t.ts, "TRADE_THROUGH")
                elif abs(through_px) <= EPS:
                    if not o.anchored:
                        continue          # unanchored: prints don't fill (queue unknown)
                    if o.queue_ahead >= t.sz:
                        o.queue_ahead -= t.sz
                    else:
                        excess = t.sz - o.queue_ahead
                        o.queue_ahead = 0.0
                        self._passive_fill(o, excess, t.ts, "QUEUE")

    def _twin_trade(self, o: SimOrder, t, tick: float) -> None:
        if t.ts <= o.tw_live_ms or (o.cancel_eff_ms is not None and t.ts > o.cancel_eff_ms):
            return
        through = (o.px - t.px) * o.side
        rem = o.qty - o.tw_filled
        if rem <= EPS:
            return
        if through >= self.b.pessimistic.through_ticks * tick - EPS:
            o.tw_filled += min(t.sz, rem)
        elif abs(through) <= EPS and o.tw_anchored:
            if o.tw_queue >= t.sz:
                o.tw_queue -= t.sz
            else:
                o.tw_filled += min(t.sz - o.tw_queue, rem)
                o.tw_queue = 0.0

    def on_book(self, b: BookSnapshot) -> None:
        if b.ts > self.hwm_ts.get(b.coin, 0):
            self.hwm_ts[b.coin] = b.ts
        orders = self.by_coin.get(b.coin)
        if not orders:
            return
        st = self.store.states.get(b.coin)
        for o in list(orders.values()):
            if o.req.tif != "ALO" or o.status == "DONE":
                continue
            if b.ts <= o.live_ms:
                continue
            s = self._level_size(st, o.side, o.px) if st else None
            if not o.anchored:
                o.queue_ahead = s if s is not None else 0.0
                o.anchored = True
            elif s is not None and o.queue_ahead > s:
                o.queue_ahead = s                 # rule 3: decreases come from behind... bounded by shown size
            if b.ts > o.tw_live_ms:
                if not o.tw_anchored:
                    o.tw_queue = (s or 0.0) * self.b.pessimistic.queue_mult
                    o.tw_anchored = True
            self._cross_check(o, b.ts, b.asks if o.side > 0 else b.bids)

    def on_bbo(self, q: Bbo) -> None:
        if q.ts > self.hwm_ts.get(q.coin, 0):
            self.hwm_ts[q.coin] = q.ts
        orders = self.by_coin.get(q.coin)
        if not orders:
            return
        from ..core.models import Level
        for o in list(orders.values()):
            if o.req.tif != "ALO" or o.status == "DONE" or q.ts <= o.live_ms:
                continue
            own_px, own_sz = (q.bid_px, q.bid_sz) if o.side > 0 else (q.ask_px, q.ask_sz)
            if o.anchored and abs(own_px - o.px) < EPS * max(1.0, o.px) and o.queue_ahead > own_sz:
                o.queue_ahead = own_sz
            opp_px, opp_sz = (q.ask_px, q.ask_sz) if o.side > 0 else (q.bid_px, q.bid_sz)
            if opp_px > 0:
                self._cross_check(o, q.ts, (Level(opp_px, opp_sz),))

    def _cross_check(self, o: SimOrder, ts: int, opp_levels) -> None:
        if not self._eligible(o, ts):
            return
        tick = o.spec.tick(o.px)
        avail = 0.0
        for L in opp_levels:
            through = (o.px - L.px) * o.side
            if through >= tick - EPS:
                avail += L.sz
            else:
                break
        if avail > 0:
            o.opt_touched = True
            self._passive_fill(o, min(avail, o.remaining), ts, "BOOK_CROSS")
        elif opp_levels and abs((o.px - opp_levels[0].px)) <= EPS:
            o.opt_touched = True     # lock: optimistic shadow would count it, we do not

    # ------------------------------------------------------------ markouts
    def _markouts(self, now: int) -> None:
        max_age = self.b.markout_max_book_age_ms
        while self.markouts and self.markouts[0][0] <= now:
            _, _, fid, h, f, ref0 = heapq.heappop(self.markouts)
            st = self.store.states.get(f.coin)
            mk = ref_mk = None
            if st and st.mid > 0 and now - st.last_recv_ms < max_age:
                mk = f.side * (st.mid - f.price) / f.price * 1e4
                if ref0 > 0 and st.ref_mid > 0 and now - st.ref_ts < max_age:
                    ref_mk = f.side * (st.ref_mid / ref0 - 1) * 1e4
            self.publish("fill.markout", FillMarkout(f.fill_id, f.cloid, f.coin, f.role, f.liquidity, h, mk, ref_mk, now))

    def _unfilled_markout(self, o: SimOrder) -> None:
        if o.filled > 0 or o.req.role != "ENTRY" or o.mid_at_place <= 0:
            return
        self.stats["unfilled_entries"] += 1
        if o.opt_touched:
            self.stats["optimistic_extra_fills"] += 1

    # ------------------------------------------------------------ funding
    def _funding(self, now: int) -> None:
        if not self.b.funding_enabled:
            return
        hour = now // 3_600_000
        if self.last_funding_hour is None:
            self.last_funding_hour = hour
            return
        if hour == self.last_funding_hour:
            return
        self.last_funding_hour = hour
        for c, p in list(self.ledger.positions.items()):
            if not p.szi:
                continue
            st = self.store.states.get(c)
            if not st or not st.ctx:
                continue
            payment = -p.szi * st.ctx.oracle_px * st.ctx.funding_hr
            self.ledger.apply_funding(c, payment)
            self.publish("fill", Fill(ids("F"), f"funding:{c}:{hour}", c, 1 if p.szi > 0 else -1, 0.0,
                                      st.ctx.oracle_px, 0.0, "NONE", "FUNDING", "FUNDING", st.mid, now,
                                      "FUNDING", None, "", payment))

    # ------------------------------------------------------------ invariants
    def check_invariants(self) -> list[str]:
        v = []
        L = self.ledger
        cash = L.initial + L.realized - L.fees + L.funding
        if abs(cash - L.cash) > 1e-6:
            v.append("cash_identity")
        for c, p in L.positions.items():
            if abs(p.szi - L.fill_sum.get(c, 0.0)) > 1e-6 * max(1.0, abs(p.szi)):
                v.append(f"position_sum:{c}")
        for o in self.orders.values():
            if o.filled > o.qty + 1e-9:
                v.append(f"overfill:{o.req.cloid}")
        acct = self.account()
        if acct.open_positions and acct.equity_liq > acct.equity_mark + 1e-6 + 0.002 * acct.gross_notional:
            v.append("equity_liq_gt_mark")
        if acct.leverage > self.max_lev * 1.10 and acct.equity_mark > 0:
            v.append("leverage")
        self.invariant_violations.extend(v)
        return v


class PaperBroker(BaseAgent):
    name = "PaperBroker"
    critical = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.ex = PaperExchange(self.cfg, ctx.market, self.publish, self.clock.now_ms)
        ctx.services["broker"] = self.ex

    async def on_start(self) -> None:
        self.sub = self.bus.subscribe(["order.request", "md.bbo.*", "md.book.*", "md.trade.*"], name="broker",
                                      maxsize=self.cfg.bus.broker_md_maxsize, overflow=Overflow.HALT, critical=True)
        self.every(0.05, self.ex.tick, "tick")
        self.every(1.0, lambda: self.publish("account", self.ex.account()), "account")
        self.every(self.cfg.broker.invariant_check_s, self._invariants, "invariants")

    def _invariants(self) -> None:
        v = self.ex.check_invariants()
        if v:
            self.log.error("INVARIANT VIOLATION: %s", v)
            self.publish("control", ControlMsg(self.clock.now_ms(), "INCIDENT", self.name, "invariant",
                                               {"violations": v, "severity": "critical"}))

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(2048, max_wait_ms=50)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                t0 = time.perf_counter_ns()
                try:
                    m = env.msg
                    if env.topic == "order.request":
                        self.ex.submit(m)
                        self.ex.tick()       # zero-latency-free: activation still waits for live_ms
                    elif env.topic.startswith("md.trade."):
                        self.ex.on_trades(m)
                    elif env.topic.startswith("md.bbo."):
                        self.ex.on_bbo(m)
                    elif env.topic.startswith("md.book."):
                        self.ex.on_book(m)
                except Exception as e:
                    self.record_error(e, env.topic.split(".")[0])
                self.timed(t0)

    def status(self) -> dict[str, Any]:
        a = self.ex.account()
        return {"equity_mark": round(a.equity_mark, 2), "equity_liq": round(a.equity_liq, 2),
                "open_orders": a.open_orders, "open_positions": a.open_positions,
                "fills": self.ex.ledger.n_fills, "address_actions": self.ex.address_actions,
                "address_budget": int(self.cfg.broker.address_budget_start + self.ex.ledger.traded_notional),
                "violations": len(self.ex.invariant_violations), **{k: v for k, v in self.ex.stats.items()}}
