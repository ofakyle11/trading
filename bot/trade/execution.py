"""ExecutionAgent: turns approved intents into passive entry orders.

Tactics (buy shown): IMPROVE (bid+tick, needs spread >= 2 ticks), JOIN (bid),
BACK1 (bid-tick), HOLD-OFF (wait up to 500 ms when the microprice leans hard
against us). Choice by Thompson sampling on fill probability x expected value,
per (coin, spread bucket, lean bucket), shrunk toward parents. Reprice/chase
bounded, cancel on decay / invalidation / halts / leading-venue move. Online
estimators of fill probability, adverse selection, regret and slippage feed the
aggregator and the risk breakers via ``exec.stats``.
"""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from ..core.agent import BaseAgent
from ..core.bus import Mode, Overflow
from ..core.models import (ExecStats, Fill, FillMarkout, OrderRequest, OrderUpdate, RiskDecision, RiskState,
                           TradeIntent)
from .risk import effective_risk_state

EPS = 1e-9
TACTICS = ("IMPROVE", "JOIN", "BACK1")


@dataclass
class Working:
    intent: TradeIntent
    notional: float
    decided_ms: int
    placed_ms: int = 0
    seq: int = 0
    cloid: str | None = None
    tactic: str = ""
    price: float = 0.0
    first_price: float = 0.0
    qty: float = 0.0
    filled: float = 0.0
    state: str = "NEW"         # NEW|HOLDOFF|SENT|WORKING|CANCEL_PENDING|DONE
    reprices: int = 0
    last_reprice: int = 0
    holdoff_until: int = 0
    mid_at_place: float = 0.0
    ref_mid_at_place: float = 0.0
    bucket: tuple = ()
    cancel_reason: str = ""
    retried_alo: bool = False
    taker_done: bool = False
    expires_ms: int = 0


class BetaArm:
    __slots__ = ("a", "b")

    def __init__(self, a: float, b: float):
        self.a, self.b = a, b


class ExecutionAgent(BaseAgent):
    name = "Execution"
    critical = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c = self.cfg.execution
        self.store = ctx.market
        self.rng = random.Random(7)
        self.working: dict[str, Working] = {}         # coin -> Working
        self.by_cloid: dict[str, Working] = {}
        self.done_intents: deque[str] = deque(maxlen=20_000)
        self.done_set: set[str] = set()
        self.risk: RiskState | None = None
        self.scores: dict[str, TradeIntent] = {}
        self.arms: dict[tuple, BetaArm] = {}
        self.mk: dict[tuple, list[float]] = {}         # (coin, tactic) -> [mean, var, n]
        self.mk_tactic: dict[str, list[float]] = {}
        self.slip: dict[str, float] = {}
        self.regret: dict[str, float] = {}
        self.outcomes: deque[int] = deque(maxlen=50)   # entry fill outcomes (y)
        self.rejects: deque[int] = deque(maxlen=50)
        self.entry_mk5: deque[float] = deque(maxlen=50)
        self.taker_entries: deque[int] = deque()
        self.all_entries: deque[int] = deque()
        self.actions_coin: dict[str, deque] = defaultdict(deque)
        self.actions_all: deque[int] = deque()
        self.regret_checks: deque[tuple[int, str, int, float]] = deque()
        self.fill_tactic: dict[str, str] = {}          # cloid -> tactic
        self.counts = defaultdict(int)
        p = self.c.priors
        self.prior = {t: (p[t].a, p[t].b, p[t].mk5) for t in TACTICS}
        self.prior_n = p.markout_pseudo_n

    # ------------------------------------------------------------ persistence (bot.learn.brain)
    # Tuple keys are flattened with "|": ("BTC", "JOIN", (1, 2)) <-> "BTC|JOIN|1|2", ("*", "JOIN") <-> "*|JOIN".
    def export_state(self) -> dict:
        def enc(k: tuple) -> str:
            return "|".join(str(x) for p in k for x in (p if isinstance(p, tuple) else (p,)))
        return {"v": 1, "arms": {enc(k): [a.a, a.b] for k, a in self.arms.items()},
                "mk": {enc(k): list(v) for k, v in self.mk.items()},
                "mk_tactic": {t: list(v) for t, v in self.mk_tactic.items()},
                "slip": dict(self.slip), "regret": dict(self.regret)}

    def import_state(self, d: dict) -> None:
        if not isinstance(d, dict):
            return

        def fin(xs: Any, n: int) -> list | None:
            try:
                out = [x if isinstance(x, int) and not isinstance(x, bool) else float(x) for x in xs]
            except (TypeError, ValueError):
                return None
            return out if len(out) == n and all(math.isfinite(x) for x in out) else None

        def dec(s: str) -> tuple | None:
            p = s.split("|")
            if len(p) < 2 or p[1] not in TACTICS:
                return None
            if len(p) == 2:
                return (p[0], p[1])
            try:
                return (p[0], p[1], tuple(int(x) for x in p[2:]))
            except ValueError:
                return None

        for s, v in (d.get("arms") or {}).items():
            k, ab = dec(s), fin(v, 2)
            if k is not None and ab is not None and min(ab) >= 0:
                self.arms[k] = BetaArm(float(ab[0]), float(ab[1]))
        for s, v in (d.get("mk") or {}).items():
            k, m = dec(s), fin(v, 3)
            if k is not None and len(k) == 2 and m is not None:
                self.mk[k] = m
        for t, v in (d.get("mk_tactic") or {}).items():
            if t in TACTICS and (m := fin(v, 3)) is not None:
                self.mk_tactic[t] = m
        for attr in ("slip", "regret"):
            tgt = getattr(self, attr)
            for c, v in (d.get(attr) or {}).items():
                if (m := fin([v], 1)) is not None:
                    tgt[c] = float(m[0])

    async def on_start(self) -> None:
        self.sub = self.bus.subscribe(["intent.decision", "intent", "order.update", "fill", "fill.markout",
                                       "risk.state", "position.closed"], name="execution", maxsize=50_000,
                                      overflow=Overflow.HALT, critical=True)
        self.quotes = self.bus.subscribe("md.bbo.*", name="execution.bbo", mode=Mode.LATEST)
        self.every(0.1, self._timer, "timer")
        self.every(self.c.stats.publish_s, self._publish_stats, "stats")

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(2048, max_wait_ms=100)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                t0 = time.perf_counter_ns()
                try:
                    self._handle(env.topic, env.msg)
                except Exception as e:
                    self.record_error(e, env.topic)
                self.timed(t0)
            for env in self.quotes.drain_nowait():
                w = self.working.get(env.msg.coin)
                if w:
                    try:
                        self._on_quote(w)
                    except Exception as e:
                        self.record_error(e, "quote")

    # ------------------------------------------------------------ routing
    def _handle(self, topic: str, m: Any) -> None:
        if topic == "intent.decision":
            if m.approved:
                self._on_decision(m)
        elif topic == "intent":
            if m.kind == "SCORE":
                self.scores[m.coin] = m
                w = self.working.get(m.coin)
                if w:
                    self._check_decay(w, m)
        elif topic == "order.update":
            self._on_update(m)
        elif topic == "fill":
            self._on_fill(m)
        elif topic == "fill.markout":
            self._on_markout(m)
        elif topic == "risk.state":
            self.risk = m
        elif topic == "position.closed":
            w = self.working.get(m.get("coin", ""))
            if w and w.intent.id == m.get("intent_id"):
                self._cancel(w, "position_closed")

    # ------------------------------------------------------------ rate limits
    def _rate_ok(self, coin: str, is_cancel: bool = False) -> bool:
        now = self.clock.now_ms()
        dq = self.actions_coin[coin]
        while dq and now - dq[0] > 10_000:
            dq.popleft()
        while self.actions_all and now - self.actions_all[0] > 60_000:
            self.actions_all.popleft()
        per_s = sum(1 for t in self.actions_all if now - t <= 1000)
        ok = len(dq) < self.c.rate.coin_actions_per_10s and per_s < self.c.rate.global_per_s and \
            len(self.actions_all) < self.c.rate.global_per_min
        if ok or is_cancel:
            dq.append(now)
            self.actions_all.append(now)
        return ok or is_cancel

    # ------------------------------------------------------------ decisions
    def _on_decision(self, d: RiskDecision) -> None:
        now = self.clock.now_ms()
        it = d.intent
        if it.id in self.done_set:
            self.counts["stale_or_dup_decision"] += 1
            return
        if now - d.ts > self.c.decision_max_age_ms or it.coin in self.working:
            # never executed: tell the aggregator so its busy[coin] for this intent clears
            reason = "stale_decision" if now - d.ts > self.c.decision_max_age_ms else "coin_busy"
            self.counts["stale_or_dup_decision" if reason == "stale_decision" else reason] += 1
            self.publish("exec.done", {"intent_id": it.id, "coin": it.coin, "reason": reason, "filled": 0.0,
                                       "tactic": None})
            return
        self.done_intents.append(it.id)
        self.done_set.add(it.id)
        if len(self.done_set) > 25_000:
            self.done_set = set(self.done_intents)
        w = Working(it, d.notional_usd, now, expires_ms=now + it.entry_ttl_ms)
        self.working[it.coin] = w
        st = self.store.states.get(it.coin)
        if st is None or st.mid <= 0:
            return self._drop(w, "no_data")
        if self._try_immediate_taker(w, st):
            return
        self._place(w, st)

    def _lean(self, st, side: int) -> float:
        hs = (st.ask - st.bid) / 2
        return side * (st.microprice - st.mid) / hs if hs > 0 else 0.0

    def _bucket(self, st, side: int) -> tuple:
        ticks = round((st.ask - st.bid) / st.tick) if st.tick > 0 else 1
        sb = 1 if ticks <= 1 else 2 if ticks == 2 else 3
        L = self._lean(st, side)
        lb = 0 if L < -0.3 else 2 if L > 0.3 else 1
        return (sb, lb)

    def _arm(self, coin: str, tactic: str, bucket: tuple) -> tuple[float, float]:
        """Shrunk Beta posterior for fill probability -> (alpha, beta)."""
        pa, pb, _ = self.prior[tactic]
        k = self.c.stats.shrink_k
        parent = self.arms.get((coin, tactic)) or BetaArm(pa, pb)
        top = self.arms.get(("*", tactic)) or BetaArm(pa, pb)
        a = self.arms.get((coin, tactic, bucket))
        if a is None:
            a = parent if (coin, tactic) in self.arms else top
        n = a.a + a.b
        pp = parent.a / (parent.a + parent.b)
        mean = (a.a + k * pp) / (n + k)
        conc = n + 2
        return max(mean * conc, 0.5), max((1 - mean) * conc, 0.5)

    def _mk_est(self, coin: str, tactic: str) -> tuple[float, float]:
        _, _, prior = self.prior[tactic]
        k = self.prior_n
        s = self.mk.get((coin, tactic)) or self.mk_tactic.get(tactic)
        if not s:
            return prior, 1.5
        m, v, n = s
        mean = (n * m + k * prior) / (n + k)
        se = math.sqrt(max(v, 0.25) / (n + k))
        return mean, se

    def _choose(self, w: Working, st) -> str | None:
        it = w.intent
        side = it.side
        c = self.c
        L = self._lean(st, side)
        spread_ticks = (st.ask - st.bid) / st.tick if st.tick > 0 else 1
        eligible = []
        tick_bps = st.tick_bps
        if spread_ticks >= 2 - 1e-6 and L >= c.lean_improve_min and tick_bps <= c.improve_max_tick_frac_of_edge * max(it.e_net_bps, 0.01):
            eligible.append("IMPROVE")
        if not (spread_ticks < 1.5 and L <= c.lean_back_max):
            eligible.append("JOIN")
        as_join = st.half_spread_bps - self._mk_est(it.coin, "JOIN")[0]
        if L <= c.lean_back_max or as_join > st.half_spread_bps + c.back_as_extra_bps:
            eligible.append("BACK1")
        if not eligible:
            eligible = ["JOIN"]
        pi = 0.35
        fees_exp = self.cfg.fees.maker_bps * 2 + pi * (self.cfg.fees.taker_bps - self.cfg.fees.maker_bps)
        slip = self.slip.get(it.coin, self.cfg.aggregator.prior_slip_bps)
        best, best_v = None, -1e9
        bucket = self._bucket(st, side)
        for t in eligible:
            a, b = self._arm(it.coin, t, bucket)
            p = self.rng.betavariate(a, b)
            m, se = self._mk_est(it.coin, t)
            msamp = self.rng.gauss(m, se)
            v = p * (it.e_gross_bps + msamp - fees_exp - pi * (st.half_spread_bps + slip))
            if v > best_v:
                best, best_v = t, v
        if best_v <= 0 and not it.explore:
            return None
        return best

    def _price_for(self, tactic: str, st, side: int) -> float:
        t = st.tick
        if side > 0:
            px = {"IMPROVE": min(st.bid + t, st.ask - t), "JOIN": st.bid, "BACK1": st.bid - t}[tactic]
        else:
            px = {"IMPROVE": max(st.ask - t, st.bid + t), "JOIN": st.ask, "BACK1": st.ask + t}[tactic]
        return st.spec.round_px(px, side, passive=True)

    def _place(self, w: Working, st) -> None:
        now = self.clock.now_ms()
        it = w.intent
        L = self._lean(st, it.side)
        if L <= self.c.lean_holdoff_max and w.state == "NEW":
            w.state = "HOLDOFF"
            w.holdoff_until = now + self.c.holdoff_ms
            self.counts["holdoff"] += 1
            return
        tactic = self._choose(w, st)
        if tactic is None:
            self.counts["exec_negative_ev"] += 1
            return self._drop(w, "exec_negative_ev")
        if not self._rate_ok(it.coin):
            return self._drop(w, "rate_limited")
        px = self._price_for(tactic, st, it.side)
        qty = st.spec.round_sz(w.notional / px)
        if qty <= 0 or qty * px < 10:
            return self._drop(w, "too_small")
        w.seq += 1
        w.cloid = f"{it.id}:E:{w.seq}:{tactic}"
        w.tactic, w.price, w.qty = tactic, px, qty
        if not w.first_price:
            w.first_price = px
        w.state = "SENT"
        w.placed_ms = now
        w.mid_at_place = st.mid
        w.ref_mid_at_place = st.ref_mid
        w.bucket = self._bucket(st, it.side)
        self.by_cloid[w.cloid] = w
        self.fill_tactic[w.cloid] = tactic
        self.all_entries.append(now)
        self.publish("order.request", OrderRequest("NEW", w.cloid, it.coin, it.side, qty, px, "ALO", False, now,
                                                   it.id, "ENTRY", None, None, it.dominant_family))
        self.counts[f"place_{tactic}"] += 1

    def _try_immediate_taker(self, w: Working, st) -> bool:
        it = w.intent
        if not self._taker_allowed(w, st):
            return False
        tc = self.c.taker
        if it.horizon_s <= tc.immediate_horizon_s and self._e_net_taker_now(w, st) >= it.threshold_bps + tc.immediate_extra_bps:
            self._send_taker(w, st)
            return True
        return False

    def _taker_allowed(self, w: Working, st) -> bool:
        it = w.intent
        if not (self.c.allow_taker_entry and it.allow_taker) or w.taker_done:
            return False
        if effective_risk_state(self.risk, self.clock.now_ms()) != "NORMAL":
            return False
        if st.spread_bps > self.cfg.aggregator.taker.max_spread_bps:
            return False
        far_sz = st.ask_sz if it.side > 0 else st.bid_sz
        qty = w.notional / st.mid
        if qty > self.c.taker.max_touch_frac * far_sz:
            return False
        now = self.clock.now_ms()
        while self.taker_entries and now - self.taker_entries[0] > 3_600_000:
            self.taker_entries.popleft()
        while self.all_entries and now - self.all_entries[0] > 3_600_000:
            self.all_entries.popleft()
        if self.all_entries and len(self.taker_entries) >= self.c.taker.max_share_1h * max(len(self.all_entries), 10):
            return False
        return self._e_net_taker_now(w, st) >= it.threshold_bps + self.cfg.aggregator.taker.extra_bps

    def _explore_taker_ok(self, w: Working, st, rs: str) -> bool:
        et = self.c.get("explore_taker", None)
        if not (et and et.enabled and w.intent.explore) or w.taker_done or w.filled > 0:
            return False
        if st is None or st.status != "OK" or st.mid <= 0 or st.spread_bps > et.max_spread_bps:
            return False
        return rs in ("NORMAL", "REDUCED")

    def _e_net_taker_now(self, w: Working, st) -> float:
        it = w.intent
        drift = it.side * (st.mid / it.ref_mid - 1) * 1e4 if it.ref_mid > 0 else 0.0
        return it.e_net_taker_bps - max(drift, 0.0)

    def _send_taker(self, w: Working, st) -> None:
        it = w.intent
        now = self.clock.now_ms()
        if not self._rate_ok(it.coin):
            return self._drop(w, "rate_limited")
        tick = st.tick
        cap_bps = self.c.max_chase.max
        px = (st.ask + tick) if it.side > 0 else (st.bid - tick)
        lim = it.ref_mid * (1 + it.side * cap_bps / 1e4)
        px = min(px, lim) if it.side > 0 else max(px, lim)
        px = st.spec.round_px(px, it.side, passive=False)
        qty = st.spec.round_sz(w.notional / px)
        if qty <= 0:
            return self._drop(w, "too_small")
        w.seq += 1
        w.cloid = f"{it.id}:E:{w.seq}:TAKER"
        w.tactic, w.price, w.qty, w.state, w.placed_ms = "TAKER", px, qty, "SENT", now
        w.taker_done = True
        w.mid_at_place = st.mid
        self.by_cloid[w.cloid] = w
        self.fill_tactic[w.cloid] = "TAKER"
        self.taker_entries.append(now)
        self.all_entries.append(now)
        self.publish("order.request", OrderRequest("NEW", w.cloid, it.coin, it.side, qty, px, "IOC", False, now,
                                                   it.id, "ENTRY", self.c.max_chase.max, None, it.dominant_family))
        self.counts["place_TAKER"] += 1

    def _cancel(self, w: Working, reason: str) -> None:
        if w.state in ("CANCEL_PENDING", "DONE"):
            return
        if w.cloid and w.state in ("SENT", "WORKING"):
            self._rate_ok(w.intent.coin, is_cancel=True)
            w.state = "CANCEL_PENDING"
            w.cancel_reason = reason
            self.publish("order.request", OrderRequest("CANCEL", w.cloid + ":c", w.intent.coin, 0, 0.0, None, "ALO",
                                                       False, self.clock.now_ms(), w.intent.id, "CANCEL", None,
                                                       w.cloid))
            self.counts[f"cancel_{reason}"] += 1
        else:
            self._drop(w, reason)

    def _drop(self, w: Working, reason: str) -> None:
        w.state = "DONE"
        w.cancel_reason = w.cancel_reason or reason
        if self.working.get(w.intent.coin) is w:
            self.working.pop(w.intent.coin, None)
        self.publish("exec.done", {"intent_id": w.intent.id, "coin": w.intent.coin, "reason": w.cancel_reason,
                                   "filled": w.filled, "tactic": w.tactic})

    # ------------------------------------------------------------ live management
    def _check_decay(self, w: Working, s: TradeIntent) -> None:
        if w.state not in ("SENT", "WORKING", "HOLDOFF"):
            return
        h = self.c.decay_cancel_hysteresis_bps
        # cancel when the score flips side or falls well below what the order was
        # placed on (fill-in orders are placed below the threshold by design)
        ref = min(s.threshold_bps, w.intent.e_net_bps)
        if s.side != w.intent.side or s.e_net_bps < ref - h:
            self._cancel(w, "signal_decay")
        elif s.side != w.intent.side and s.agreement >= 0.4 and s.dominant_family == "MICRO":
            self._cancel(w, "micro_veto")

    def _on_quote(self, w: Working) -> None:
        st = self.store.states.get(w.intent.coin)
        if not st or st.mid <= 0:
            return
        now = self.clock.now_ms()
        it = w.intent
        if w.state == "HOLDOFF":
            if self._lean(st, it.side) > self.c.lean_holdoff_max or now >= w.holdoff_until:
                w.state = "HOLD_DONE"
                self._place(w, st)
            return
        if w.state != "WORKING":
            return
        # pre-fill invalidation: mid moved against us
        moved = -it.side * (st.mid / w.mid_at_place - 1) * 1e4
        if moved >= self.c.prefill_invalidation_frac_of_sl * it.sl_bps:
            return self._cancel(w, "invalidated")
        # leading venue moved against the order
        if w.ref_mid_at_place > 0 and st.ref_mid > 0 and st.ref_age_ms(now) < 1000:
            rmove = -it.side * (st.ref_mid / w.ref_mid_at_place - 1) * 1e4
            if rmove >= self.c.ref_pull_frac_of_sl * it.sl_bps:
                return self._cancel(w, "ref_pull")
        # reprice / chase: the market moved away in the signal direction
        want = self._price_for(w.tactic, st, it.side)
        if it.side * (want - w.price) >= st.tick - EPS and now - w.last_reprice >= self.c.reprice_min_interval_ms:
            chase = it.side * (want / w.first_price - 1) * 1e4
            cap = min(self.c.max_chase.max, max(self.c.max_chase.min, self.c.max_chase.frac_of_e_net * it.e_net_bps))
            if chase > cap or w.reprices >= self.c.reprice_max_count:
                if self._taker_allowed(w, st):
                    self._cancel(w, "chase_to_taker")
                    w.pending_taker = True  # type: ignore[attr-defined]
                else:
                    self._cancel(w, "chase_limit")
                return
            w.reprices += 1
            w.last_reprice = now
            self._cancel(w, "reprice")
            w.pending_reprice = True  # type: ignore[attr-defined]

    def _timer(self) -> None:
        now = self.clock.now_ms()
        rs = effective_risk_state(self.risk, now)
        for coin, w in list(self.working.items()):
            st = self.store.states.get(coin)
            halted_coin = self.risk and coin in (self.risk.coin_halts or {}) and \
                self.risk.coin_halts[coin].mode in ("HALT_NEW", "FLATTEN")
            if w.state in ("SENT", "WORKING", "HOLDOFF", "NEW"):
                if now >= w.expires_ms:
                    if self._explore_taker_ok(w, st, rs):
                        # learning profile: an explore entry that missed passively crosses once, so it always trades
                        self.counts["explore_to_taker"] += 1
                        if w.state in ("SENT", "WORKING"):
                            self._cancel(w, "ttl_to_taker")
                            w.pending_taker = True  # type: ignore[attr-defined]
                        else:
                            self._send_taker(w, st)
                        continue
                    self._cancel(w, "ttl")
                elif rs in ("HALTED", "FLATTEN") or halted_coin:
                    self._cancel(w, "risk_halt")
                elif st is None or st.status != "OK":
                    self._cancel(w, "stale")
                elif st.spread_bps > self.cfg.risk.spread_max_bps:
                    self._cancel(w, "spread")
                elif st.board_get("regime", now, 120_000) == "HIGH_VOL_EVENT":
                    self._cancel(w, "high_vol")
                elif st.board_get("cascade", now, 30_000):
                    self._cancel(w, "cascade")
            if w.state == "HOLDOFF" and st and now >= w.holdoff_until:
                w.state = "HOLD_DONE"
                self._place(w, st)
            if w.state == "SENT" and now - w.placed_ms > self.c.ack_timeout_ms:
                self.counts["ack_timeout"] += 1
                self._cancel(w, "ack_timeout")
        while self.regret_checks and self.regret_checks[0][0] <= now:
            _, coin, side, px = self.regret_checks.popleft()
            st = self.store.states.get(coin)
            if st and st.mid > 0 and px > 0:
                r = side * (st.mid - px) / px * 1e4
                prev = self.regret.get(coin)
                self.regret[coin] = r if prev is None else prev + 0.05 * (r - prev)

    # ------------------------------------------------------------ broker events
    def _on_update(self, u: OrderUpdate) -> None:
        w = self.by_cloid.get(u.cloid)
        if w is None:
            return
        now = self.clock.now_ms()
        if u.status == "ACK":
            if w.state == "SENT":
                w.state = "WORKING"
            self.rejects.append(0)
        elif u.status == "REJECTED":
            self.rejects.append(1)
            self.by_cloid.pop(u.cloid, None)
            st = self.store.states.get(w.intent.coin)
            if u.reject_reason == "BadAloPx" and not w.retried_alo and st and now < w.expires_ms:
                w.retried_alo = True
                w.state = "NEW"
                w.tactic = "JOIN"
                self._place(w, st)
            else:
                self._finish_order(w, filled=False)
        elif u.status in ("FILLED", "CANCELED"):
            self.by_cloid.pop(u.cloid, None)
            w.filled = max(w.filled, u.filled_qty) if u.cloid == w.cloid else w.filled
            if u.status == "CANCELED":
                st = self.store.states.get(w.intent.coin)
                if getattr(w, "pending_reprice", False) and st and now < w.expires_ms and w.filled <= 0:
                    w.pending_reprice = False   # type: ignore[attr-defined]
                    w.state = "NEW"
                    w.seq_keep = True  # type: ignore[attr-defined]
                    self._place(w, st)
                    return
                if getattr(w, "pending_taker", False) and st and w.filled <= 0:
                    w.pending_taker = False     # type: ignore[attr-defined]
                    self._send_taker(w, st)
                    return
            self._finish_order(w, filled=u.filled_qty > 0)

    def _finish_order(self, w: Working, filled: bool) -> None:
        y = 1 if w.qty > 0 and w.filled >= 0.5 * w.qty else 0
        if w.tactic in TACTICS:
            self._learn_fill(w, y)
            self.outcomes.append(y)
            if not filled and w.price > 0:
                self.regret_checks.append((self.clock.now_ms() + int(self.c.stats.regret_horizon_s * 1000),
                                           w.intent.coin, w.intent.side, w.price))
        self._drop(w, w.cancel_reason or ("filled" if filled else "done"))

    def _learn_fill(self, w: Working, y: int) -> None:
        f = self.c.stats.forget
        coin, t, b = w.intent.coin, w.tactic, w.bucket
        pa, pb, _ = self.prior[t]
        for key in ((coin, t, b), (coin, t), ("*", t)):
            arm = self.arms.get(key)
            if arm is None:
                arm = self.arms[key] = BetaArm(pa, pb)
            arm.a = f * arm.a + y
            arm.b = f * arm.b + (1 - y)

    def _on_fill(self, f: Fill) -> None:
        w = self.by_cloid.get(f.cloid)
        if w is not None:
            w.filled += f.qty
        if f.role == "ENTRY" and f.liquidity == "TAKER" and f.mid_at_fill > 0:
            st = self.store.states.get(f.coin)
            hs = st.half_spread_bps if st else 0.0
            slip = f.side * (f.price - f.mid_at_fill) / f.mid_at_fill * 1e4 - hs
            prev = self.slip.get(f.coin)
            a = 1 - math.exp(-math.log(2) / self.c.stats.slip_half_life)
            self.slip[f.coin] = slip if prev is None else prev + a * (slip - prev)

    def _on_markout(self, m: FillMarkout) -> None:
        if m.role != "ENTRY" or m.horizon_s != 5 or m.markout_bps is None or m.liquidity != "MAKER":
            return
        tactic = self.fill_tactic.pop(m.cloid, None) or (m.cloid.split(":")[3] if m.cloid.count(":") >= 3 else None)
        self.entry_mk5.append(m.markout_bps)
        if tactic not in TACTICS:
            return
        a = 1 - math.exp(-math.log(2) / self.c.stats.markout_half_life_fills)
        for key, store in (((m.coin, tactic), self.mk), (tactic, self.mk_tactic)):
            s = store.get(key)
            if s is None:
                store[key] = [m.markout_bps, 4.0, 1]
            else:
                d = m.markout_bps - s[0]
                s[0] += a * d
                s[1] = (1 - a) * (s[1] + a * d * d)
                s[2] += 1

    # ------------------------------------------------------------ stats
    def _publish_stats(self) -> None:
        now = self.clock.now_ms()
        p_fill, as_bps = {}, {}
        for coin in self.store.universe:
            st = self.store.states.get(coin)
            arms = [self.arms.get((coin, t)) for t in TACTICS]
            arms = [a for a in arms if a]
            if arms:
                p_fill[coin] = sum(a.a / (a.a + a.b) for a in arms) / len(arms)
            mk = [self.mk[(coin, t)][0] for t in TACTICS if (coin, t) in self.mk]
            if st and mk:
                as_bps[coin] = max(0.0, st.half_spread_bps - sum(mk) / len(mk))
        while self.taker_entries and now - self.taker_entries[0] > 3_600_000:
            self.taker_entries.popleft()
        while self.all_entries and now - self.all_entries[0] > 3_600_000:
            self.all_entries.popleft()
        fr = sum(self.outcomes) / len(self.outcomes) if len(self.outcomes) >= self.cfg.risk.breakers.fill_ratio.min_n else -1.0
        rr = sum(self.rejects) / len(self.rejects) if len(self.rejects) >= self.cfg.risk.breakers.reject_ratio.min_n else -1.0
        mk5 = sum(self.entry_mk5) / len(self.entry_mk5) if len(self.entry_mk5) >= self.cfg.risk.breakers.entry_markout_5s_bps.min_n else 0.0
        self.publish("exec.stats", ExecStats(now, p_fill, as_bps, dict(self.slip), dict(self.regret), fr,
                                             len(self.taker_entries) / max(len(self.all_entries), 1), rr, mk5))

    def status(self) -> dict[str, Any]:
        return {"working": len(self.working), **dict(self.counts)}
