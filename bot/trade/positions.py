"""PositionManager: owns every position from its first entry fill to flat.

Exits: resting post-only take-profit; local taker stop on the exit-side touch
(debounced) with a ratchet that never loosens; TP decay; time stop; signal-
reversal exit; an escalation ladder PASSIVE -> IMPROVE -> TAKER; news/risk/
cascade handling; reconciliation against the broker; round-trip accounting.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from ..core.agent import BaseAgent
from ..core.bus import Mode, Overflow
from ..core.models import (Fill, IntelScore, OrderRequest, OrderUpdate, PositionState, RiskDecision, RiskState,
                           RoundTrip, TradeIntent)

EPS = 1e-9


@dataclass
class Leg:
    qty: float = 0.0
    cost: float = 0.0
    fees: float = 0.0
    maker_qty: float = 0.0
    taker_qty: float = 0.0
    pess_all: bool = True

    def add(self, f: Fill) -> None:
        self.qty += f.qty
        self.cost += f.qty * f.price
        self.fees += f.fee_usd
        if f.liquidity == "MAKER":
            self.maker_qty += f.qty
            if not f.pess_confirmed:
                self.pess_all = False
        else:
            self.taker_qty += f.qty

    @property
    def vwap(self) -> float:
        return self.cost / self.qty if self.qty > 0 else 0.0

    @property
    def liquidity(self) -> str:
        if self.maker_qty > 0 and self.taker_qty > 0:
            return "MIXED"
        return "MAKER" if self.maker_qty > 0 else "TAKER" if self.taker_qty > 0 else "NONE"


@dataclass
class Position:
    pid: str
    coin: str
    side: int
    intent: TradeIntent | None
    opened_ts: int
    tp_bps: float
    sl_bps: float
    max_hold_s: float
    entry_tactic: str = "UNKNOWN"
    entry: Leg = field(default_factory=Leg)
    exit: Leg = field(default_factory=Leg)
    funding: float = 0.0
    tp_cloid: str | None = None
    tp_px: float = 0.0
    tp_seq: int = 0
    stop_px: float = 0.0
    stop_dist_bps: float = 0.0
    deadline_ts: int = 0
    stage: str = "TP_RESTING"       # TP_RESTING | LADDER | STOP | CLOSED
    ratchet: int = 0
    trailing: bool = False
    mfe_bps: float = 0.0
    mae_bps: float = 0.0
    breach_count: int = 0
    breach_since: int = 0
    ladder_cause: str = ""
    ladder_step: str = ""
    ladder_started: int = 0
    ladder_cloid: str | None = None
    ladder_reprices: int = 0
    ladder_last_reprice: int = 0
    ladder_seq: int = 0
    stop_attempt: int = 0
    stop_last_send: int = 0
    exit_reason: str = ""
    rev_count: int = 0
    rev_last_ts: int = 0
    tp_last_reprice: int = 0
    open_exit_orders: set = field(default_factory=set)
    tp0_bps: float = 0.0

    @property
    def qty(self) -> float:
        return max(0.0, self.entry.qty - self.exit.qty)


def _cloid_parts(cloid: str) -> list[str]:
    return cloid.split(":")


class PositionManager(BaseAgent):
    name = "PositionManager"
    critical = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.store = ctx.market
        self.c = self.cfg.position
        self.taker_bps = self.cfg.fees.taker_bps
        self.maker_bps = self.cfg.fees.maker_bps
        self.positions: dict[str, Position] = {}     # pid -> Position
        self.by_coin: dict[str, str] = {}            # coin -> pid (one position per coin)
        self.intents: dict[str, TradeIntent] = {}
        self.risk: RiskState | None = None
        self.coin_halts: dict[str, tuple[str, int]] = {}    # coin -> (mode, until)
        self.global_halt_until = 0
        self.global_flatten = False
        self.last_score: dict[str, TradeIntent] = {}
        self.recon_mismatch: deque[int] = deque()
        self.recon_ok = True
        self.clean_passes = 0
        self.closed = 0
        self.flatten_started: int = 0

    async def on_start(self) -> None:
        self.sub = self.bus.subscribe(["fill", "order.update", "intent.decision", "intent", "risk.state",
                                       "intel.score", "md.bbo.*"], name="positions", maxsize=50_000,
                                      overflow=Overflow.HALT, critical=True)
        self.every(0.25, self._timer, "timer")
        self.every(self.c.recon.interval_s, self._reconcile, "recon")
        self.every(self.c.publish_s, self._publish_all, "publish")

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(2048, max_wait_ms=250)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                t0 = time.perf_counter_ns()
                try:
                    self._handle(env.topic, env.msg)
                except Exception as e:
                    self.record_error(e, env.topic)
                self.timed(t0)

    # ------------------------------------------------------------ routing
    def _handle(self, topic: str, m: Any) -> None:
        if topic.startswith("md.bbo."):
            pid = self.by_coin.get(m.coin)
            if pid:
                self._on_quote(self.positions[pid])
        elif topic == "fill":
            self._on_fill(m)
        elif topic == "order.update":
            self._on_update(m)
        elif topic == "intent.decision":
            if m.approved:
                self.intents[m.intent_id] = m.intent
                if len(self.intents) > 5000:
                    for k in list(self.intents)[:1000]:
                        self.intents.pop(k, None)
        elif topic == "intent":
            if m.kind == "SCORE":
                self.last_score[m.coin] = m
                pid = self.by_coin.get(m.coin)
                if pid:
                    self._check_reversal(self.positions[pid], m)
        elif topic == "risk.state":
            self.risk = m
        elif topic == "intel.score":
            self._on_intel(m)

    # ------------------------------------------------------------ fills
    def _on_fill(self, f: Fill) -> None:
        if f.kind == "FUNDING":
            pid = self.by_coin.get(f.coin)
            if pid:
                self.positions[pid].funding += f.funding_usd
            return
        parts = _cloid_parts(f.cloid)
        if (len(parts) >= 2 and parts[1] == "E") or f.role == "ENTRY":
            self._on_entry_fill(f, parts)
        else:
            self._on_exit_fill(f, parts)

    def _on_entry_fill(self, f: Fill, parts: list[str]) -> None:
        now = self.clock.now_ms()
        intent_id = f.intent_id or parts[0]
        pid = self.by_coin.get(f.coin)
        p = self.positions.get(pid) if pid else None
        if p is not None and p.side != f.side:
            # an entry fill against an open opposite position: treat as an exit (rare race)
            self._on_exit_fill(f, parts, reason_hint="REVERSAL")
            return
        if p is None:
            it = self.intents.get(intent_id)
            st = self.store.states.get(f.coin)
            tp, sl, hold = (it.tp_bps, it.sl_bps, it.max_hold_s) if it else (6.0, 8.0, 60.0)

            pid = intent_id if intent_id not in self.positions else f"{intent_id}#{now}"
            tactic = parts[3] if len(parts) >= 4 else "UNKNOWN"
            p = Position(pid, f.coin, f.side, it, now, tp, sl, hold, entry_tactic=tactic)
            if it is None or self.positions.get(intent_id) is not None:
                p.deadline_ts = now          # late or orphan fill: exit immediately
            else:
                p.deadline_ts = now + int(hold * 1000)
            self.positions[pid] = p
            self.by_coin[f.coin] = pid
        p.entry.add(f)
        self._set_levels(p)
        self._place_or_resize_tp(p)
        self._publish(p)

    def _set_levels(self, p: Position) -> None:
        e = p.entry.vwap
        if p.ratchet == 0 and not p.trailing:
            p.stop_dist_bps = p.sl_bps
            p.stop_px = e * (1 - p.side * p.sl_bps / 1e4)

    def _on_exit_fill(self, f: Fill, parts: list[str], reason_hint: str = "") -> None:
        pid = self.by_coin.get(f.coin)
        if not pid:
            self.log.warning("exit fill with no open position on %s (%s)", f.coin, f.cloid)
            return
        p = self.positions[pid]
        p.exit.add(f)
        role = parts[1] if len(parts) >= 2 else ""
        if not p.exit_reason:
            if role == "TP":
                p.exit_reason = "TP"
            elif role in ("X",):
                p.exit_reason = p.ladder_cause or "TIME"
            elif role == "S":
                p.exit_reason = "TRAIL" if p.trailing or p.ratchet else "STOP"
            elif role == "F":
                p.exit_reason = "FLATTEN"
            else:
                p.exit_reason = reason_hint or "OTHER"
        if p.qty <= self._lot(p.coin) / 2:
            self._close(p)
        else:
            self._place_or_resize_tp(p)
            self._publish(p)

    def _lot(self, coin: str) -> float:
        st = self.store.states.get(coin)
        return st.spec.lot if st else 1e-8

    # ------------------------------------------------------------ orders
    def _send(self, p: Position, role_code: str, side: int, qty: float, price: float | None, tif: str,
              role: str, seq: int, max_slip: float | None = None) -> str:
        st = self.store.states.get(p.coin)
        if st:
            qty = st.spec.round_sz(qty)
        cloid = f"{p.pid}:{role_code}:{seq}"
        self.publish("order.request", OrderRequest("NEW", cloid, p.coin, side, qty, price, tif, True,
                                                   self.clock.now_ms(), p.pid, role, max_slip))
        p.open_exit_orders.add(cloid)
        return cloid

    def _cancel(self, p: Position, cloid: str | None) -> None:
        if cloid:
            self.publish("order.request", OrderRequest("CANCEL", cloid + ":c", p.coin, 0, 0.0, None, "ALO", True,
                                                       self.clock.now_ms(), p.pid, "CANCEL", None, cloid))

    def _place_or_resize_tp(self, p: Position) -> None:
        if p.stage != "TP_RESTING":
            return
        st = self.store.states.get(p.coin)
        if not st or p.qty <= 0:
            return
        px = p.entry.vwap * (1 + p.side * p.tp_bps / 1e4)
        px = st.spec.round_px(px, -p.side, passive=True)  # exit side = -p.side; round away from entry
        if p.tp_cloid:
            self._cancel(p, p.tp_cloid)
        p.tp_seq += 1
        p.tp_px = px
        p.tp_cloid = self._send(p, "TP", -p.side, p.qty, px, "ALO", "TP", p.tp_seq)
        p.tp_last_reprice = self.clock.now_ms()

    def _on_update(self, u: OrderUpdate) -> None:
        parts = _cloid_parts(u.cloid)
        pid = parts[0]
        p = self.positions.get(pid)
        if p is None:
            return
        if u.status in ("FILLED", "CANCELED", "REJECTED"):
            p.open_exit_orders.discard(u.cloid)
            if u.cloid == p.tp_cloid and u.status != "FILLED":
                p.tp_cloid = None
                if u.status == "REJECTED" and p.stage == "TP_RESTING" and u.reject_reason == "BadAloPx":
                    # TP would cross: price is already through it -> take it via the ladder
                    self._start_ladder(p, "TP_CROSS", step="PASSIVE")
            if u.cloid == p.ladder_cloid and u.status != "FILLED":
                p.ladder_cloid = None

    # ------------------------------------------------------------ quote-driven
    def _pnl_bps(self, p: Position, st) -> float:
        touch = st.bid if p.side > 0 else st.ask
        e = p.entry.vwap
        return p.side * (touch - e) / e * 1e4 if e > 0 and touch > 0 else 0.0

    def _on_quote(self, p: Position) -> None:
        if p.stage == "CLOSED" or p.qty <= 0:
            return
        st = self.store.states.get(p.coin)
        if not st or st.bid <= 0:
            return
        now = self.clock.now_ms()
        u = self._pnl_bps(p, st)
        p.mfe_bps = max(p.mfe_bps, u)
        p.mae_bps = min(p.mae_bps, u)
        self._ratchet(p, st, u)
        if p.stage == "STOP":
            return
        touch = st.bid if p.side > 0 else st.ask
        breach_bps = p.side * (p.stop_px - touch) / p.entry.vwap * 1e4
        if breach_bps >= 0:
            if p.breach_count == 0:
                p.breach_since = now
            p.breach_count += 1
            sc = self.c.stop
            if (breach_bps >= sc.immediate_breach_bps or p.breach_count >= sc.debounce_updates
                    or now - p.breach_since >= sc.debounce_ms):
                self._fire_stop(p)
        else:
            p.breach_count = 0

    def _ratchet(self, p: Position, st, u: float) -> None:
        e = p.entry.vwap
        c = self.c
        if p.ratchet < 1 and p.mfe_bps >= c.stage1.mfe_frac_tp * p.tp_bps:
            p.ratchet = 1
            self._tighten(p, e * (1 - p.side * c.stage1.sl_frac * p.sl_bps / 1e4))
        touch_hit_tp = p.tp_px > 0 and ((p.side > 0 and st.ask >= p.tp_px) or (p.side < 0 and st.bid <= p.tp_px))
        if p.ratchet < 2 and (p.mfe_bps >= c.stage2.mfe_frac_tp * p.tp_bps or touch_hit_tp):
            p.ratchet = 2
            p.trailing = True
            self._tighten(p, e)
        if p.trailing:
            sig10 = st.sig(10)
            trail_bps = max(c.stage2.trail_sl_frac * p.sl_bps, sig10,
                            st.spread_bps + c.stage2.trail_extra_ticks * st.tick_bps)
            touch = st.bid if p.side > 0 else st.ask
            self._tighten(p, touch * (1 - p.side * trail_bps / 1e4))
        if p.ratchet < 3 and p.mfe_bps >= c.stage3.mfe_bps:
            p.ratchet = 3
            self._tighten(p, e * (1 + p.side * c.stage3.lock_bps / 1e4))

    def _tighten(self, p: Position, new_stop: float) -> None:
        if (p.side > 0 and new_stop > p.stop_px) or (p.side < 0 and new_stop < p.stop_px):
            p.stop_px = new_stop

    def _fire_stop(self, p: Position) -> None:
        if p.stage == "STOP":
            return
        p.stage = "STOP"
        p.ladder_cause = "TRAIL" if (p.trailing or p.ratchet) else "STOP"
        self._cancel(p, p.tp_cloid)
        self._cancel(p, p.ladder_cloid)
        p.tp_cloid = None
        p.ladder_cloid = None
        p.stop_attempt = 0
        self._send_stop(p)

    def _send_stop(self, p: Position) -> None:
        caps = list(self.c.stop.ioc_caps_bps)
        cap = caps[min(p.stop_attempt, len(caps) - 1)]
        if p.stop_attempt >= len(caps) - 1:
            self.log.error("stop slippage escalation on %s (attempt %d)", p.coin, p.stop_attempt + 1)
        p.stop_attempt += 1
        p.stop_last_send = self.clock.now_ms()
        if not p.exit_reason:
            p.exit_reason = p.ladder_cause
        self._send(p, "S", -p.side, p.qty, None, "IOC", "STOP", p.stop_attempt, max_slip=cap)

    # ------------------------------------------------------------ reversal
    def _check_reversal(self, p: Position, s: TradeIntent) -> None:
        if p.stage != "TP_RESTING":
            return
        now = self.clock.now_ms()
        c = self.c.reversal
        age = (now - p.opened_ts) / 1000
        st = self.store.states.get(p.coin)
        opposing = s.side == -p.side and s.e_gross_bps >= c.min_opposing_gross_bps
        lost = (age > c.support_lost_age_s and st is not None and self._pnl_bps(p, st) < 0
                and s.side == p.side and s.e_gross_bps <= 0)
        if (opposing or lost) and age >= c.min_age_s:
            if p.rev_count and now - p.rev_last_ts > 5000:
                p.rev_count = 0
            p.rev_count += 1
            if p.rev_count == 1:
                p.rev_last_ts = now
            elif now - p.rev_last_ts >= c.persist_ms:
                step = "IMPROVE" if (opposing and s.e_net_bps >= s.threshold_bps) else "PASSIVE"
                self._start_ladder(p, "REVERSAL", step=step)
        else:
            p.rev_count = 0

    # ------------------------------------------------------------ ladder
    def _start_ladder(self, p: Position, cause: str, step: str = "PASSIVE") -> None:
        if p.stage in ("LADDER", "STOP", "CLOSED"):
            if p.stage == "LADDER" and cause == "FLATTEN" and p.ladder_cause != "FLATTEN":
                p.ladder_cause = "FLATTEN"
            return
        p.stage = "LADDER"
        p.ladder_cause = cause
        if cause != "TP_CROSS":
            p.exit_reason = p.exit_reason or ("NEWS" if cause == "NEWS" else cause)
        self._cancel(p, p.tp_cloid)
        p.tp_cloid = None
        lc = self.c.ladder
        key = cause if cause in ("TIME", "REVERSAL", "NEWS", "FLATTEN") else "TIME"
        timing = lc[key]
        if step == "PASSIVE" and timing.passive_s <= 0:
            step = "IMPROVE"
        self._ladder_step(p, step)

    def _ladder_step(self, p: Position, step: str) -> None:
        st = self.store.states.get(p.coin)
        now = self.clock.now_ms()
        self._cancel(p, p.ladder_cloid)
        p.ladder_cloid = None
        p.ladder_step = step
        p.ladder_started = now
        p.ladder_reprices = 0
        if st is None or st.bid <= 0:
            return
        exit_side = -p.side
        if step == "IMPROVE" and (st.ask - st.bid) < 2 * st.tick - EPS:
            step = p.ladder_step = "TAKER"
        if step == "IMPROVE" and p.ladder_cause == "FLATTEN" and self._pnl_bps(p, st) < 0:
            step = p.ladder_step = "TAKER"
        p.ladder_seq += 1
        if step == "PASSIVE":
            px = st.ask if exit_side < 0 else st.bid
            p.ladder_cloid = self._send(p, "X", exit_side, p.qty, px, "ALO", "EXIT", p.ladder_seq)
        elif step == "IMPROVE":
            px = (st.ask - st.tick) if exit_side < 0 else (st.bid + st.tick)
            px = st.spec.round_px(px, exit_side, passive=True)
            p.ladder_cloid = self._send(p, "X", exit_side, p.qty, px, "ALO", "EXIT", p.ladder_seq)
        else:
            caps = list(self.c.ladder.taker_caps_bps)
            cap = caps[min(p.ladder_reprices, len(caps) - 1)]
            p.ladder_cloid = self._send(p, "X", exit_side, p.qty, None, "IOC", "EXIT", p.ladder_seq, max_slip=cap)

    def _ladder_tick(self, p: Position, now: int) -> None:
        lc = self.c.ladder
        key = p.ladder_cause if p.ladder_cause in ("TIME", "REVERSAL", "NEWS", "FLATTEN") else "TIME"
        timing = lc[key]
        el = (now - p.ladder_started) / 1000
        st = self.store.states.get(p.coin)
        if p.ladder_step == "PASSIVE":
            if el >= timing.passive_s:
                self._ladder_step(p, "IMPROVE" if timing.improve_s > 0 else "TAKER")
            elif st and p.ladder_cloid and now - p.ladder_last_reprice >= lc.passive_reprice_ms \
                    and p.ladder_reprices < lc.passive_max_reprices:
                want = st.ask if p.side > 0 else st.bid
                # follow the touch (resend at the new touch)
                p.ladder_reprices += 1
                p.ladder_last_reprice = now
                self._cancel(p, p.ladder_cloid)
                p.ladder_seq += 1
                p.ladder_cloid = self._send(p, "X", -p.side, p.qty, want, "ALO", "EXIT", p.ladder_seq)
        elif p.ladder_step == "IMPROVE":
            if el >= timing.improve_s:
                self._ladder_step(p, "TAKER")
        elif p.ladder_step == "TAKER":
            if p.ladder_cloid is None and p.qty > 0 and now - p.ladder_started >= lc.taker_retry_ms:
                p.ladder_reprices += 1
                p.ladder_started = now
                caps = list(lc.taker_caps_bps)
                if p.ladder_reprices >= len(caps) - 1:
                    self.log.error("exit ladder slippage escalation on %s", p.coin)
                cap = caps[min(p.ladder_reprices, len(caps) - 1)]
                p.ladder_seq += 1
                p.ladder_cloid = self._send(p, "X", -p.side, p.qty, None, "IOC", "EXIT", p.ladder_seq, max_slip=cap)

    # ------------------------------------------------------------ halts and risk
    def _on_intel(self, m: IntelScore) -> None:
        now = self.clock.now_ms()
        self.coin_halts = {}
        self.global_halt_until = 0
        for h in m.halts:
            if h.until_ts <= now:
                continue
            if h.scope == "COIN" and h.coin:
                prev = self.coin_halts.get(h.coin)
                if not prev or h.mode == "FLATTEN":
                    self.coin_halts[h.coin] = (h.mode, h.until_ts)
            elif h.scope == "GLOBAL" and not h.scheduled:
                self.global_halt_until = max(self.global_halt_until, h.until_ts)

    def _timer(self) -> None:
        now = self.clock.now_ms()
        rs = self.risk
        flatten_coins = set(rs.flatten_coins) if rs else set()
        global_flatten = bool(rs and rs.state == "FLATTEN")
        halted = bool(rs and rs.state == "HALTED")
        for pid in list(self.by_coin.values()):
            p = self.positions.get(pid)
            if p is None or p.stage == "CLOSED":
                continue
            st = self.store.states.get(p.coin)
            if global_flatten or p.coin in flatten_coins or self.coin_halts.get(p.coin, ("",))[0] == "FLATTEN":
                if p.stage != "STOP":
                    self._start_ladder(p, "FLATTEN", step="IMPROVE")
            if self.coin_halts.get(p.coin, ("",))[0] == "HALT_NEW":
                p.deadline_ts = min(p.deadline_ts, now + int(self.c.news_halt.max_remaining_s * 1000))
                tight = self.c.news_halt.sl_frac * p.sl_bps
                self._tighten(p, p.entry.vwap * (1 - p.side * tight / 1e4))
                if p.stage == "TP_RESTING" and now >= p.deadline_ts:
                    self._start_ladder(p, "NEWS")
            if halted:
                p.deadline_ts = min(p.deadline_ts, now + int(self.c.risk_halt_max_remaining_s * 1000))
            if st and st.board_get("cascade", now, 30_000):
                p.deadline_ts = min(p.deadline_ts, now + int(self.c.cascade_max_remaining_s * 1000))
            if p.stage == "TP_RESTING":
                if now >= p.deadline_ts:
                    self._start_ladder(p, "TIME")
                else:
                    self._tp_decay(p, now)
                    if p.tp_cloid is None and p.qty > 0 and now - p.tp_last_reprice > 1000:
                        self._place_or_resize_tp(p)
            elif p.stage == "LADDER":
                self._ladder_tick(p, now)
            elif p.stage == "STOP":
                if p.qty > 0 and now - p.stop_last_send >= self.c.stop.retry_ms and not any(
                        ":S:" in c for c in p.open_exit_orders):
                    self._send_stop(p)
            if st:
                self._on_quote(p)

    def _tp_decay(self, p: Position, now: int) -> None:
        c = self.c.tp_decay
        hold_ms = p.max_hold_s * 1000
        el = now - p.opened_ts
        if hold_ms <= 0 or el < c.start_frac_hold * hold_ms or now - p.tp_last_reprice < c.reprice_min_s * 1000:
            return
        frac = min(1.0, (el - c.start_frac_hold * hold_ms) / ((1 - c.start_frac_hold) * hold_ms))
        base = p.tp0_bps or p.tp_bps
        target = base - frac * (base - c.floor_bps) if base > c.floor_bps else base
        st = self.store.states.get(p.coin)
        if not st:
            return
        px = st.spec.round_px(p.entry.vwap * (1 + p.side * target / 1e4), -p.side, passive=True)
        if abs(px - p.tp_px) >= st.spec.tick(px) - EPS:
            if not p.tp0_bps:
                p.tp0_bps = p.tp_bps
            p.tp_bps = target
            self._place_or_resize_tp(p)

    # ------------------------------------------------------------ close
    def _close(self, p: Position) -> None:
        now = self.clock.now_ms()
        p.stage = "CLOSED"
        for cid in list(p.open_exit_orders):
            self._cancel(p, cid)
        e, x = p.entry, p.exit
        qty = min(e.qty, x.qty) if x.qty > 0 else e.qty
        n_usd = e.vwap * e.qty
        gross = p.side * (x.vwap - e.vwap) * qty
        fees = e.fees + x.fees
        net = gross - fees + p.funding
        bps = lambda v: v / n_usd * 1e4 if n_usd > 0 else 0.0
        it = p.intent
        rt = RoundTrip(
            position_id=p.pid, intent_id=it.id if it else p.pid.split("#")[0], coin=p.coin, side=p.side,
            qty=e.qty, entry_vwap=e.vwap, exit_vwap=x.vwap, notional_usd=n_usd, open_ts=p.opened_ts,
            close_ts=now, hold_s=(now - p.opened_ts) / 1000, gross_bps=bps(gross), fees_bps=bps(fees),
            funding_bps=bps(p.funding), net_bps=bps(net), gross_usd=gross, fees_usd=fees,
            funding_usd=p.funding, net_usd=net, mfe_bps=max(p.mfe_bps, 0.0), mae_bps=min(p.mae_bps, 0.0),
            entry_liquidity=e.liquidity, exit_liquidity=x.liquidity, exit_reason=p.exit_reason or "OTHER",
            entry_tactic=p.entry_tactic, regime=it.regime if it else "", dominant_family=it.dominant_family if it else "",
            e_gross_bps=it.e_gross_bps if it else 0.0, e_net_bps=it.e_net_bps if it else 0.0,
            threshold_bps=it.threshold_bps if it else 0.0, explore=it.explore if it else False,
            pess_entry_confirmed=e.pess_all and e.maker_qty > 0 or e.liquidity == "TAKER",
            pess_exit_confirmed=(x.pess_all if x.maker_qty > 0 else None),
            contributions=it.contributions if it else ())
        self.publish("roundtrip", rt)
        self._publish(p)
        self.by_coin.pop(p.coin, None)
        self.positions.pop(p.pid, None)
        self.closed += 1
        # cancel any still-working entry orders for this intent
        if it:
            self.publish("position.closed", {"coin": p.coin, "intent_id": it.id, "reason": rt.exit_reason})

    # ------------------------------------------------------------ reconciliation
    def _reconcile(self) -> None:
        broker = self.ctx.services.get("broker")
        if broker is None:
            return
        snap = broker.snapshot()
        now = self.clock.now_ms()
        bpos = snap["positions"]
        mismatch = False
        for coin, (szi, avg) in bpos.items():
            pid = self.by_coin.get(coin)
            if pid is None:
                # orphan at the broker: adopt and exit
                mismatch = True
                side = 1 if szi > 0 else -1
                p = Position(f"RECON-{coin}-{now}", coin, side, None, now, 6.0, self.c.recon.orphan_sl_bps, 0)
                p.entry.qty, p.entry.cost = abs(szi), abs(szi) * avg
                p.deadline_ts = now
                p.exit_reason = "RECON"
                self.positions[p.pid] = p
                self.by_coin[coin] = p.pid
                self._set_levels(p)
                self.log.warning("reconcile: adopted orphan position %s %.6g", coin, szi)
            else:
                p = self.positions[pid]
                local = p.side * p.qty
                if abs(local - szi) > self._lot(coin) * 1.5 and p.stage != "STOP":
                    # in-flight fills can explain small, transient differences; adopt persistent ones
                    mismatch = True
                    self.log.warning("reconcile: qty mismatch %s local=%.6g broker=%.6g", coin, local, szi)
        for coin, pid in list(self.by_coin.items()):
            if coin not in bpos:
                p = self.positions[pid]
                if p.qty > 0 and now - p.opened_ts > 5000 and not p.open_exit_orders:
                    mismatch = True
                    self.log.warning("reconcile: local position %s but broker flat; closing locally", coin)
                    p.exit_reason = "RECON"
                    p.exit.qty = p.entry.qty
                    p.exit.cost = p.exit.qty * p.entry.vwap
                    self._close(p)
        if mismatch:
            self.recon_mismatch.append(now)
            self.clean_passes = 0
            self.recon_ok = False
        else:
            self.clean_passes += 1
            if self.clean_passes >= self.c.recon.clean_passes:
                self.recon_ok = True
        while self.recon_mismatch and now - self.recon_mismatch[0] > 60_000:
            self.recon_mismatch.popleft()

    # ------------------------------------------------------------ publish
    def _publish(self, p: Position) -> None:
        st = self.store.states.get(p.coin)
        u = self._pnl_bps(p, st) if st else 0.0
        self.publish("position", PositionState(
            p.pid, p.coin, p.side, p.qty, p.entry.vwap, p.entry.vwap * p.qty, p.opened_ts, self.clock.now_ms(),
            "CLOSED" if p.stage == "CLOSED" else ("EXITING" if p.stage in ("LADDER", "STOP") else "OPEN"),
            p.ladder_step or p.stage, p.tp_px, p.stop_px, p.deadline_ts, u, p.mfe_bps, p.mae_bps,
            p.intent.id if p.intent else p.pid, self.recon_ok and len(self.recon_mismatch) < self.c.recon.mismatch_trip_count_60s))

    def _publish_all(self) -> None:
        for pid in list(self.by_coin.values()):
            p = self.positions.get(pid)
            if p:
                self._publish(p)

    def status(self) -> dict[str, Any]:
        return {"open": len(self.by_coin), "closed": self.closed, "recon_ok": self.recon_ok,
                "stages": {p.coin: p.stage for p in self.positions.values()}}
