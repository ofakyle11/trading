"""RiskManager: frozen limits, 20 pre-trade checks, circuit breakers, state machine.

Limits come from config at start and are hashed; no bus message can change
them. LLM-derived inputs can only tighten. Reduce-only exits never pass
through here and are never blocked.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict, deque
from typing import Any

from ..core.agent import BaseAgent
from ..core.bus import Overflow
from ..core.models import (AccountState, CoinHalt, ExecStats, IntelScore, PositionState, RegimeState, RiskDecision,
                           RiskState, RoundTrip, TradeIntent)

ORDER = {"NORMAL": 0, "REDUCED": 1, "HALTED": 2, "FLATTEN": 3}


class RiskManager(BaseAgent):
    name = "Risk"
    critical = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.L = self.cfg.risk
        self.limits_hash = hashlib.sha256(json.dumps(self.L.to_dict(), sort_keys=True).encode()).hexdigest()[:16]
        self.store = ctx.market
        self.rstate = "NORMAL"
        self.since = self.clock.now_ms()
        self.reasons: tuple[str, ...] = ()
        self.terminal = False
        self.sticky_reduced = False
        self.halt_until = 0
        self.seq = 0
        self.seen: deque[str] = deque(maxlen=20_000)
        self.seen_set: set[str] = set()
        # exposure
        self.positions: dict[str, PositionState] = {}
        self.working: dict[str, tuple[str, int, float]] = {}   # intent_id -> (coin, side, notional)
        self.working_ts: dict[str, int] = {}
        self.account: AccountState | None = None
        self.peak = self.cfg.account.initial_capital_usd
        # breakers
        self.rt_hist: deque[tuple[int, float]] = deque()      # (ts, net_usd)
        self.eq_hist: deque[tuple[int, float]] = deque()      # (ts, equity) for 15-min pnl
        self.day = None
        self.day_start_eq = self.cfg.account.initial_capital_usd
        self.loss_streak = 0
        self.coin_streak: dict[str, int] = defaultdict(int)
        self.cooldowns: dict[tuple[str, int], int] = {}       # (coin, side or 0) -> until
        self.coin_entries: dict[str, deque] = defaultdict(deque)
        self.all_entries: deque[int] = deque()
        self.exec: ExecStats | None = None
        self.intel: IntelScore | None = None
        self.regime: RegimeState | None = None
        self.flatten_coins: set[str] = set()
        self.recon_bad_since = 0
        self.breaker_until: dict[str, int] = {}
        self.decisions = defaultdict(int)
        self.state_log: list[tuple[int, str, tuple]] = []
        self.taker_slips: deque[float] = deque(maxlen=self.L.breakers.taker_slip_bps.window)

    async def on_start(self) -> None:
        self.sub = self.bus.subscribe(["intent", "position", "roundtrip", "account", "exec.stats", "intel.score",
                                       "regime", "position.closed", "fill", "control", "order.update"],
                                      name="risk", maxsize=50_000, overflow=Overflow.HALT, critical=True)
        self.every(self.L.heartbeat_s, self._tick, "tick")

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

    # ------------------------------------------------------------ inputs
    def _handle(self, topic: str, m: Any) -> None:
        if topic == "intent":
            if m.kind == "ENTRY":
                self._decide(m)
        elif topic == "position":
            if m.status == "CLOSED":
                self.positions.pop(m.coin, None)
            else:
                self.positions[m.coin] = m
                self.working.pop(m.intent_id, None)
        elif topic == "position.closed":
            self.working.pop(m.get("intent_id", ""), None)
        elif topic == "order.update":
            parts = m.cloid.split(":")
            if len(parts) > 1 and parts[1] == "E" and m.status in ("REJECTED", "CANCELED", "EXPIRED") \
                    and m.filled_qty <= 0:
                self.working.pop(parts[0], None)
                self.working_ts.pop(parts[0], None)
        elif topic == "roundtrip":
            self._on_roundtrip(m)
        elif topic == "account":
            self.account = m
        elif topic == "exec.stats":
            self.exec = m
        elif topic == "intel.score":
            self.intel = m
        elif topic == "regime":
            self.regime = m
        elif topic == "fill":
            if m.kind == "TRADE" and m.liquidity == "TAKER" and m.role in ("STOP", "EXIT", "FLATTEN") and m.mid_at_fill > 0:
                st = self.store.states.get(m.coin)
                if st:
                    half = st.half_spread_bps
                    slip = m.side * (m.price - m.mid_at_fill) / m.mid_at_fill * 1e4 - half
                    self.taker_slips.append(max(slip, 0.0))
        elif topic == "control":
            if m.kind == "INCIDENT" and m.payload.get("severity") == "critical":
                self._escalate("HALTED", f"incident:{m.reason}", until=self.clock.now_ms() + 300_000)
            elif m.kind == "FLATTEN":
                self._escalate("FLATTEN", f"operator:{m.reason}")
            elif m.kind == "PAUSE":
                self._escalate("HALTED", "operator_pause", until=10**15)
            elif m.kind == "RESUME" and not self.terminal:
                self.halt_until = 0
                self.breaker_until.pop("operator_pause", None)

    def _on_roundtrip(self, rt: RoundTrip) -> None:
        now = self.clock.now_ms()
        self.rt_hist.append((now, rt.net_usd))
        L = self.L
        if rt.net_usd < 0:
            self.loss_streak += 1
            self.coin_streak[rt.coin] += 1
        else:
            self.loss_streak = 0
            self.coin_streak[rt.coin] = 0
        cd = L.cooldown_any_s
        if rt.exit_reason == "TIME":
            cd = max(cd, L.cooldown_time_s)
        self.cooldowns[(rt.coin, 0)] = max(self.cooldowns.get((rt.coin, 0), 0), now + int(cd * 1000))
        if rt.exit_reason in ("STOP", "TRAIL"):
            self.cooldowns[(rt.coin, 0)] = max(self.cooldowns[(rt.coin, 0)], now + int(L.cooldown_stop_s * 1000))
            self.cooldowns[(rt.coin, rt.side)] = now + int(L.cooldown_stop_same_side_s * 1000)
        if self.coin_streak[rt.coin] >= 3:
            self.cooldowns[(rt.coin, 0)] = now + int(L.cooldown_streak3_s * 1000)
            self.coin_streak[rt.coin] = 0

    # ------------------------------------------------------------ helpers
    def _equity(self) -> float:
        return self.account.equity_liq if self.account else self.cfg.account.initial_capital_usd

    def _exposure(self) -> tuple[float, float, float, dict[str, float]]:
        gross = net = beta_net = 0.0
        per_coin: dict[str, float] = defaultdict(float)
        lo, hi = self.L.beta_clamp
        for coin, p in self.positions.items():
            v = p.side * p.qty * (self.store.states[coin].mid if coin in self.store.states else p.entry_vwap)
            per_coin[coin] += v
        for _, (coin, side, notional) in self.working.items():
            per_coin[coin] += side * notional
        for coin, v in per_coin.items():
            gross += abs(v)
            net += v
            beta_net += v * min(hi, max(lo, self._beta(coin)))
        return gross, net, beta_net, per_coin

    def _beta(self, coin: str) -> float:
        if coin == "BTC":
            return 1.0
        if self.regime and coin in self.regime.coins:
            b = self.regime.coins[coin].beta_btc
            if b > 0:
                return b
        st = self.store.states.get(coin)
        if st:
            v = st.board_get("beta_btc", self.clock.now_ms(), 600_000)
            # LeadLag writes {"beta", "rho", "lag"}, RegimeAnalyst writes a bare float
            b = v.get("beta") if isinstance(v, dict) else v
            if isinstance(b, (int, float)) and math.isfinite(b) and b > 0:
                return float(b)
        return 1.0

    def _halted_coin(self, coin: str, now: int) -> bool:
        # SentimentAnalyst only lists calendar halts once their window has started
        if self.intel:
            for h in self.intel.halts:
                if h.until_ts > now and (h.scope == "GLOBAL" or h.coin == coin):
                    return True
        return False

    def _rate_count(self, dq: deque, now: int, window_ms: int) -> int:
        while dq and now - dq[0] > 3_600_000:
            dq.popleft()
        return sum(1 for t in dq if now - t <= window_ms)

    # ------------------------------------------------------------ decision
    def _decide(self, it: TradeIntent) -> None:
        now = self.clock.now_ms()
        L = self.L
        fails: list[str] = []
        notional = it.notional_usd
        st = self.store.states.get(it.coin)

        def scale_to(cap: float) -> bool:
            nonlocal notional
            if cap >= notional:
                return True
            if cap >= L.min_scaled_notional_usd:
                notional = cap
                return True
            return False

        if it.id in self.seen_set:
            return self._publish_decision(it, False, notional, ("dup_intent",))
        self.seen.append(it.id)
        self.seen_set.add(it.id)
        if len(self.seen_set) > 25_000:
            self.seen_set = set(self.seen)
        state = self.effective_state(now)
        if state not in ("NORMAL", "REDUCED"):
            fails.append("state")
        if now - it.ts > L.max_intent_age_ms:
            fails.append("stale_intent")
        if st is None or st.mid <= 0 or st.status != "OK":
            fails.append("stale_data")
        else:
            exch = self.ctx.services.get("exch_time")
            enow = exch.now() if exch else now
            if enow - st.bbo_ts > L.stale_bbo_ms and enow - st.book_ts > L.stale_bbo_ms:
                fails.append("stale_data")
            elif enow - st.book_ts > L.stale_book_ms:
                fails.append("stale_data")
            elif st.ctx is None or now - st.ctx.ts > L.stale_ctx_s * 1000:
                fails.append("stale_data")
        if self._halted_coin(it.coin, now):
            fails.append("news_halt")
        # funding window
        t_to_hour = 3600 - (now / 1000) % 3600
        t_since = (now / 1000) % 3600
        if t_to_hour <= L.funding_block_all_s or t_since <= L.funding_block_all_s:
            fails.append("funding_window")
        elif st and st.ctx and (t_to_hour <= L.funding_pre_s or t_since <= L.funding_post_s):
            f_bps = st.ctx.funding_hr * 1e4
            if abs(f_bps) >= L.funding_min_abs_bps_h and (it.side > 0) == (f_bps > 0):
                fails.append("funding_window")
        if st and st.mid > 0:
            if abs(st.mid / it.ref_mid - 1) * 1e4 > L.price_sanity_bps:
                fails.append("price_sanity")
            sp = st.spread_bps
            med1h = st.spread_1h.median() if len(st.spread_1h) else sp
            if sp > min(L.spread_max_bps, L.spread_median_mult * max(med1h, 0.05)) or sp > L.spread_max_frac_of_tp * it.tp_bps:
                fails.append("spread")
            if st.sig(60) > L.vol_max_sigma_1m_bps:
                fails.append("vol")
            cr = self.regime.coins.get(it.coin) if self.regime else None
            if cr and (cr.vol_ratio > L.vol_max_ratio or (cr.regime == "HIGH_VOL_EVENT" and cr.confidence >= L.hv_block_conf)):
                if "vol" not in fails:
                    fails.append("vol")
            depth = st.depth_usd(-it.side, L.depth_window_bps, full=bool(st.full_bids)) or st.depth_usd(-it.side, L.depth_window_bps)
            if not scale_to(depth / L.depth_min_mult):
                fails.append("depth")
        if not (it.e_net_bps >= L.min_e_net_bps or it.explore):
            fails.append("edge_sanity")
        if not (4.5 - 1e-9 <= it.tp_bps <= 40 + 1e-9 and 4 <= it.sl_bps <= 40 and 10 <= it.max_hold_s <= 300 and 50 - 1e-9 <= it.notional_usd <= 400 + 1e-9):
            fails.append("edge_sanity")
        if self.cooldowns.get((it.coin, 0), 0) > now or self.cooldowns.get((it.coin, it.side), 0) > now:
            fails.append("cooldown")
        cq = self.coin_entries[it.coin]
        if self._rate_count(cq, now, 60_000) >= L.coin_per_min or self._rate_count(cq, now, 3_600_000) >= L.coin_per_h:
            fails.append("coin_rate")
        if self._rate_count(self.all_entries, now, 60_000) >= L.global_per_min or \
                self._rate_count(self.all_entries, now, 3_600_000) >= L.global_per_h:
            fails.append("global_rate")
        gross, net, beta_net, per_coin = self._exposure()
        if not scale_to(L.coin_cap_usd - abs(per_coin.get(it.coin, 0.0))):
            fails.append("coin_cap")
        # safety: an entry never acked as filled within 30 s is no longer working
        for iid in [k for k, t in self.working_ts.items() if now - t > 30_000]:
            self.working_ts.pop(iid, None)
            self.working.pop(iid, None)
        maxpos = L.max_positions_reduced if state == "REDUCED" else L.max_positions_normal
        n_open = len(set(self.positions) | {c for c, _, _ in self.working.values()})
        same = sum(1 for p in self.positions.values() if p.side == it.side) + sum(
            1 for _, s, _ in self.working.values() if s == it.side)
        if n_open >= maxpos or same >= L.max_same_side or it.coin in self.positions:
            fails.append("max_positions")
        if not scale_to(L.max_gross_usd - gross):
            fails.append("gross")
        if abs(net + it.side * notional) > L.max_net_usd and abs(net + it.side * notional) > abs(net):
            if not scale_to(max(0.0, L.max_net_usd - it.side * net) if it.side * net >= 0 else notional):
                fails.append("net")
        b = min(L.beta_clamp[1], max(L.beta_clamp[0], self._beta(it.coin)))
        if abs(beta_net + b * it.side * notional) > L.max_beta_net_usd and abs(beta_net + b * it.side * notional) > abs(beta_net):
            room = (L.max_beta_net_usd - it.side * beta_net) / b
            if not scale_to(room):
                fails.append("beta_net")
        eq = self._equity()
        if eq <= 0 or (gross + notional) / eq > self.cfg.account.max_total_leverage:
            fails.append("leverage")
        if state == "REDUCED":
            notional = max(L.min_scaled_notional_usd, notional * L.reduced_size_mult)
        approved = not fails
        if approved:
            cq.append(now)
            self.all_entries.append(now)
            self.working[it.id] = (it.coin, it.side, notional)
            self.working_ts[it.id] = now
        self._publish_decision(it, approved, notional, tuple(dict.fromkeys(fails)))

    def _publish_decision(self, it: TradeIntent, ok: bool, notional: float, fails: tuple) -> None:
        self.decisions["approved" if ok else (fails[0] if fails else "rejected")] += 1
        self.publish("intent.decision", RiskDecision(it.id, self.clock.now_ms(), ok, notional,
                                                     "OK" if ok else fails[0], fails, self.rstate, it))

    # ------------------------------------------------------------ breakers / state
    def effective_state(self, now: int) -> str:
        return self.rstate

    def _escalate(self, target: str, reason: str, until: int = 0, terminal: bool = False) -> None:
        now = self.clock.now_ms()
        if terminal:
            self.terminal = True
        if until:
            self.breaker_until[reason] = max(self.breaker_until.get(reason, 0), until)
        if ORDER[target] > ORDER[self.rstate]:
            self._set(target, (reason,))
        elif reason not in self.reasons:
            self.reasons = self.reasons + (reason,)

    def _set(self, s: str, reasons: tuple) -> None:
        now = self.clock.now_ms()
        if s != self.rstate:
            self.log.warning("risk state %s -> %s (%s)", self.rstate, s, ", ".join(reasons))
            self.state_log.append((now, s, reasons))
            self.rstate = s
            self.since = now
            if s == "FLATTEN":
                self.flatten_started = now
        self.reasons = reasons
        self._publish_state()

    def _tick(self) -> None:
        now = self.clock.now_ms()
        L, B = self.L, self.L.breakers
        eq = self._equity()
        self.peak = max(self.peak, eq)
        self.eq_hist.append((now, eq))
        while self.eq_hist and now - self.eq_hist[0][0] > 900_000:
            self.eq_hist.popleft()
        day = time.strftime("%Y%m%d", time.gmtime(now / 1000))
        if day != self.day:
            self.day = day
            self.day_start_eq = eq
        pnl15 = eq - self.eq_hist[0][1]
        pnl_day = eq - self.day_start_eq
        dd = eq - self.peak
        soft: list[str] = []
        hard: list[tuple[str, str, int, bool]] = []   # (target, reason, until, terminal)
        if pnl15 <= B.pnl_15m_usd.hard:
            hard.append(("HALTED", "pnl_15m", now + B.pnl_15m_usd.halt_s * 1000, False))
        elif pnl15 <= B.pnl_15m_usd.soft:
            soft.append("pnl_15m")
        if pnl_day <= B.pnl_day_usd.hard:
            hard.append(("FLATTEN", "pnl_day", 0, True))
        elif pnl_day <= B.pnl_day_usd.soft:
            self.sticky_reduced = True
            soft.append("pnl_day")
        if dd <= B.drawdown_usd.hard:
            hard.append(("HALTED", "drawdown", now + B.drawdown_usd.halt_s * 1000, False))
            self.sticky_reduced = True
        elif dd <= B.drawdown_usd.soft:
            soft.append("drawdown")
        if eq <= B.equity_floor_usd:
            hard.append(("FLATTEN", "equity_floor", 0, True))
        if self.loss_streak >= B.loss_streak.hard:
            hard.append(("HALTED", "loss_streak", now + B.loss_streak.halt_s * 1000, False))
            self.loss_streak = 0
        elif self.loss_streak >= B.loss_streak.soft:
            self.breaker_until["loss_streak_soft"] = now + B.loss_streak.soft_s * 1000
        if self.breaker_until.get("loss_streak_soft", 0) > now:
            soft.append("loss_streak")
        ex = self.exec
        if ex:
            fr = ex.entry_fill_ratio_50
            if fr >= 0:
                if fr < B.fill_ratio.hard_low:
                    hard.append(("HALTED", "fill_ratio", now + B.fill_ratio.halt_s * 1000, False))
                elif fr < B.fill_ratio.low or fr > B.fill_ratio.high:
                    soft.append("fill_ratio")
            mk = ex.entry_markout5_50
            if mk == mk and mk != 0.0:
                if mk < B.entry_markout_5s_bps.hard:
                    hard.append(("HALTED", "entry_markout", now + B.entry_markout_5s_bps.halt_s * 1000, False))
                elif mk < B.entry_markout_5s_bps.soft:
                    soft.append("entry_markout")
            rr = ex.reject_ratio_50
            if rr >= 0:
                if rr > B.reject_ratio.hard:
                    hard.append(("HALTED", "reject_ratio", now + B.reject_ratio.halt_s * 1000, False))
                elif rr > B.reject_ratio.soft:
                    soft.append("reject_ratio")
        if self.taker_slips:
            mean = sum(self.taker_slips) / len(self.taker_slips)
            if mean > B.taker_slip_bps.hard or max(self.taker_slips) > B.taker_slip_bps.hard_single:
                hard.append(("HALTED", "taker_slip", now + B.taker_slip_bps.halt_s * 1000, False))
                self.taker_slips.clear()
            elif mean > B.taker_slip_bps.soft:
                soft.append("taker_slip")
        uni = [c for c in self.store.universe if c in self.store.states]
        if uni:
            sf = sum(1 for c in uni if self.store.states[c].status == "STALE") / len(uni)
            if sf > B.stale_frac.hard:
                hard.append(("HALTED", "stale_data", now + 10_000, False))
            elif sf > B.stale_frac.soft:
                soft.append("stale_data")
        lag = self.ctx.services.get("looplag")
        if lag:
            p99 = lag.p99()
            if p99 > B.loop_lag_ms.hard:
                hard.append(("HALTED", "loop_lag", now + 10_000, False))
            elif p99 > B.loop_lag_ms.soft:
                soft.append("loop_lag")
        recon_bad = any(not p.recon_ok for p in self.positions.values())
        if recon_bad:
            self.recon_bad_since = self.recon_bad_since or now
            hard.append(("HALTED", "recon", now + 10_000, False))
            if now - self.recon_bad_since > B.recon_flatten_after_s * 1000:
                hard.append(("FLATTEN", "recon_unresolved", 0, False))
        else:
            self.recon_bad_since = 0
        if self.intel:
            for h in self.intel.halts:
                if h.scope == "GLOBAL" and h.until_ts > now and not h.scheduled:
                    hard.append(("FLATTEN" if h.mode == "FLATTEN" else "HALTED", f"news:{h.reason[:40]}", h.until_ts, False))
            self.flatten_coins = {h.coin for h in self.intel.halts
                                  if h.scope == "COIN" and h.mode == "FLATTEN" and h.until_ts > now and h.coin}
        for target, reason, until, term in hard:
            self._escalate(target, reason, until, term)
        # de-escalation (one level at a time)
        active_halts = {k: v for k, v in self.breaker_until.items() if v > now and k != "loss_streak_soft"}
        if self.rstate == "FLATTEN" and not self.terminal:
            if not self.positions and now - self.since > 3000:
                self.breaker_until["post_flatten"] = now + L.flatten_post_halt_s * 1000
                self._set("HALTED", ("post_flatten",))
        elif self.rstate == "HALTED" and not hard and not active_halts:
            self._set("REDUCED", ("recovering",))
        elif self.rstate == "REDUCED" and not soft and not hard and not self.sticky_reduced \
                and now - self.since >= L.reduced_min_dwell_s * 1000:
            self._set("NORMAL", ())
        elif self.rstate == "NORMAL" and soft:
            self._set("REDUCED", tuple(soft))
        if self.rstate == "REDUCED" and soft:
            self.reasons = tuple(dict.fromkeys(self.reasons + tuple(soft)))
        self._publish_state(pnl15, pnl_day, dd)

    def _publish_state(self, pnl15: float = 0.0, pnl_day: float = 0.0, dd: float = 0.0) -> None:
        now = self.clock.now_ms()
        self.seq += 1
        L = self.L
        gross, net, beta_net, _ = self._exposure()
        halts = {}
        for (coin, side), until in self.cooldowns.items():
            if until > now and side == 0:
                halts[coin] = CoinHalt("COOLDOWN", until, "cooldown")
        if self.intel:
            for h in self.intel.halts:
                if h.scope == "COIN" and h.coin and h.until_ts > now:
                    halts[h.coin] = CoinHalt(h.mode, h.until_ts, h.reason[:60])
        reduced = self.rstate == "REDUCED"
        gh = max([v for k, v in self.breaker_until.items() if v > now] or [0])
        self.publish("risk.state", RiskState(
            now, self.seq, self.rstate, self.since, self.reasons, self.terminal,
            L.reduced_size_mult if reduced else (0.0 if self.rstate in ("HALTED", "FLATTEN") else 1.0),
            L.max_positions_reduced if reduced else L.max_positions_normal,
            L.reduced_threshold_addon_bps if reduced else 0.0, halts, gh, tuple(sorted(self.flatten_coins)),
            self._equity(), self.peak, pnl15, pnl_day, dd, self.loss_streak, gross, net, beta_net,
            len(self.positions), self.limits_hash))

    def status(self) -> dict[str, Any]:
        return {"state": self.rstate, "reasons": list(self.reasons), "terminal": self.terminal,
                "decisions": dict(self.decisions), "working": len(self.working), "positions": len(self.positions)}


def effective_risk_state(rs: RiskState | None, now_ms: int, stale_s: float = 3.0) -> str:
    """Consumers fail closed: missing or stale risk.state means HALTED."""
    if rs is None or now_ms - rs.ts > stale_s * 1000:
        return "HALTED"
    return rs.state
