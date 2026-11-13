"""SignalAggregator: many overlapping signals -> expected net edge -> TradeIntent.

Per coin: decay live signals, rank-normalise strength per strategy, combine
within a family with diminishing coefficients and across families by sign,
apply news / trend / regime / crowding context, cap by plausibility, subtract
expected costs (fees, adverse selection, taker-exit share, slippage), check the
two-barrier expectancy, size, and emit ENTRY when E_net clears the adaptive
threshold. Coins with a working entry or a position get SCORE messages that
execution and position management use for decay and reversal exits.

The rate controller holds the trade rate inside a band; theta may go down to
threshold_floor_bps (negative in the learning profile). One admission rule: a
candidate trades if E_net >= theta. Admitted trades with E_net below
risk.min_e_net_bps are tagged explore=True; they skip the barrier check, are
admitted by the allocator's Thompson draw, and trade at base notional.

Self-learning hooks (ctx.services, all optional; learn.enabled false or a
missing service falls back to the plain formulas):
  edgebook  - per-signal predicted edge replaces min(edge, cap) * kappa
  allocator - Thompson admission of explore trades, size ladder for proven cells
  exits     - exit profile (tp/sl/hold multipliers) per ENTRY intent
  lab       - live per-strategy net results for rollback
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any

from ..core.agent import BaseAgent
from ..core.bus import Overflow
from ..core.ids import ids
from ..core.models import (Contribution, ExecStats, IntelScore, PerfWeights, PositionState, RegimeState,
                           RiskDecision, RiskState, RoundTrip, Signal, TradeIntent)
from ..data.indicators import RollingQuantile, clip
from ..learn.edgebook import cell_key, trend_rel
from ..learn.exits import PROFILES
from .risk import effective_risk_state

INTENT_MEMORY = 5000       # intent_id -> learning context for roundtrip attribution
CELL_MEMORY = 5000         # cells with a recent-trade window for the allocator


def size_key(cell: str) -> str:
    """Sizing pools proven trades per strategy:mode (a fine cell rarely reaches the ladder's n)."""
    return "size|" + cell.split("|", 1)[0]
DRAW_MEMORY = 20000        # signal id -> cached EdgeBook Thompson draw
DECISION_TIMEOUT_MS = 2000  # no intent.decision this long after an ENTRY: the coin is free again
BUSY_TIMEOUT_MS = 30_000    # approved entry with no position after this long: no longer busy (as Risk)


class RateController:
    """Velocity-form PI on log trade rate with deadband, anti-windup and a hard floor."""

    def __init__(self, cfg):
        c = cfg.aggregator
        self.c = c.controller
        self.theta = float(c.threshold_initial_bps)
        self.floor = float(c.threshold_floor_bps)
        self.max = float(c.threshold_max_bps)
        self.e_prev = 0.0
        self.last_emergency = 0
        self.floor_count = 0
        self.flags: set[str] = set()

    @staticmethod
    def rate(opens: deque, now: int) -> tuple[float, float, float]:
        n2 = sum(1 for t in opens if now - t <= 120_000)
        n10 = sum(1 for t in opens if now - t <= 600_000)
        r2, r10 = 30.0 * n2, 6.0 * n10
        return 0.7 * r10 + 0.3 * r2, r2, r10

    def update(self, R: float, frozen: bool) -> float:
        c = self.c
        if frozen:
            return self.theta
        lo, hi = c.deadband_per_h
        e = 0.0 if lo <= R <= hi else math.log(max(R, 10.0) / c.setpoint_per_h)
        d = c.kp * (e - self.e_prev) + c.ki * e
        d = max(-c.max_step_bps, min(c.max_step_bps, d))
        self.theta = max(self.floor, min(self.max, self.theta + d))
        self.e_prev = e
        band_lo = c.band_per_h[0]
        if self.theta <= self.floor + 1e-9 and R < band_lo:
            self.floor_count += 1
            if self.floor_count >= c.floor_flag_after_updates:
                self.flags.add("rate_floor_binding")
        else:
            self.floor_count = 0
            self.flags.discard("rate_floor_binding")
        return self.theta

    def emergency(self, r2: float, now: int) -> None:
        c = self.c
        if r2 > c.emergency_rate_per_h and now - self.last_emergency >= c.emergency_min_gap_s * 1000:
            self.theta = min(self.max, self.theta + c.emergency_step_bps)
            self.last_emergency = now


class SignalAggregator(BaseAgent):
    name = "Aggregator"
    critical = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c = self.cfg.aggregator
        self.store = ctx.market
        self.live: dict[str, dict[tuple[str, int, str], Signal]] = defaultdict(dict)   # coin -> (strategy,side,mode)
        self.dirty: set[str] = set()
        self.strength_q: dict[str, RollingQuantile] = defaultdict(lambda: RollingQuantile(self.c.strength_window))
        self.risk: RiskState | None = None
        self.regime: RegimeState | None = None
        self.weights: PerfWeights | None = None
        self.intel: IntelScore | None = None
        self.exec: ExecStats | None = None
        self.busy: dict[str, str] = {}          # coin -> intent id (working entry or position)
        self.busy_ts: dict[str, int] = {}       # coin -> ms busy was set (expiry when no position follows)
        self.open_pos: dict[str, str] = {}      # coin -> intent id of a non-CLOSED position
        self.pending_decision: dict[str, int] = {}
        self.draws: OrderedDict[str, float] = OrderedDict()
        self.ctrl = RateController(self.cfg)
        self.opens: deque[int] = deque()
        self.coin_opens: dict[str, deque] = defaultdict(deque)
        self.intent_times: dict[str, deque] = defaultdict(deque)
        self.global_intents: deque[int] = deque()
        self.conflict_until: dict[str, int] = {}
        self.last_score: dict[str, int] = {}
        self.cand_10m: deque[int] = deque()
        self.pass_floor_10m: deque[int] = deque()
        self.pi: dict[str, float] = {}
        self.counts = defaultdict(int)
        self.start_ms = self.clock.now_ms()
        self.last_ctrl = 0
        self.fill_in_opens: deque[int] = deque()
        lrn = self.cfg.get("learn")
        self.learn_on = bool(lrn.get("enabled", False)) if lrn is not None else False
        alloc_c = lrn.get("allocator") if lrn is not None else None
        self.demote_window = int(alloc_c.get("demote_window", 100)) if alloc_c is not None else 100
        self.min_e = float(self.cfg.risk.min_e_net_bps)
        self.intent_ctx: OrderedDict[str, dict] = OrderedDict()   # intent_id -> {profile, family, cell, strategies, explore}
        self.admit_draws: OrderedDict[tuple, bool] = OrderedDict()  # setup -> cached explore admission draw
        self.cell_recent: OrderedDict[str, deque] = OrderedDict()  # cell -> recent trade net_bps (demote_window)

    def _svc(self, name: str) -> Any:
        if not self.learn_on:
            return None
        s = self.ctx.services
        return s.get(name) if isinstance(s, dict) else None

    async def on_start(self) -> None:
        self.sub = self.bus.subscribe(["signal", "risk.state", "regime", "perf.weights", "intel.score", "exec.stats",
                                       "intent.decision", "position", "roundtrip", "exec.done"],
                                      name="aggregator", maxsize=100_000, overflow=Overflow.DROP_OLDEST)
        self.every(self.c.eval_interval_ms / 1000.0, self._timer, "eval")
        self.every(self.c.controller.interval_s, self._control, "controller")

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(4096, max_wait_ms=250)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                try:
                    self._handle(env.topic, env.msg)
                except Exception as e:
                    self.record_error(e, env.topic)
            if self.dirty:
                t0 = time.perf_counter_ns()
                self._evaluate_dirty()
                self.timed(t0)

    # ------------------------------------------------------------ inputs
    def _handle(self, topic: str, m: Any) -> None:
        if topic == "signal":
            s: Signal = m
            self.live[s.coin][(s.strategy, s.side, s.mode)] = s
            self.strength_q[s.strategy].add(s.strength)
            self.dirty.add(s.coin)
        elif topic == "risk.state":
            self.risk = m
        elif topic == "regime":
            self.regime = m
        elif topic == "perf.weights":
            self.weights = m
        elif topic == "intel.score":
            self.intel = m
        elif topic == "exec.stats":
            self.exec = m
        elif topic == "intent.decision":
            d: RiskDecision = m
            self.pending_decision.pop(d.intent.coin, None)
            if d.approved:
                self.busy[d.intent.coin] = d.intent_id
                self.busy_ts[d.intent.coin] = self.clock.now_ms()
            else:
                self.counts[f"risk_reject_{d.reason}"] += 1
        elif topic == "position":
            p: PositionState = m
            if p.status == "CLOSED":
                if self.open_pos.get(p.coin) == p.intent_id:
                    self.open_pos.pop(p.coin, None)
                if self.busy.get(p.coin) == p.intent_id:
                    self.busy.pop(p.coin, None)
            else:
                self.open_pos[p.coin] = p.intent_id
                if p.coin not in self.busy:
                    self.busy[p.coin] = p.intent_id
                    self.busy_ts[p.coin] = self.clock.now_ms()
                if p.opened_ts and p.intent_id not in getattr(self, "_counted", set()):
                    self._counted = getattr(self, "_counted", set())
                    self._counted.add(p.intent_id)
                    now = self.clock.now_ms()
                    self.opens.append(now)
                    self.coin_opens[p.coin].append(now)
        elif topic == "roundtrip":
            rt: RoundTrip = m
            taker = 1.0 if rt.exit_liquidity in ("TAKER", "MIXED") else 0.0
            a = 1 - math.exp(-math.log(2) / self.c.pi_half_life_trades)
            prev = self.pi.get(rt.coin, self.c.prior_taker_exit_share)
            self.pi[rt.coin] = prev + a * (taker - prev)
            self.busy.pop(rt.coin, None)
            if self.open_pos.get(rt.coin) == rt.intent_id:
                self.open_pos.pop(rt.coin, None)
            self._learn_roundtrip(rt)
        elif topic == "exec.done":
            coin = m.get("coin")
            if m.get("filled", 0) <= 0 and self.busy.get(coin) == m.get("intent_id"):
                self.busy.pop(coin, None)

    def _learn_roundtrip(self, rt: RoundTrip) -> None:
        ix = self.intent_ctx.pop(rt.intent_id, None)
        net = rt.net_bps
        if ix is None or net is None or not math.isfinite(net):
            return
        now = self.clock.now_ms()
        exits, eb, lab = self._svc("exits"), self._svc("edgebook"), self._svc("lab")
        if exits is not None:
            exits.observe(ix["family"], ix["profile"], net, now)
        if ix["cell"]:
            if eb is not None:
                eb.observe_trade(ix["cell"], net, now)
                if not ix.get("explore"):
                    # sizing evidence: proven (non-explore) trades only, pooled per strategy:mode
                    eb.observe_trade(size_key(ix["cell"]), net, now)
            if not ix.get("explore"):
                k = size_key(ix["cell"])
                dq = self.cell_recent.pop(k, None) or deque(maxlen=self.demote_window)
                dq.append(net)
                self.cell_recent[k] = dq
                while len(self.cell_recent) > CELL_MEMORY:
                    self.cell_recent.popitem(last=False)
        if lab is not None:
            for strategy, share in ix["strategies"]:   # aggregator only sees live (non-shadow) signals
                lab.observe_live(strategy, net * share, now)

    # ------------------------------------------------------------ persistence
    def export_state(self) -> dict:
        return {"theta": self.ctrl.theta, "e_prev": self.ctrl.e_prev, "pi": dict(self.pi)}

    def import_state(self, d: dict) -> None:
        if not isinstance(d, dict):
            return
        def num(v):
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
        th = num(d.get("theta"))
        if th is not None:
            self.ctrl.theta = max(self.ctrl.floor, min(self.ctrl.max, th))
        ep = num(d.get("e_prev"))
        if ep is not None:
            self.ctrl.e_prev = ep
        pi = d.get("pi")
        if isinstance(pi, dict):
            for coin, v in pi.items():
                v = num(v)
                if v is not None:
                    self.pi[str(coin)] = clip(v, 0.0, 1.0)

    # ------------------------------------------------------------ timers
    def _timer(self) -> None:
        now = self.clock.now_ms()
        for coin in list(self.live.keys()):
            sigs = self.live[coin]
            for k, s in list(sigs.items()):
                if now - s.ts >= s.ttl_ms:
                    del sigs[k]
            if sigs:
                self.dirty.add(coin)
            else:
                del self.live[coin]
        if self.dirty:
            self._evaluate_dirty()

    def _frozen(self, now: int) -> bool:
        cc = self.c.controller
        if now - self.start_ms < cc.warmup_s * 1000:
            return True
        if effective_risk_state(self.risk, now) not in ("NORMAL", "REDUCED"):
            return True                      # REDUCED keeps steering the rate (it already halves size)
        if self.intel and any(h.scope == "GLOBAL" and h.until_ts > now for h in self.intel.halts):
            return True
        while self.cand_10m and now - self.cand_10m[0] > 600_000:
            self.cand_10m.popleft()
        if len(self.cand_10m) < cc.min_candidates_10m:
            return True
        uni = [c for c in self.store.universe if c in self.store.states]
        if uni and sum(1 for c in uni if self.store.states[c].status != "OK") / len(uni) > 0.30:
            return True
        return False

    def _control(self) -> None:
        now = self.clock.now_ms()
        while self.opens and now - self.opens[0] > 3_600_000:
            self.opens.popleft()
        R, r2, _ = RateController.rate(self.opens, now)
        self.ctrl.update(R, self._frozen(now))
        self.ctrl.emergency(r2, now)
        while self.pass_floor_10m and now - self.pass_floor_10m[0] > 600_000:
            self.pass_floor_10m.popleft()
        if len(self.pass_floor_10m) < 17 and now - self.start_ms > 600_000:
            self.ctrl.flags.add("insufficient_edge_supply")
        else:
            self.ctrl.flags.discard("insufficient_edge_supply")
        self.gauges.update({"theta_bps": round(self.ctrl.theta, 3), "rate_per_h": round(R, 1),
                            "flags": ",".join(sorted(self.ctrl.flags))})

    # ------------------------------------------------------------ scoring
    def _evaluate_dirty(self) -> None:
        coins, self.dirty = self.dirty, set()
        now = self.clock.now_ms()
        for coin in coins:
            try:
                self._evaluate(coin, now)
            except Exception as e:
                self.record_error(e, f"evaluate:{coin}")

    def _w(self, strategy: str) -> tuple[float, float, float]:
        w = self.weights
        if not w:
            return 1.0, self.c.kappa_default, 1.0
        if w.benched.get(strategy, 0) > self.clock.now_ms():
            return 0.0, 0.0, 0.0
        return (w.strategy_weight.get(strategy, 1.0), w.strategy_kappa.get(strategy, self.c.kappa_default),
                w.strategy_size_mult.get(strategy, 1.0))

    @staticmethod
    def _labels(s: Signal, regime: str, T: float) -> tuple[str, str]:
        """(regime, trend) labels of a signal's EdgeBook cell: the ones the scanner stamped at emit time
        (the tracker observes with those), else the aggregator's current view."""
        f = s.features if hasattr(s.features, "get") else {}
        rg, tr = f.get("regime"), f.get("trend_rel")
        return (rg if isinstance(rg, str) and rg else regime,
                tr if tr in ("with", "against", "flat") else trend_rel(s.side, T))

    def _thompson(self, eb: Any, s: Signal, coin: str, regime: str, trend: str, now: int) -> float:
        """One cached Thompson draw per signal (re-evaluations must not re-roll the dice)."""
        d = self.draws.get(s.id)
        if d is None:
            fn = getattr(eb, "sample", None)
            d = float(fn(s.strategy, s.mode, s.family, coin, regime, trend, s.edge_bps, now)) if fn else 0.0
            self.draws[s.id] = d
            while len(self.draws) > DRAW_MEMORY:
                self.draws.popitem(last=False)
            self.counts["edgebook_thompson" if d > 0 else "edgebook_veto"] += 1
        return d

    def _score(self, coin: str, now: int) -> dict | None:
        sigs = self.live.get(coin)
        st = self.store.states.get(coin)
        if not sigs or st is None or st.mid <= 0:
            return None
        c = self.c
        reg = self.regime.coins.get(coin) if self.regime else None
        fam_mult = reg.family_mult if reg else {}
        crowd = st.board_get("crowding", now, 120_000) or 0.0
        T = reg.trend_score if reg else (st.board_get("trend", now, 30_000) or {}).get("dir", 0.0)
        regime = reg.regime if reg else ""
        eb = self._svc("edgebook")
        pred: dict[str, tuple[float, str]] = {}            # signal id -> (predicted sd, cell)
        entries: list[tuple[Signal, float, float]] = []   # (signal, x, |x|)
        for s in sigs.values():
            age = (now - s.ts) / max(s.ttl_ms, 1)
            if age >= 1:
                continue
            w, kappa, _ = self._w(s.strategy)
            if w <= 0:
                continue
            if self.weights and self.weights.coin_benched.get(coin, 0) > now:
                return None
            delta = c.decay_base ** age
            q = self.strength_q[s.strategy]
            qt = q.cdf(s.strength) if len(q) >= c.strength_min_samples else s.strength
            if eb is not None:
                # learned realised edge for this (strategy, mode, coin, regime, trend) cell; analyst weight w only
                rg, tr = self._labels(s, regime, T)
                e_hat, sd, _ = eb.predict(s.strategy, s.mode, s.family, coin, rg, tr, s.edge_bps, now)
                if not (e_hat > 0):
                    # predicted mean <= 0: one Thompson draw per signal decides whether it still votes
                    # (as an explore candidate); a clearly negative cell is vetoed and counted
                    e_hat = self._thompson(eb, s, coin, rg, tr, now)
                    if not (e_hat > 0):
                        continue
                kw = clip(w, c.kappa_weight_clamp[0], c.kappa_weight_clamp[1])
                pred[s.id] = (sd, cell_key(s.strategy, s.mode, coin, rg, tr))
            else:
                kw = clip(kappa * w, c.kappa_weight_clamp[0], c.kappa_weight_clamp[1])
                e_hat = min(s.edge_bps, c.edge_cap_bps)
            x = s.side * e_hat * (0.5 + 0.5 * qt) * delta * kw * fam_mult.get(s.family, 1.0)
            if abs(crowd) >= c.crowd_min and s.strategy != "FundingSkew":
                with_crowd = (s.side > 0) == (crowd > 0)
                contra = s.family == "SWEEP"
                x *= c.crowd_with_mult if with_crowd else (c.crowd_contra_mult if contra else 1.0)
            entries.append((s, x, qt))
        if not entries:
            return None
        # within family, by side
        fam: dict[str, dict[int, list]] = defaultdict(lambda: {1: [], -1: []})
        for s, x, qt in entries:
            fam[s.family][1 if x > 0 else -1].append((abs(x), s, x, qt))
        intra = list(c.intra_family_coeff)
        fam_net: dict[str, float] = {}
        coeff_of: dict[str, float] = {}
        for f, sides in fam.items():
            tot = {}
            for sd, lst in sides.items():
                lst.sort(key=lambda t: -t[0])
                v = 0.0
                for i, (ax, s, x, qt) in enumerate(lst):
                    k = intra[i] if i < len(intra) else 0.0
                    v += k * ax
                    coeff_of[s.id] = k
                tot[sd] = v
            fam_net[f] = tot[1] - tot[-1]
        cross = list(c.cross_family_coeff)
        pos = sorted([v for v in fam_net.values() if v > 0], reverse=True)
        neg = sorted([-v for v in fam_net.values() if v < 0], reverse=True)
        P = sum((cross[i] if i < len(cross) else 0.0) * v for i, v in enumerate(pos))
        N = sum((cross[i] if i < len(cross) else 0.0) * v for i, v in enumerate(neg))
        if P + N <= 0:
            return None
        side = 1 if P > N else -1
        A = abs(P - N) / (P + N)
        rank_pos = {f: i for i, (f, v) in enumerate(sorted(((f, v) for f, v in fam_net.items() if v * side > 0),
                                                           key=lambda t: -abs(t[1])))}
        G = abs(P - N) * (0.5 + 0.5 * A)
        win = [(s, x, qt) for s, x, qt in entries if x * side > 0]
        dom = max(((f, abs(v)) for f, v in fam_net.items() if v * side > 0), key=lambda t: t[1], default=("", 0))[0]
        # contributions
        effs = []
        for s, x, qt in win:
            cf = cross[rank_pos.get(s.family, 5)] if rank_pos.get(s.family, 5) < len(cross) else 0.0
            effs.append((s, x, abs(x) * coeff_of.get(s.id, 0.0) * cf))
        tot_eff = sum(e for _, _, e in effs) or 1.0
        # micro veto
        micro_veto = any(s.family == "MICRO" and s.side == -side and qt >= c.micro_veto_quantile for s, x, qt in entries)
        # context
        bias = (self.intel.news_bias.get(coin, 0.0) if self.intel and now - self.intel.ts < 60_000 else 0.0)
        blocks = []
        if side * bias <= c.news_block_at:
            blocks.append("against_news")
        if side * T <= c.trend_block_at and dom in ("REVERT", "CARRY"):
            blocks.append("counter_trend")
        M = (1 + c.news_k * side * bias) * (1 + c.trend_k * side * T)
        if reg:
            M *= reg.long_bias if side > 0 else reg.short_bias
        M = clip(M, c.context_clamp[0], c.context_clamp[1])
        hs = [(s.horizon_s, e) for s, _, e in effs]
        hs.sort()
        half = sum(e for _, e in hs) / 2
        acc, H = 0.0, hs[-1][0] if hs else 60.0
        for h, e in hs:
            acc += e
            if acc >= half:
                H = h
                break
        H = clip(H, 10, 300)
        sig_H = st.sig(H)
        E_gross = min(G * M, c.gross_cap_bps, c.plausibility_sigma_mult * sig_H)
        HS = st.half_spread_bps
        AS = (self.exec.as_bps.get(coin) if self.exec else None)
        if AS is None:
            AS = HS + c.prior_as_extra_bps
        pi = self.pi.get(coin, c.prior_taker_exit_share)
        slip = (self.exec.taker_slip_bps.get(coin) if self.exec else None) or c.prior_slip_bps
        fm, ft = self.cfg.fees.maker_bps, self.cfg.fees.taker_bps
        fees_exp = fm + (1 - pi) * fm + pi * ft
        E_net = E_gross + HS - AS - fees_exp - pi * (HS + slip)
        E_net_taker = E_gross - (HS + slip) - (ft + (1 - pi) * fm + pi * ft) - pi * (HS + slip)
        roles = {s.role for s, _, _ in win}
        fams_conf = {s.family for s, _, _ in win if s.role == "confirm"
                     and now - s.ts <= c.confirm_pair_window_ms}
        has_primary = "primary" in roles
        confirm_pair = len(fams_conf) >= 2
        # dominant contribution: its edgebook sd drives explore admission, its cell gets the trade result
        top = max(effs, key=lambda t: t[2], default=None)
        dom_s = top[0] if top else None
        dom_sd, cell = pred.get(dom_s.id, (6.0, "")) if dom_s else (6.0, "")
        if dom_s is not None and not cell:
            cell = cell_key(dom_s.strategy, dom_s.mode, coin, *self._labels(dom_s, regime, T))
        return dict(coin=coin, side=side, A=A, G=G, M=M, H=H, sig_H=sig_H, E_gross=E_gross, E_net=E_net,
                    E_net_taker=E_net_taker, HS=HS, slip=slip, dom=dom, effs=effs, tot_eff=tot_eff,
                    micro_veto=micro_veto, blocks=blocks, bias=bias, T=T, reg=reg, has_primary=has_primary,
                    confirm_pair=confirm_pair, st=st, fams=fam_net, win=win, dom_sd=dom_sd, cell=cell)

    def _threshold(self, coin: str, now: int) -> float:
        th = self.ctrl.theta
        f = self.c.fairness
        recent = [t for t in self.opens if now - t <= f.window_s * 1000]
        if len(recent) >= f.min_total:
            share = sum(1 for t in self.coin_opens[coin] if now - t <= f.window_s * 1000) / len(recent)
            if share > f.share_threshold:
                th += clip(f.slope_bps * math.log(share / f.share_threshold), 0, f.max_bps)
        if self.weights:
            th += self.weights.coin_threshold_addon_bps.get(coin, 0.0)
        if self.risk:
            th += self.risk.threshold_addon_bps
        return th

    def _evaluate(self, coin: str, now: int) -> None:
        sc = self._score(coin, now)
        if sc is None:
            return
        c = self.c
        self._expire_locks(coin, now)
        if coin in self.busy or coin in self.pending_decision:
            if now - self.last_score.get(coin, 0) >= c.score_interval_ms:
                self.last_score[coin] = now
                self.publish("intent", self._intent(sc, "SCORE", now, self._threshold(coin, now), 0.0, False))
            return
        self.cand_10m.append(now)
        if sc["A"] < c.agreement_min:
            self.conflict_until[coin] = now + c.conflict_cooldown_ms
            self.counts["conflict"] += 1
            return
        if self.conflict_until.get(coin, 0) > now:
            return
        if sc["micro_veto"]:
            self.counts["micro_veto"] += 1
            return
        blocks = sc["blocks"]
        if blocks and sc["E_net"] < self.min_e and c.fill_in.get("explore_counter_trend", False):
            # explore trades may test counter-trend setups (the EdgeBook cell keys on trend, so it learns them)
            blocks = [b for b in blocks if b != "counter_trend"]
        if blocks:
            self.counts[blocks[0]] += 1
            return
        fi = c.fill_in
        R, _, _ = RateController.rate(self.opens, now)
        warm = now - self.start_ms > c.controller.warmup_s * 1000
        E = sc["E_net"]
        if not (sc["has_primary"] or sc["confirm_pair"]):
            # below the rate target a single confirm signal may trade (same theta rule)
            if not (warm and fi.enabled and fi.get("allow_single_confirm", False) and R < fi.below_rate_per_h):
                self.counts["no_primary"] += 1
                return
            self.counts["single_confirm"] += 1
        th = self._threshold(coin, now)
        if E >= self.min_e:
            self.pass_floor_10m.append(now)      # supply of break-even-or-better candidates
        explore = E < self.min_e                 # below the proven-edge minimum: an explore trade
        if explore:
            if not warm:
                self.counts["explore_warmup"] += 1
                return
            alloc = self._svc("allocator")
            # one Thompson draw per setup (coin + its signals): re-evaluating every 250 ms must not re-roll
            dkey = (coin, tuple(sorted(s.id for s, _, _ in sc["effs"])))
            ok = self.admit_draws.get(dkey)
            if ok is None:
                ok = alloc.explore_admit(E, sc["dom_sd"], th) if alloc is not None else E >= th
                self.admit_draws[dkey] = ok
                while len(self.admit_draws) > 20_000:
                    self.admit_draws.popitem(last=False)
            if not ok:
                self.counts["explore_rejects"] += 1
                return
        elif E < th:
            self.counts["below_threshold"] += 1
            return
        rs = effective_risk_state(self.risk, now)
        if rs not in ("NORMAL", "REDUCED") or (self.risk and coin in self.risk.coin_halts):
            self.counts["risk_prefilter"] += 1
            return
        # sizing and exits
        st = sc["st"]
        tp = clip(max(c.tp.sigma_mult * sc["sig_H"], c.tp.edge_mult * sc["E_gross"]), c.tp.min_bps, c.tp.max_bps)
        sl = clip(c.sl.sigma_mult * sc["sig_H"], max(c.sl.min_bps, c.sl.spread_mult * st.spread_bps + c.sl.spread_add_bps),
                  c.sl.max_bps)
        p = clip((sc["E_gross"] + sl) / (tp + sl), 0, 1)
        E_barrier = sc["E_gross"] - 2 * self.cfg.fees.maker_bps * p - (
            self.cfg.fees.maker_bps + self.cfg.fees.taker_bps + sc["HS"] + sc["slip"]) * (1 - p)
        if E_barrier < self.min_e and not explore:
            self.counts["barrier_negative"] += 1
            return
        # rate limits
        if not self._intent_rate_ok(coin, now):
            self.counts["intent_rate"] += 1
            return
        R60 = sum(1 for t in self.opens if now - t <= 3_600_000)
        R5 = sum(1 for t in self.opens if now - t <= 300_000)
        if R60 >= c.hard_opens_per_60m or R5 >= c.hard_opens_per_5m or \
                sum(1 for t in self.coin_opens[coin] if now - t <= 3_600_000) >= c.coin_opens_per_h:
            self.counts["hard_cap"] += 1
            return
        if explore:
            self.counts["fill_in"] += 1
            self.counts["explore_admits"] += 1
        intent = self._intent(sc, "ENTRY", now, th, tp, explore, sl=sl)
        self.pending_decision[coin] = now
        self.counts["entries"] += 1
        self.publish("intent", intent)

    def _expire_locks(self, coin: str, now: int) -> None:
        """A lost decision (Risk error) or an approval Execution never ran must not lock the coin forever."""
        t = self.pending_decision.get(coin)
        if t is not None and now - t > DECISION_TIMEOUT_MS:
            self.pending_decision.pop(coin, None)
            self.counts["decision_timeout"] += 1
        if coin in self.busy and coin not in self.open_pos and now - self.busy_ts.get(coin, now) > BUSY_TIMEOUT_MS:
            self.busy.pop(coin, None)
            self.busy_ts.pop(coin, None)
            self.counts["busy_expired"] += 1

    def _intent_rate_ok(self, coin: str, now: int) -> bool:
        r = self.c.rate
        dq = self.intent_times[coin]
        while dq and now - dq[0] > 60_000:
            dq.popleft()
        g = self.global_intents
        while g and now - g[0] > 60_000:
            g.popleft()
        if dq and now - dq[-1] < r.coin_min_gap_ms:
            return False
        if len(dq) >= r.coin_per_min or len(g) >= r.global_per_min or sum(1 for t in g if now - t <= 1000) >= r.global_per_s:
            return False
        dq.append(now)
        g.append(now)
        return True

    def _intent(self, sc: dict, kind: str, now: int, th: float, tp: float, explore: bool, sl: float = 0.0) -> TradeIntent:
        c = self.c
        st = sc["st"]
        coin = sc["coin"]
        u = clip(c.sizing.conviction[0] + c.sizing.conviction_slope * (sc["E_net"] - th), c.sizing.conviction[0],
                 c.sizing.conviction[1])
        sig_med = self.store.sigma_median()
        v = clip(sig_med / max(st.sigma_1m_bps, 1e-6), c.sizing.vol[0], c.sizing.vol[1])
        grm = self.regime.global_risk_mult if self.regime else 1.0
        rsm = self.risk.size_mult if self.risk and self.risk.size_mult > 0 else 1.0
        p_size = sum(e / sc["tot_eff"] * self._w(s.strategy)[2] for s, _, e in sc["effs"]) or 1.0
        base = float(self.cfg.account.base_notional_usd)
        lo_usd, hi_usd = c.sizing.notional_usd
        notional = 0.0
        if kind == "ENTRY":
            if explore:
                notional = max(base, lo_usd)      # explore trades: flat base size, nothing else
            else:
                eb, alloc = self._svc("edgebook"), self._svc("allocator")
                if eb is not None and alloc is not None and sc.get("cell"):
                    _, _, n_eff, p_pos = eb.trade_stats(size_key(sc["cell"]), now)
                    dq = self.cell_recent.get(size_key(sc["cell"]))
                    recent = sum(dq) / len(dq) if dq else None
                    base = alloc.size_usd(base, p_pos, n_eff, recent)
                notional = clip(base * u * v * grm * rsm * p_size, lo_usd, hi_usd)
        H = sc["H"]
        max_hold = clip(c.max_hold.horizon_mult * H, c.max_hold.min_s, c.max_hold.max_s)
        if kind == "ENTRY":
            exits = self._svc("exits")
            profile = exits.choose(sc["dom"], explore, now) if exits is not None else "base"
            if profile not in PROFILES:
                profile = "base"
            m_tp, m_sl, m_hold = PROFILES[profile]
            sl_lo = max(c.sl.min_bps, c.sl.spread_mult * st.spread_bps + c.sl.spread_add_bps)
            tp = clip(tp * m_tp, c.tp.min_bps, c.tp.max_bps)
            sl = clip(sl * m_sl, sl_lo, c.sl.max_bps)
            max_hold = clip(max_hold * m_hold, c.max_hold.min_s, c.max_hold.max_s)
            self.counts[f"profile_{profile}"] += 1
        remaining = sorted(((s.ts + s.ttl_ms - now), e) for s, _, e in sc["effs"])
        top2 = sorted(sc["effs"], key=lambda t: -t[2])[:2]
        rem_top = min((s.ts + s.ttl_ms - now) for s, _, _ in top2) if top2 else 8000
        ttl = int(clip(min(c.entry_ttl_ms.per_horizon_s * H, rem_top), c.entry_ttl_ms.min, c.entry_ttl_ms.max))
        allow_taker = (sc["E_net_taker"] >= th + c.taker.extra_bps and H <= c.taker.max_horizon_s
                       and sc["dom"] in list(c.taker.families) and st.spread_bps <= c.taker.max_spread_bps)
        contribs = []
        for s, x, e in sc["effs"]:
            share = e / sc["tot_eff"]
            contribs.append(Contribution(s.id, s.strategy, s.family, s.side, round(x, 4), round(e, 4), round(share, 4),
                                         sc["E_net"] - sc["E_net"] * share < th, s.role))
        intent_id = ids("I") if kind == "ENTRY" else ids("Q")
        if kind == "ENTRY":
            self.intent_ctx[intent_id] = {"profile": profile, "family": sc["dom"], "cell": sc.get("cell", ""),
                                          "explore": explore,
                                          "strategies": [(s.strategy, e / sc["tot_eff"]) for s, _, e in sc["effs"]]}
            while len(self.intent_ctx) > INTENT_MEMORY:
                self.intent_ctx.popitem(last=False)
        return TradeIntent(
            id=intent_id, ts=now, kind=kind, coin=coin, side=sc["side"],
            ref_mid=st.mid, spread_bps=st.spread_bps, e_gross_bps=round(sc["E_gross"], 4),
            e_net_bps=round(sc["E_net"], 4), e_net_taker_bps=round(sc["E_net_taker"], 4), threshold_bps=round(th, 4),
            notional_usd=notional, tp_bps=round(tp, 3), sl_bps=round(sl, 3),
            max_hold_s=max_hold, horizon_s=H, entry_ttl_ms=ttl, allow_taker=allow_taker, dominant_family=sc["dom"],
            regime=sc["reg"].regime if sc["reg"] else "", news_bias=sc["bias"], trend_score=sc["T"],
            agreement=round(sc["A"], 4), explore=explore, contributions=tuple(contribs))

    def status(self) -> dict[str, Any]:
        return {"theta_bps": round(self.ctrl.theta, 3), "flags": sorted(self.ctrl.flags), "busy": len(self.busy),
                **dict(self.counts)}
