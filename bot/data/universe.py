"""UniverseAgent: selects and maintains the tradable perps.

Stage 1 (meta + ctxs): listed, cross margin, not HIP-3, not at OI cap, leverage,
volume, open interest. Stage 2 (sampled books): spread, tick size in bps, top
and 10 bps depth. Score = volume, spread, depth, tick, movement per unit of
round-trip cost; pinned majors; incumbent bonus; capped swaps; emergency
eviction; ACTIVE -> DRAINING -> REMOVED for coins leaving with a position.
"""
from __future__ import annotations

import asyncio
import math
import statistics
from typing import Any

from ..core.agent import BaseAgent
from ..core.models import ControlMsg, Universe, UniverseMember
from .hl_rest import HlRest, specs_from_meta
from .indicators import clip


def score_coin(vlm: float, spread_bps: float, depth10: float, tick_bps: float, sigma_1m: float,
               maker_bps: float, w, incumbent: bool, bonus: float) -> tuple[float, dict]:
    V = clip(math.log10(max(vlm, 1) / 2e7) / math.log10(5e9 / 2e7))
    S = clip((5.0 - spread_bps) / (5.0 - 0.2))
    D = clip(math.log10(max(depth10, 1) / 5e4) / math.log10(1e7 / 5e4))
    T = clip((1.0 - tick_bps) / 0.9)
    K = clip((sigma_1m / (spread_bps + 2 * maker_bps)) / 5.0)
    s = w.volume * V + w.spread * S + w.depth * D + w.tick * T + w.vol_cost * K + (bonus if incumbent else 0.0)
    return s, {"V": round(V, 3), "S": round(S, 3), "D": round(D, 3), "T": round(T, 3), "K": round(K, 3)}


def book_metrics(book: dict, spec) -> tuple[float, float, float, float]:
    """(spread_bps, top_depth_usd, depth10_usd, tick_bps) from an l2Book REST response."""
    bids, asks = book["levels"][0], book["levels"][1]
    if not bids or not asks:
        return float("inf"), 0.0, 0.0, float("inf")
    bp, ap = float(bids[0]["px"]), float(asks[0]["px"])
    mid = (bp + ap) / 2
    spread = (ap - bp) / mid * 1e4
    top = min(float(bids[0]["sz"]) * bp, float(asks[0]["sz"]) * ap)
    lo, hi = mid * (1 - 0.001), mid * (1 + 0.001)
    db = sum(float(l["px"]) * float(l["sz"]) for l in bids if float(l["px"]) >= lo)
    da = sum(float(l["px"]) * float(l["sz"]) for l in asks if float(l["px"]) <= hi)
    return spread, top, min(db, da), spec.tick_bps(mid)


class UniverseAgent(BaseAgent):
    name = "Universe"
    critical = False
    start_timeout_s = 420.0

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c = self.cfg.universe
        self.store = ctx.market
        self.rest: HlRest = ctx.services.get("hl_rest") or HlRest(self.cfg.md.rest_url, self.cfg.md.rest_weight_per_min,
                                                                 self.cfg.md.rest_burst, self.cfg.md.http_timeout_s)
        ctx.services["hl_rest"] = self.rest
        self.version = 0
        self.members: dict[str, UniverseMember] = {}
        self.drain_since: dict[str, int] = {}
        self.history_ok: dict[str, bool] = {}
        self.last_scores: dict[str, dict] = {}
        self.oi_caps: set[str] = set()

    async def on_start(self) -> None:
        await self._refresh(initial=True)
        self.every(self.c.refresh_min * 60, self._refresh, "refresh")
        self.every(self.c.evict_check_s, self._evict_check, "evict")

    def _publish(self, added=(), removed=()) -> None:
        self.version += 1
        ranked = sorted(self.members.values(), key=lambda m: (m.state != "ACTIVE", -m.score))
        u = Universe(self.clock.now_ms(), self.version, tuple(ranked), tuple(added), tuple(removed))
        self.publish("universe", u)

    async def _refresh(self, initial: bool = False) -> None:
        c = self.c
        uni, ctxs = await self.rest.meta_and_ctxs()
        specs = specs_from_meta(uni)
        self.store.specs.update(specs)
        self.oi_caps = set(await self.rest.oi_caps())
        cands = []
        for u, x in zip(uni, ctxs):
            name = u["name"]
            if u.get("isDelisted") or u.get("onlyIsolated") or u.get("marginMode"):
                continue
            if c.exclude_hip3 and ":" in name:
                continue
            if name in c.exclude or name in self.oi_caps:
                continue
            if int(u.get("maxLeverage", 0)) < c.min_max_leverage:
                continue
            vlm = float(x.get("dayNtlVlm") or 0)
            mark = float(x.get("markPx") or 0)
            oi = float(x.get("openInterest") or 0) * mark
            if vlm < c.min_day_ntl_vlm_usd or oi < c.min_oi_usd or x.get("midPx") is None:
                if name not in c.always_include:
                    continue
            cands.append((name, vlm))
        cands.sort(key=lambda t: -t[1])
        pinned = [n for n in c.always_include if any(n == x for x, _ in cands)]
        top = [n for n, _ in cands[: c.candidates]]
        for n in pinned:
            if n not in top:
                top.append(n)
        vlm_of = dict(cands)
        # stage 2: microstructure samples (members use live medians)
        samples: dict[str, list[tuple]] = {n: [] for n in top}
        n_samples = 1 if initial else c.samples
        for i in range(n_samples):
            for n in top:
                st = self.store.states.get(n)
                if not initial and n in self.members and st and len(st.spread_q) > 60:
                    continue
                try:
                    b = await self.rest.l2book(n)
                    samples[n].append(book_metrics(b, specs[n]))
                except Exception as e:
                    self.log.debug("universe sample failed %s: %s", n, e)
            if i < n_samples - 1:
                await asyncio.sleep(c.sample_gap_s)
        scored = []
        now = self.clock.now_ms()
        for n in top:
            st = self.store.states.get(n)
            if not initial and n in self.members and st and len(st.spread_q) > 60:
                spread, top_d, d10, tick = st.spread_med, min(st.depth_usd(1, 0.5), st.depth_usd(-1, 0.5)), \
                    (st.depth_q.median() if len(st.depth_q) else 0.0), st.tick_bps
                sigma = st.sigma_1m_bps
            else:
                if not samples[n]:
                    continue
                sp = [s for s in samples[n]]
                spread = statistics.median(s[0] for s in sp)
                top_d = statistics.median(s[1] for s in sp)
                d10 = statistics.median(s[2] for s in sp)
                tick = statistics.median(s[3] for s in sp)
                sigma = None
            pinned_coin = n in c.always_include
            if not pinned_coin and (spread > c.max_spread_bps or tick > c.max_tick_bps or top_d < c.min_top_depth_usd
                                    or d10 < c.min_depth10bps_usd):
                continue
            if sigma is None:      # only fetch candles for coins that passed the cheap filters
                sigma = await self._sigma(n, now)
            if not pinned_coin and not await self._history_ok(n, now):
                continue
            s, comp = score_coin(vlm_of.get(n, 0), spread, d10, tick, sigma, self.cfg.fees.maker_bps, c.weights,
                                 n in self.members and self.members[n].state == "ACTIVE", c.incumbent_bonus)
            comp.update({"spread_bps": round(spread, 3), "depth10": round(d10), "tick_bps": round(tick, 3),
                         "sigma_1m": round(sigma, 2), "vlm": round(vlm_of.get(n, 0))})
            self.last_scores[n] = comp
            scored.append((n, s, comp, pinned_coin))
        self._select(scored, initial)

    async def _sigma(self, coin: str, now: int) -> float:
        try:
            cs = await self.rest.candles(coin, "1m", now - 61 * 60_000, now)
            closes = [x.c for x in cs]
            rets = [math.log(b / a) * 1e4 for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
            return statistics.pstdev(rets) if len(rets) > 5 else 5.0
        except Exception:
            return 5.0

    async def _history_ok(self, coin: str, now: int) -> bool:
        if coin in self.history_ok:
            return self.history_ok[coin]
        try:
            cs = await self.rest.candles(coin, "1d", now - 10 * 86_400_000, now)
            ok = len(cs) >= self.c.min_history_days
        except Exception:
            ok = True
        self.history_ok[coin] = ok
        return ok

    def _select(self, scored: list, initial: bool) -> None:
        c = self.c
        scored.sort(key=lambda t: -t[1])
        target: list[tuple] = [t for t in scored if t[3]]
        for t in scored:
            if len(target) >= c.size:
                break
            if t not in target:
                target.append(t)
        new_names = {t[0] for t in target}
        cur_active = {n for n, m in self.members.items() if m.state == "ACTIVE"}
        added, removed = [], []
        if not initial:
            # cap swaps: only the best challengers replace the worst incumbents
            challengers = [t for t in target if t[0] not in cur_active]
            leaving = [n for n in cur_active if n not in new_names]
            swaps = min(len(challengers), len(leaving), c.max_swaps_per_refresh)
            fill = max(0, c.size - len(cur_active))
            allowed = {t[0] for t in challengers[: swaps + fill]}
            leaving_sorted = sorted(leaving, key=lambda n: self.members[n].score)[:swaps]
            new_names = (cur_active - set(leaving_sorted)) | allowed
        score_of = {t[0]: (t[1], t[2]) for t in scored}
        for i, n in enumerate(sorted(new_names, key=lambda n: -score_of.get(n, (0,))[0])):
            sc, comp = score_of.get(n, (self.members[n].score if n in self.members else 0.0, {}))
            if n not in self.members or self.members[n].state != "ACTIVE":
                added.append(n)
            self.members[n] = UniverseMember(n, round(sc, 4), i + 1, "ACTIVE", comp)
            self.drain_since.pop(n, None)
        for n in list(self.members):
            if n not in new_names and self.members[n].state == "ACTIVE":
                self._drain(n, "rotated out")
                removed.append(n)
        self.log.info("universe v%d: %d active (%s)%s", self.version + 1, len(new_names), ",".join(sorted(new_names)),
                      f" +{added} -{removed}" if not initial else "")
        self._publish(added, removed)

    def _drain(self, coin: str, why: str) -> None:
        m = self.members[coin]
        self.members[coin] = UniverseMember(coin, m.score, m.rank, "DRAINING", m.components)
        self.drain_since[coin] = self.clock.now_ms()
        self.log.info("draining %s: %s", coin, why)

    def _evict_check(self) -> None:
        now = self.clock.now_ms()
        changed = False
        for n, m in list(self.members.items()):
            st = self.store.states.get(n)
            if m.state == "ACTIVE" and st:
                if len(st.spread_q) > 120 and st.spread_med > self.c.evict_spread_bps:
                    self._drain(n, f"spread {st.spread_med:.1f} bps")
                    changed = True
                elif st.status == "STALE" and now - max(st.book_ts, st.bbo_ts) > self.c.evict_stale_s * 1000 \
                        and n not in self.c.always_include:
                    self._drain(n, "stale")
                    changed = True
                elif n in self.oi_caps:
                    self._drain(n, "at open-interest cap")
                    changed = True
            elif m.state == "DRAINING":
                broker = self.ctx.services.get("broker")
                pos = broker.ledger.pos(n).szi if broker else 0.0
                has_orders = broker and any(o.req.coin == n for o in broker.orders.values()) if broker else False
                since = self.drain_since.get(n, now)
                if pos == 0 and not has_orders:
                    del self.members[n]
                    self.drain_since.pop(n, None)
                    changed = True
                elif now - since > self.c.drain_timeout_s * 1000:
                    self.publish("control", ControlMsg(now, "FLATTEN", self.name, f"drain_timeout:{n}", {"coin": n}))
                    self.drain_since[n] = now   # retry later
        if changed:
            self._publish()

    def status(self) -> dict[str, Any]:
        return {"version": self.version, "active": sum(1 for m in self.members.values() if m.state == "ACTIVE"),
                "draining": [n for n, m in self.members.items() if m.state == "DRAINING"]}
