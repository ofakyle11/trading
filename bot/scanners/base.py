"""BaseScanner: the contract every scanner implements.

A scanner never subscribes to the bus for market data. The ScanScheduler calls
``evaluate(coin, now_ms, st)`` when the coin's dirty bits match ``triggers`` and
the scanner's cadence has elapsed. ``evaluate`` is synchronous, O(small), and
returns a Signal or None (use ``self.emit``). Per-coin state lives in
``self.cs(coin)`` (a dict created on first use).

Shared services provided here: common gates, warm-up, cooldowns (adaptive,
scaled by ``cooldown_scale``), de-duplication by setup key, parameter lookup
with overrides and rate preset, markout tracking with shrinkage of the claimed
edge, and role assignment.

Shadow scanners (variant lab): an instance with ``shadow = True`` still returns
its Signal from ``emit`` (scanner state machines that look at the return value
behave exactly like the live one), but the Signal carries
``features["shadow"] = True`` and ``features["variant_id"]``; the ScanScheduler
must not publish it (``is_shadow_signal(sig)`` / ``sc.shadow``). Shadows track
markouts under ``"{strategy}:{mode}#{variant_id}"``, keep their own cooldowns,
and any ``st.board`` writes they make in update()/evaluate() are discarded so
they cannot change what the live scanners read.
"""
from __future__ import annotations

import functools
import heapq
import logging
import math
import time
from collections import deque
from typing import Any, Callable, ClassVar

from ..core.ids import ids
from ..core.models import Signal
from ..data.market_state import MarketState, MarketStore

try:
    from ..learn.edgebook import trend_rel
except Exception:  # pragma: no cover - learn package missing/broken
    def trend_rel(side: int, trend_dir: float) -> str:
        x = side * (trend_dir or 0.0)
        return "with" if x >= 0.3 else "against" if x <= -0.3 else "flat"

log = logging.getLogger("bot.scanners")
GROUPS_PRUNE_AT = 2048     # emit() drops expired de-dup groups once this many are held


def tracker_key(strategy: str, mode: str, variant_id: str = "live", shadow: bool = False) -> str:
    """Markout key: live "{strategy}:{mode}", shadow "{strategy}:{mode}#{variant_id}"."""
    return f"{strategy}:{mode}#{variant_id}" if shadow else f"{strategy}:{mode}"


def is_shadow_signal(sig: Signal) -> bool:
    """True for a Signal emitted by a shadow scanner (must not reach the bus)."""
    f = sig.features
    return bool(f.get("shadow")) if hasattr(f, "get") else False


class _Pending:
    __slots__ = ("sig", "key", "claimed", "variant", "shadow", "trend", "owner", "limit", "mk", "touch")

    def __init__(self, sig, key, claimed, variant, shadow, trend, owner, limit):
        self.sig, self.key, self.claimed = sig, key, claimed
        self.variant, self.shadow, self.trend, self.owner, self.limit = variant, shadow, trend, owner, limit
        self.mk: list[float | None] = [None, None, None]   # markout at horizon/2, horizon, 2*horizon
        self.touch: bool | None = None


class MarkoutTracker:
    """Realised signal markout per (strategy, mode[#variant]): shrinks claimed
    edge toward what the market actually delivered and demotes persistent losers.

    Each tracked signal is sampled four times: at ``ts + ttl_ms`` (touch fill:
    did any trade print at or through the passive entry price during the
    signal's ttl), at horizon/2, horizon and 2*horizon (signed mid move in our
    favour, bps). Stats/demotion and the owner's adaptive cooldown
    (``notify_outcome``, live signals only) update at the horizon; listeners
    get one OUTCOME dict per signal at 2*horizon. With ``half_life_s`` the
    running sums decay exponentially (lazily, on update and read)."""

    def __init__(self, prior_n: int, demote_min_n: int, demote_t: float, demote_s: int,
                 half_life_s: float | None = None):
        self.prior_n = prior_n
        self.demote_min_n = demote_min_n
        self.demote_t = demote_t
        self.demote_s = demote_s
        self.half_life_s = float(half_life_s) if half_life_s else None
        self.listeners: list[Callable[[dict], None]] = []
        self.pending: list[tuple[int, int, int, _Pending]] = []   # heap of (due_ms, seq, phase, record)
        self._seq = 0
        self.stats: dict[str, list[float]] = {}   # key -> [n, sum_ratio(unused), sum, sumsq, last_ms]
        self.demoted_until: dict[str, int] = {}
        self.outcomes = 0
        self.listener_errors = 0

    # ------------------------------------------------------------- intake
    def track(self, sig: Signal, owner: Any = None, *, variant: str = "live", shadow: bool = False,
              trend: str = "", limit_px: float | None = None) -> None:
        if sig.ref_px <= 0:
            return
        f = sig.features if hasattr(sig.features, "get") else {}
        claimed = f.get("edge_prior_bps", sig.edge_bps)
        r = _Pending(sig, tracker_key(sig.strategy, sig.mode, variant, shadow), float(claimed), variant,
                     bool(shadow), trend, owner, limit_px)
        h = int(sig.horizon_s * 1000)
        for phase, due in enumerate((sig.ts + int(sig.ttl_ms), sig.ts + h // 2, sig.ts + h, sig.ts + 2 * h)):
            self._seq += 1
            heapq.heappush(self.pending, (due, self._seq, phase, r))

    # ------------------------------------------------------------- resolution
    def resolve(self, store: MarketStore, now_ms: int) -> None:
        while self.pending and self.pending[0][0] <= now_ms:
            due, _, phase, r = heapq.heappop(self.pending)
            st = store.states.get(r.sig.coin)
            if phase == 0:
                r.touch = self._touch(st, r)
                continue
            mid = self._mid(st, due, now_ms)
            mk = r.sig.side * (mid / r.sig.ref_px - 1.0) * 1e4 if mid > 0 else None
            r.mk[phase - 1] = mk
            if phase == 2 and mk is not None:
                self._update(r.key, mk, now_ms)
                if not r.shadow and r.owner is not None:
                    try:
                        r.owner.notify_outcome(r.sig.coin, mk > 0)
                    except Exception:
                        log.exception("notify_outcome failed for %s", r.key)
            elif phase == 3:
                self._finish(r)

    @staticmethod
    def _mid(st: MarketState | None, due: int, now_ms: int) -> float:
        if st is None or st.mid <= 0:
            return 0.0
        if now_ms - due > 1500 and getattr(st, "mid_1s", None) is not None and st.mid_1s.buf:
            return st.mid_at(due) or st.mid     # resolved late: use the 1 s mid at the due time
        return st.mid

    @staticmethod
    def _touch(st: MarketState | None, r: _Pending) -> bool | None:
        if r.limit is None or st is None or getattr(st, "trades", None) is None:
            return None
        t0, t1, side, lim = r.sig.ts, r.sig.ts + int(r.sig.ttl_ms), r.sig.side, r.limit
        for t in reversed(st.trades.buf):
            ts = t.recv_ms or t.ts
            if ts < t0:
                break
            if ts <= t1 and (t.px <= lim if side > 0 else t.px >= lim):
                return True
        return False

    def _decay(self, s: list[float], now_ms: int) -> None:
        if self.half_life_s and now_ms > s[4]:
            f = 0.5 ** ((now_ms - s[4]) / 1000.0 / self.half_life_s)
            s[0] *= f
            s[1] *= f
            s[2] *= f
            s[3] *= f
        s[4] = max(s[4], now_ms)

    def _update(self, key: str, mk: float, now_ms: int) -> None:
        s = self.stats.get(key)
        if s is None:
            s = self.stats[key] = [0.0, 0.0, 0.0, 0.0, now_ms]
        self._decay(s, now_ms)
        s[0] += 1
        s[2] += mk
        s[3] += mk * mk
        if s[0] >= self.demote_min_n:
            n, m = s[0], s[2] / s[0]
            var = max(s[3] / n - m * m, 1e-9)
            t = m / math.sqrt(var / n)
            if t < self.demote_t:
                self.demoted_until[key] = now_ms + self.demote_s * 1000

    def _finish(self, r: _Pending) -> None:
        if r.mk[1] is None:
            return
        sig = r.sig
        f = sig.features if hasattr(sig.features, "get") else {}
        regime = f.get("regime") or ""            # regime label at emit time (same label the aggregator predicts with)
        o = {"signal_id": sig.id, "ts": sig.ts, "strategy": sig.strategy, "mode": sig.mode, "family": sig.family,
             "variant": r.variant, "shadow": r.shadow, "coin": sig.coin, "side": sig.side,
             "claimed_bps": r.claimed, "horizon_s": sig.horizon_s, "realised_half_bps": r.mk[0],
             "realised_bps": r.mk[1], "realised_double_bps": r.mk[2], "touch_fill": r.touch,
             "regime": regime if isinstance(regime, str) else "", "trend": r.trend}
        self.outcomes += 1
        for fn in list(self.listeners):
            try:
                fn(o)
            except Exception:
                self.listener_errors += 1
                log.exception("markout listener failed")

    # ------------------------------------------------------------- queries
    def _n_mean(self, key: str, now_ms: int | None) -> tuple[float, float]:
        s = self.stats.get(key)
        if not s or s[0] <= 0:
            return 0.0, 0.0
        n = s[0]
        if self.half_life_s and now_ms is not None and now_ms > s[4]:
            n *= 0.5 ** ((now_ms - s[4]) / 1000.0 / self.half_life_s)
        return n, s[2] / s[0]

    def realised(self, key: str, now_ms: int | None = None) -> tuple[int, float]:
        n, m = self._n_mean(key, now_ms)
        return (int(n), m) if n >= 1 else (0, 0.0 if not n else m)

    def shrink(self, key: str, prior: float, now_ms: int | None = None) -> float:
        n, m = self._n_mean(key, now_ms)
        return (self.prior_n * prior + n * m) / (self.prior_n + n)

    def demoted(self, key: str, now_ms: int) -> bool:
        return self.demoted_until.get(key, 0) > now_ms


def _board_guard(fn: Callable, st_pos: int) -> Callable:
    """Wrap update/evaluate so a shadow instance works on a private copy of
    ``st.board``: its writes are visible to itself during the call, then dropped."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kw):
        if not self.shadow:
            return fn(self, *args, **kw)
        st = args[st_pos] if len(args) > st_pos else kw.get("st")
        real = getattr(st, "board", None)
        if not isinstance(real, dict):
            return fn(self, *args, **kw)
        st.board = dict(real)
        try:
            return fn(self, *args, **kw)
        finally:
            st.board = real
    wrapper._board_guarded = True
    return wrapper


class BaseScanner:
    # --- subclasses set these ---
    name: ClassVar[str] = "Base"          # must be one of models.STRATEGIES
    family: ClassVar[str] = "MICRO"       # default family; emit(..., family=) may override per mode
    triggers: ClassVar[int] = 0           # dirty-bit mask from data.market_state
    cadence_ms: ClassVar[int] = 1000      # minimum ms between evaluations per coin
    warmup_s: ClassVar[float] = 600       # live seconds before the scanner may emit
    warmup_scale: float = 1.0             # scan.warmup_scale shortens every warm-up
    needs_book: ClassVar[bool] = False
    allow_in_cascade: ClassVar[bool] = False
    params: ClassVar[dict[str, Any]] = {}  # defaults; overridable via config scan.params.<name>
    param_bounds: ClassVar[dict[str, tuple[float, float]]] = {}   # tunable numeric params (variant lab)
    # --- per-instance (class defaults; instances may override) ---
    shadow: bool = False                  # shadow variant: emits are tracked, never published
    variant_id: str = "live"
    cooldown_scale: float = 1.0           # multiplies cooldowns and coin_min_gap (x scan.cooldown_scale)

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        for meth, pos in (("update", 1), ("evaluate", 2)):   # position of ``st`` in the call args
            fn = cls.__dict__.get(meth)
            if callable(fn) and not getattr(fn, "_board_guarded", False):
                setattr(cls, meth, _board_guard(fn, pos))

    def __init__(self, cfg, store: MarketStore, tracker: MarkoutTracker, now_ms: int):
        self.cfg = cfg
        self.store = store
        self.tracker = tracker
        self.start_ms = now_ms
        sc = cfg.scan
        preset = sc.presets[sc.rate_preset]
        self.z_mult = float(preset.z_mult)
        self.min_edge_primary = float(preset.min_edge_primary)
        self.min_edge_taker = float(sc.min_edge_taker)
        self.coin_min_gap_ms = int(sc.coin_min_gap_ms)
        self.cooldown_scale = float(type(self).cooldown_scale) * float(getattr(sc, "cooldown_scale", 1.0) or 1.0)
        over = sc.params.get(self.name, None) if hasattr(sc.params, "get") else None
        self._p = dict(self.params)
        if over is not None:
            self._p.update(over.to_dict() if hasattr(over, "to_dict") else dict(over))
        self._state: dict[str, dict] = {}
        self._cool: dict[tuple[str, int], int] = {}
        self._cool_mult: dict[str, float] = {}
        self._last_emit_coin: dict[str, int] = {}
        self._groups: dict[str, tuple[int, float]] = {}   # group_id -> (expires, strength)
        self.last_eval: dict[str, int] = {}
        self.emitted = 0
        self.eval_ns: deque[int] = deque(maxlen=256)

    # ------------------------------------------------------------- helpers
    def p(self, key: str, coin: str | None = None) -> Any:
        return self._p[key]

    def z(self, base: float) -> float:
        """A z-type threshold scaled by the rate preset."""
        return base * self.z_mult

    def cs(self, coin: str) -> dict:
        s = self._state.get(coin)
        if s is None:
            s = self._state[coin] = {}
        return s

    def ready(self, coin: str, now_ms: int) -> bool:
        return now_ms - self.start_ms >= self.warmup_s * 1000 * self.warmup_scale

    def common_ok(self, st: MarketState, now_ms: int, side: int = 0) -> bool:
        if st.status != "OK" or st.mid <= 0:
            return False
        if not self.ready(st.coin, now_ms):
            return False
        if now_ms - st.last_recv_ms > 2500:
            return False
        if self.needs_book and now_ms - st.book_ts > 1500 + 1000:  # exchange-ts vs local skew allowance
            return False
        sp = st.spread_bps
        if sp > min(4.0, 3.0 * max(st.spread_med, 0.05)):
            return False
        s60 = st.sig(60)
        if not (1.5 <= s60 <= 60.0):
            return False
        if st.board_get("news_halt", now_ms, 3_600_000):
            return False
        if not self.allow_in_cascade and st.board_get("cascade", now_ms, 30_000):
            return False
        if side and self.in_cooldown(st.coin, side, now_ms):
            return False
        return True

    def in_cooldown(self, coin: str, side: int, now_ms: int) -> bool:
        if self._cool.get((coin, side), 0) > now_ms:
            return True
        return now_ms - self._last_emit_coin.get(coin, -10**12) < self.coin_min_gap_ms * self.cooldown_scale

    def set_cooldown(self, coin: str, side: int, now_ms: int, seconds: float) -> None:
        m = self._cool_mult.get(coin, 1.0)
        self._cool[(coin, side)] = now_ms + int(seconds * 1000 * m * self.cooldown_scale)

    def trend(self, st: MarketState, now_ms: int) -> float:
        t = st.board_get("trend", now_ms, 30_000)
        return float(t["dir"]) if t else 0.0

    # ------------------------------------------------------------- emit
    def emit(self, st: MarketState, now_ms: int, side: int, strength: float, edge_prior_bps: float,
             horizon_s: float, ttl_ms: int, *, mode: str = "", family: str | None = None,
             entry_style: str = "PT", setup_key: str = "", cooldown_s: float = 0.0,
             tp_bps: float | None = None, sl_bps: float | None = None, time_stop_s: float | None = None,
             limit_px: float | None = None, invalid_px: float | None = None,
             force_confirm: bool = False, **features: Any) -> Signal | None:
        if not (math.isfinite(strength) and math.isfinite(edge_prior_bps)) or edge_prior_bps <= 0:
            return None
        strength = max(0.0, min(1.0, strength))
        shadow = bool(self.shadow)
        key = tracker_key(self.name, mode, self.variant_id, shadow)
        if self.tracker.demoted(key, now_ms):
            force_confirm = True
        gid = f"{self.name}|{st.coin}|{side}|{setup_key or mode}"
        g = self._groups.get(gid)
        if g and g[0] > now_ms and strength < g[1] + 0.15:
            return None
        edge = self.tracker.shrink(key, edge_prior_bps, now_ms)
        taker = entry_style == "TK"
        bar = self.min_edge_taker if taker else self.min_edge_primary
        role = "primary" if (edge >= bar and not force_confirm) else "confirm"
        # learning labels fixed at emit time: the EdgeBook observes and predicts with these same labels
        tr = trend_rel(side, self.trend(st, now_ms))
        regime = st.board_get("regime", now_ms, 900_000) or ""
        feats = {"entry_style": entry_style, "limit_px": limit_px, "tp_bps": tp_bps, "sl_bps": sl_bps,
                 "time_stop_s": time_stop_s, "invalid_px": invalid_px, "group_id": gid,
                 "sig60": round(st.sig(60), 3), "spread_bps": round(st.spread_bps, 3),
                 "edge_prior_bps": round(edge_prior_bps, 3), "trend_rel": tr,
                 "regime": regime if isinstance(regime, str) else ""}
        feats.update(features)
        if shadow:
            feats["shadow"] = True
            feats["variant_id"] = self.variant_id
        sig = Signal(id=ids("S"), ts=now_ms, coin=st.coin, side=side, strength=strength, edge_bps=max(edge, 0.0),
                     horizon_s=float(horizon_s), ttl_ms=int(ttl_ms), strategy=self.name,
                     family=family or self.family, role=role, mode=mode, ref_px=st.mid,
                     md_ts=max(st.book_ts, st.bbo_ts), features=feats)
        if len(self._groups) >= GROUPS_PRUNE_AT:   # per-event setup keys would otherwise grow forever
            self._groups = {k: v for k, v in self._groups.items() if v[0] > now_ms}
        self._groups[gid] = (now_ms + int(ttl_ms), strength)
        self._last_emit_coin[st.coin] = now_ms
        if cooldown_s:
            self.set_cooldown(st.coin, side, now_ms, cooldown_s)
        self.tracker.track(sig, self, variant=self.variant_id, shadow=shadow, trend=tr,
                           limit_px=self._entry_px(st, side, entry_style, limit_px))
        self.emitted += 1
        return sig

    @staticmethod
    def _entry_px(st: MarketState, side: int, entry_style: str, limit_px: float | None) -> float | None:
        """Passive entry price used for the touch-fill check (None for taker entries)."""
        if limit_px:
            return float(limit_px)
        if entry_style == "TK" or st.bid <= 0 or st.ask <= 0:
            return None
        px = st.bid if side > 0 else st.ask
        if entry_style == "PI":
            inside = px + side * st.tick
            if st.bid < inside < st.ask:
                px = inside
        return px

    # ------------------------------------------------------------- per-coin feature hooks
    def update(self, coin: str, st: MarketState, now_ms: int) -> None:
        """Optional O(1) incremental feature update, called before evaluate."""
        return None

    def evaluate(self, coin: str, now_ms: int, st: MarketState) -> Signal | None:
        raise NotImplementedError

    def on_markout(self, strategy_key: str, markout_bps: float) -> None:
        return None

    def notify_outcome(self, coin: str, positive: bool) -> None:
        """Adaptive cooldown: doubles (cap 8x) after negatives, halves after positives."""
        m = self._cool_mult.get(coin, 1.0)
        self._cool_mult[coin] = max(1.0, m / 2) if positive else min(8.0, m * 2)
