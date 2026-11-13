"""VariantLab: shadow A/B testing of scanner parameters and generated rules.

For every scanner class with ``param_bounds`` the lab keeps the *champion*
params (class params + cfg.scan.params overrides + earlier promotions) and
``learn.lab.challengers`` shadow instances with perturbed params. Shadows see
the same market as the live scanner but publish nothing; their signal
outcomes come back through ``observe(variant_id, net_bps, now_ms, half)``.

Testing (sequentially valid, cluster-robust):

* Outcomes are also summed into 5-minute buckets. Overlapping signals on the
  same coin and the common BTC factor make per-signal samples far from
  independent, so the test statistic is a one-sided Student t on per-bucket
  mean differences (challenger - champion) over the buckets both have data in
  (paired: the shared market noise cancels), with df = buckets - 1.
  Rules are tested one-sample against 0 on their bucket means.
* Each challenger / rule is tested exactly ONCE, at the first cycle where it
  has n >= min_n signals and >= MIN_BUCKETS paired buckets: pass -> promote
  (or go live), otherwise it is retired and respawned. No repeated peeking.
* Error budget across cycles: an alpha-wealth that starts at ``p_value`` and
  refills at ``p_value`` per day (capped at ``p_value``). Every cycle that has
  tests spends half the wealth as the Benjamini-Hochberg level for that batch,
  so under the null the expected number of false promotions is <= p_value per
  day plus the start budget.
* The improvement must also hold in both alternating 10-minute halves.

At most one promotion per scanner and ``max_promotions`` in total per cycle.
Promotion updates the live scanner's ``_p`` in place, starts a fresh champion
record (no winner's-curse carry-over), logs to the brain and opens a probation
record; if the live trades of the new champion show t < rollback_t after
rollback_n trades, the previous params are restored.

Only params that change which signals fire belong in a scanner's
``param_bounds``: parameters that only scale the claimed edge or the tp/sl
features cannot be scored by the markout and are not tunable.

The lab only touches scanner params and rule scanners: never risk limits,
breakers, fees or the fill model.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any

log = logging.getLogger("bot.learn")

HALF_MS = 600_000
BUCKET_MS = 300_000        # outcome buckets for the cluster-robust test
MIN_BUCKETS = 12           # paired buckets needed before the single test
MAX_BUCKETS = 2016         # bucket history kept per record (7 days)
DAY_MS = 86_400_000


# ----------------------------------------------------------------------------- statistics
class Stat:
    """Sum statistics split by half: h[i] = [n, sum, sumsq]."""

    __slots__ = ("h",)

    def __init__(self, h: list | None = None):
        self.h = [list(map(float, x)) for x in h] if h else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    def add(self, x: float, half: int) -> None:
        r = self.h[1 if half else 0]
        r[0] += 1
        r[1] += x
        r[2] += x * x

    def minus(self, o: "Stat") -> "Stat":
        return Stat([[a - b for a, b in zip(r, q)] for r, q in zip(self.h, o.h)])

    def copy(self) -> "Stat":
        return Stat(self.h)

    def part(self, i: int | None = None) -> tuple[float, float, float]:
        """(n, mean, var) of one half or (None) of the total."""
        if i is None:
            n, s, ss = (a + b for a, b in zip(*self.h))
        else:
            n, s, ss = self.h[i]
        if n < 1:
            return 0.0, 0.0, 0.0
        m = s / n
        var = max((ss - s * m) / (n - 1), 0.0) if n > 1 else 0.0
        return n, m, var

    @property
    def n(self) -> int:
        return int(round(self.h[0][0] + self.h[1][0]))

    def export(self) -> list:
        return [list(r) for r in self.h]


def p_upper(t: float) -> float:
    """One-sided p-value P(Z >= t) (normal approximation of the t distribution)."""
    return 0.5 * math.erfc(t / math.sqrt(2.0))


def welch_t(a: Stat, b: Stat) -> float:
    """Welch t of mean(a) - mean(b)."""
    na, ma, va = a.part()
    nb, mb, vb = b.part()
    if na < 2 or nb < 2:
        return 0.0
    return (ma - mb) / math.sqrt(max(va / na + vb / nb, 1e-12))


def one_t(a: Stat) -> float:
    n, m, v = a.part()
    return 0.0 if n < 2 else m / math.sqrt(max(v / n, 1e-12))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def p_upper_t(t: float, df: float) -> float:
    """One-sided p-value P(T_df >= t) of Student's t."""
    if not math.isfinite(t):
        return 0.0 if t > 0 else 1.0
    if df <= 0:
        return 1.0
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t > 0 else 1.0 - tail


# bucket records: {bucket index: [n, sum]}
def bk_add(bk: dict, x: float, now_ms: int) -> None:
    b = int(now_ms // BUCKET_MS)
    r = bk.get(b)
    if r is None:
        r = bk[b] = [0.0, 0.0]
        if len(bk) > MAX_BUCKETS + 64:
            for k in sorted(bk)[:len(bk) - MAX_BUCKETS]:
                del bk[k]
    r[0] += 1.0
    r[1] += x


def bucket_test(a: dict, b: dict | None) -> tuple[float, int, bool]:
    """(t, df, halves agree) of per-bucket means of ``a`` minus ``b`` (paired buckets; ``b`` None: vs 0)."""
    mb = {k: r[1] / r[0] for k, r in b.items() if r[0] > 0} if b is not None else None
    d = [(k, r[1] / r[0] - (mb[k] if mb is not None else 0.0)) for k, r in a.items()
         if r[0] > 0 and (mb is None or k in mb)]
    n = len(d)
    if n < 2:
        return 0.0, 0, False
    m = sum(x for _, x in d) / n
    var = sum((x - m) ** 2 for _, x in d) / (n - 1)
    t = m / math.sqrt(max(var / n, 1e-12))
    halves = [[x for k, x in d if (k * BUCKET_MS // HALF_MS) % 2 == h] for h in (0, 1)]
    return t, n - 1, all(len(h) >= 3 and sum(h) > 0 for h in halves)


def _bk_export(bk: dict) -> list:
    return [[k, r[0], r[1]] for k, r in sorted(bk.items())]


def _bk_import(v: Any) -> dict:
    out = {}
    for row in v or []:
        try:
            out[int(row[0])] = [float(row[1]), float(row[2])]
        except (TypeError, ValueError, IndexError):
            continue
    return out


def benjamini_hochberg(pvals: list[float], alpha: float) -> list[bool]:
    """Step-up BH: reject the k smallest p-values where k = max{i: p_(i) <= i/m * alpha}."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    k = 0
    for rank, i in enumerate(order, 1):
        if pvals[i] <= rank / m * alpha:
            k = rank
    out = [False] * m
    for i in order[:k]:
        out[i] = True
    return out


# ----------------------------------------------------------------------------- helpers
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _passed(v: Any) -> list | None:
    return [float(v[0]), float(v[1])] if isinstance(v, list) and len(v) == 2 and all(map(_is_num, v)) else None


def _diff(a: dict, b: dict) -> dict:
    """Keys of b whose value differs from a."""
    return {k: v for k, v in b.items() if a.get(k) != v}


def _base_params(cfg, klass) -> dict:
    p = dict(getattr(klass, "params", {}) or {})
    sp = cfg.scan.params
    over = sp.get(klass.name, None) if hasattr(sp, "get") else None
    if over is not None:
        p.update(over.to_dict() if hasattr(over, "to_dict") else dict(over))
    return p


class VariantLab:
    def __init__(self, cfg, store, tracker, scanner_classes: list[type], brain=None, seed: int = 19):
        self.cfg, self.store, self.tracker, self.brain = cfg, store, tracker, brain
        lc = cfg.learn.lab
        self.enabled = bool(cfg.learn.enabled) and bool(lc.enabled)
        self.n_chal = int(lc.challengers)
        self.cycle_ms = int(float(lc.cycle_s) * 1000)
        self.min_n = int(lc.min_n)
        self.alpha = float(lc.p_value)
        self.max_promotions = int(lc.max_promotions)
        self.scale = float(lc.perturb_scale)
        self.cost_bps = float(lc.cost_bps)
        self.rollback_n = int(lc.rollback_n)
        self.rollback_t = float(lc.rollback_t)
        self.lag_skip_ms = float(lc.lag_skip_ms)       # read by the scheduler: skip shadows when lagging
        self.max_rules_shadow = int(lc.max_rules_shadow)
        self.max_rules_live = int(lc.max_rules_live)
        self.rng = random.Random(seed)
        self.classes = {k.name: k for k in scanner_classes if getattr(k, "param_bounds", None)}
        self.base = {n: _base_params(cfg, k) for n, k in self.classes.items()}
        self.champ: dict[str, dict] = {n: dict(p) for n, p in self.base.items()}
        self.champ_stats: dict[str, Stat] = {n: Stat() for n in self.classes}
        self.champ_bk: dict[str, dict] = {n: {} for n in self.classes}
        self.wealth = self.alpha               # alpha budget across cycles (refills p_value per day)
        self.wealth_ts: int | None = None
        self.counter: dict[str, int] = {n: 0 for n in self.classes}
        # variant_id -> {scanner, params, source, created_ms, stat, snap, bk, passed, inst}
        self.chal: dict[str, dict] = {}
        self.rules: dict[str, dict] = {}       # "Rule:id" -> {rule, source, created_ms, live, stat, bk, passed, inst}
        self.probation: dict[str, dict] = {}   # scanner name or "Rule:id" -> {before, after, ts, stat}
        self.history: list[dict] = []
        self.live: dict[str, Any] = {}
        self.last_cycle_ms: int | None = None
        if self.enabled:
            for name in self.classes:
                self._fill(name, 0)

    # ------------------------------------------------------------------ instances
    def build_shadow(self, klass, params: dict, variant_id: str, now_ms: int = 0):
        inst = klass(self.cfg, self.store, self.tracker, now_ms)
        inst._p.update(params)
        self._mark(inst, True, variant_id)
        live = self.live.get(klass.name)
        if live is not None and now_ms == 0:
            inst.start_ms = live.start_ms
        if live is not None:
            inst.warmup_scale = getattr(live, "warmup_scale", 1.0)
        return inst

    def _mark(self, inst, shadow: bool, variant_id: str) -> None:
        setattr(inst, "shadow", shadow)
        setattr(inst, "variant_id", variant_id)
        live = self.live.get(getattr(inst, "name", ""))
        scale = getattr(live, "cooldown_scale", None) if live is not None else None
        if scale is None:
            scale = float(self.cfg.scan.get("cooldown_scale", 1.0))
        setattr(inst, "cooldown_scale", scale)

    def set_live_scanners(self, live: list) -> None:
        self.live = {s.name: s for s in live}
        for name, p in self.champ.items():
            s = self.live.get(name)
            if s is not None:
                s._p.update(p)
        for c in self.chal.values():
            s, inst = self.live.get(c["scanner"]), c["inst"]
            if s is not None and inst is not None:
                inst.start_ms = max(inst.start_ms, s.start_ms)   # never warm up before the live scanner
                inst.warmup_scale = getattr(s, "warmup_scale", 1.0)
                setattr(inst, "cooldown_scale", getattr(s, "cooldown_scale", inst.cooldown_scale))

    def shadow_scanners(self) -> list:
        out = [c["inst"] for c in self.chal.values() if c["inst"] is not None]
        return out + [r["inst"] for r in self.rules.values() if not r["live"] and r["inst"] is not None]

    def live_extra_scanners(self) -> list:
        return [r["inst"] for r in self.rules.values() if r["live"] and r["inst"] is not None]

    # ------------------------------------------------------------------ challengers
    def perturb(self, name: str) -> dict:
        champ, bounds = self.champ[name], self.classes[name].param_bounds
        out = dict(champ)
        for _ in range(8):
            for k, (lo, hi) in bounds.items():
                v = champ.get(k)
                if not _is_num(v):
                    continue
                g = self.rng.gauss(0.0, self.scale)
                x = v * math.exp(g) if lo > 0 and v > 0 else v + g * (hi - lo) * 0.5
                x = min(max(x, lo), hi)
                out[k] = int(round(x)) if isinstance(v, int) else float(x)
            if out != champ:
                break
        return out

    def _spawn(self, name: str, params: dict, source: str, now_ms: int) -> str:
        self.counter[name] = self.counter.get(name, 0) + 1
        vid = f"{name}#v{self.counter[name]}"
        inst = self.build_shadow(self.classes[name], params, vid, now_ms)
        self.chal[vid] = {"scanner": name, "params": dict(params), "source": source, "created_ms": now_ms,
                          "stat": Stat(), "snap": self.champ_stats[name].copy(), "bk": {}, "passed": None,
                          "inst": inst}
        return vid

    def _fill(self, name: str, now_ms: int) -> None:
        """Keep n_chal perturbation challengers alive for a scanner."""
        have = sum(1 for c in self.chal.values() if c["scanner"] == name and c["source"] == "perturb")
        for _ in range(max(0, self.n_chal - have)):
            self._spawn(name, self.perturb(name), "perturb", now_ms)

    def _reset_scanner(self, name: str, now_ms: int) -> None:
        """Champion changed: drop every challenger of the scanner and respawn around the new champion."""
        for vid in [v for v, c in self.chal.items() if c["scanner"] == name]:
            del self.chal[vid]
        self._fill(name, now_ms)

    def validate_params(self, scanner_name: str, params: dict) -> tuple[dict | None, list[str]]:
        klass = self.classes.get(scanner_name)
        if klass is None:
            return None, [f"unknown scanner or no param_bounds: {scanner_name}"]
        if not isinstance(params, dict) or not params:
            return None, ["params must be a non-empty dict"]
        errs, champ, out = [], self.champ[scanner_name], dict(self.champ[scanner_name])
        for k, v in params.items():
            b = klass.param_bounds.get(k)
            if b is None:
                errs.append(f"{k}: not a tunable param")
            elif not _is_num(v):
                errs.append(f"{k}: not a finite number")
            elif not (b[0] <= v <= b[1]):
                errs.append(f"{k}={v} outside [{b[0]}, {b[1]}]")
            else:
                out[k] = int(round(v)) if isinstance(champ.get(k), int) else float(v)
        if not errs and out == champ:
            errs.append("identical to champion")
        return (None if errs else out), errs

    def add_challenger(self, scanner_name: str, params: dict, source: str, now_ms: int) -> str | None:
        if not self.enabled:
            return None
        merged, errs = self.validate_params(scanner_name, params)
        if merged is None:
            log.info("lab: rejected challenger for %s from %s: %s", scanner_name, source, "; ".join(errs))
            return None
        mine = [c for c in self.chal.values() if c["scanner"] == scanner_name]
        if len(mine) >= 2 * self.n_chal or any(c["params"] == merged for c in mine):
            return None
        vid = self._spawn(scanner_name, merged, source, now_ms)
        self._log(now_ms, source, "challenger", vid, self.champ[scanner_name], merged, {})
        return vid

    # ------------------------------------------------------------------ rules
    def _build_rule(self, rcls, rule: dict, now_ms: int):
        if hasattr(rcls, "from_rule"):
            return rcls.from_rule(rule, self.cfg, self.store, self.tracker, now_ms)
        try:
            return rcls(self.cfg, self.store, self.tracker, now_ms, rule)
        except TypeError:
            return rcls(self.cfg, self.store, self.tracker, now_ms, rule=rule)

    def _rule_inst(self, rule: dict, live: bool, now_ms: int):
        from bot.scanners.rule_scanner import RuleScanner
        inst = self._build_rule(RuleScanner, rule, now_ms)
        self._mark(inst, not live, "live" if live else f"Rule:{rule['id']}")
        return inst

    def add_rule(self, rule: dict, source: str, now_ms: int) -> str | None:
        if not self.enabled:
            return None
        try:
            from bot.scanners.rule_scanner import validate_rule
            ok, errs = validate_rule(rule)
        except Exception as e:  # noqa: BLE001 - rule module missing or broken
            log.warning("lab: rule validation unavailable: %s", e)
            return None
        key = f"Rule:{rule.get('id')}" if isinstance(rule, dict) else ""
        if not ok or key in self.rules:
            log.info("lab: rejected rule %s from %s: %s", key, source, "; ".join(errs) or "duplicate id")
            return None
        if sum(1 for r in self.rules.values() if not r["live"]) >= self.max_rules_shadow:
            return None
        try:
            inst = self._rule_inst(rule, False, now_ms)
        except Exception as e:  # noqa: BLE001
            log.warning("lab: could not build rule %s: %s", key, e)
            return None
        self.rules[key] = {"rule": dict(rule), "source": source, "created_ms": now_ms, "live": False,
                           "stat": Stat(), "bk": {}, "passed": None, "inst": inst}
        self._log(now_ms, source, "rule_added", key, None, rule, {})
        return key

    # ------------------------------------------------------------------ observations
    @staticmethod
    def _strip(strategy: str) -> str:
        """'Name:mode' -> 'Name'; 'Rule:id:mode' -> 'Rule:id'."""
        parts = (strategy or "").split(":")
        return ":".join(parts[:2]) if parts[0] == "Rule" else parts[0]

    def observe(self, variant_id: str, net_bps: float, now_ms: int, half: int, strategy: str | None = None) -> None:
        """Shadow/champion signal outcome. ``variant_id`` "live" needs ``strategy`` (scanner name)."""
        if not (self.enabled and _is_num(net_bps)):
            return
        c = self.chal.get(variant_id)
        if c is None:
            r = self.rules.get(variant_id)
            c = r if r is not None and not r["live"] else None
        if c is not None:
            c["stat"].add(net_bps, half)
            bk_add(c["bk"], net_bps, now_ms)
            return
        if variant_id == "live" and strategy:
            name = self._strip(strategy)
            s = self.champ_stats.get(name)
            if s is not None:
                s.add(net_bps, half)
                bk_add(self.champ_bk[name], net_bps, now_ms)

    def observe_live(self, strategy: str, net_bps: float, now_ms: int) -> None:
        """Net result of a live trade; feeds the probation record of a fresh promotion."""
        rec = self.probation.get(self._strip(strategy))
        if rec is not None and _is_num(net_bps):
            rec["stat"].add(net_bps, 0)

    # ------------------------------------------------------------------ cycle
    def cycle(self, now_ms: int) -> list[dict]:
        if not self.enabled:
            return []
        for c in list(self.chal.values()) + list(self.rules.values()):
            if not c["created_ms"]:              # spawned at construction/import without a clock
                c["created_ms"] = now_ms
        out = self._rollbacks(now_ms)
        if self.last_cycle_ms is not None and now_ms - self.last_cycle_ms < self.cycle_ms:
            return out
        self.last_cycle_ms = now_ms
        self._refill(now_ms)
        # single test per candidate, once it has min_n signals and MIN_BUCKETS (paired) buckets
        tests: list[tuple[str, float, float, bool]] = []   # (id, t, p, halves agree)
        for vid, c in self.chal.items():
            if c["passed"] is None and c["stat"].n >= self.min_n:
                t, df, agree = bucket_test(c["bk"], self.champ_bk[c["scanner"]])
                if df + 1 >= MIN_BUCKETS:
                    tests.append((vid, t, p_upper_t(t, df), agree))
        for key, r in self.rules.items():
            if not r["live"] and r["passed"] is None and r["stat"].n >= self.min_n:
                t, df, agree = bucket_test(r["bk"], None)
                if df + 1 >= MIN_BUCKETS:
                    tests.append((key, t, p_upper_t(t, df), agree))
        level = self.wealth / 2.0 if tests else 0.0
        self.wealth -= level
        rejected = benjamini_hochberg([x[2] for x in tests], level) if tests else []
        for (vid, t, p, agree), ok in zip(tests, rejected):
            if ok and agree:
                (self.chal.get(vid) or self.rules[vid])["passed"] = [t, p]
        # passed candidates (this cycle or waiting on a cap), best first
        winners = sorted([(v, *c["passed"]) for v, c in self.chal.items() if c["passed"] is not None]
                         + [(k, *r["passed"]) for k, r in self.rules.items()
                            if not r["live"] and r["passed"] is not None], key=lambda x: x[2])
        done: set[str] = set()
        n_live_rules = sum(1 for r in self.rules.values() if r["live"])
        for vid, t, p in winners:
            if len(done) >= self.max_promotions:
                break
            if vid in self.chal:
                name = self.chal[vid]["scanner"]
                if name in done:
                    continue
                out.append(self._promote(vid, t, p, now_ms))
                done.add(name)
            elif vid in self.rules and n_live_rules < self.max_rules_live:
                out.append(self._rule_live(vid, t, p, now_ms))
                n_live_rules += 1
                done.add(vid)
        # tested once and failed, or no verdict after 4 * min_n signals: retire
        tested = {x[0]: x[1] for x in tests}
        for vid in list(self.chal):
            c = self.chal.get(vid)
            if c is not None and c["passed"] is None and (vid in tested or c["stat"].n >= 4 * self.min_n):
                del self.chal[vid]
                self._fill(c["scanner"], now_ms)
        for key in [k for k, r in self.rules.items() if not r["live"] and r["passed"] is None
                    and (k in tested or r["stat"].n >= 4 * self.min_n)]:
            r = self.rules.pop(key)
            n, m, _ = r["stat"].part()
            out.append(self._log(now_ms, "lab", "rule_retired", key, r["rule"], None,
                                 {"n": n, "mean_bps": round(m, 3), "t": round(tested.get(key, 0.0), 3)}))
        return out

    def _refill(self, now_ms: int) -> None:
        if self.wealth_ts is not None and now_ms > self.wealth_ts:
            self.wealth = min(self.alpha, self.wealth + self.alpha * (now_ms - self.wealth_ts) / DAY_MS)
        self.wealth_ts = now_ms if self.wealth_ts is None else max(self.wealth_ts, now_ms)

    def _evidence(self, a: Stat, b: Stat | None, t: float, p: float) -> dict:
        n, m, v = a.part()
        ev = {"n": n, "mean_bps": round(m, 3), "sd_bps": round(math.sqrt(v), 3), "t": round(t, 3),
              "p": round(p, 6), "halves": [round(a.part(i)[1], 3) for i in (0, 1)]}
        if b is not None:
            nb, mb, _ = b.part()
            ev.update(champ_n=nb, champ_mean_bps=round(mb, 3))
        return ev

    def _promote(self, vid: str, t: float, p: float, now_ms: int) -> dict:
        c = self.chal[vid]
        name = c["scanner"]
        before, after = dict(self.champ[name]), dict(c["params"])
        w = self.champ_stats[name].minus(c["snap"])
        ev = dict(self._evidence(c["stat"], w, t, p), variant=vid, source=c["source"])
        self.champ[name] = after
        live = self.live.get(name)
        if live is not None:
            live._p.update(after)
        self.champ_stats[name] = Stat()          # fresh record: the winner's own selected sample is biased
        self.champ_bk[name] = {}
        self.probation[name] = {"before": before, "after": after, "ts": now_ms, "stat": Stat()}
        self._reset_scanner(name, now_ms)
        self._remember("promote", name, now_ms, _diff(before, after))
        return self._log(now_ms, "lab", "promote", name, _diff(after, before), _diff(before, after), ev)

    def _rule_live(self, key: str, t: float, p: float, now_ms: int) -> dict:
        r = self.rules[key]
        r["live"] = True
        if r["inst"] is not None:
            self._mark(r["inst"], False, "live")
        self.probation[key] = {"before": None, "after": r["rule"], "ts": now_ms, "stat": Stat()}
        self._remember("rule_live", key, now_ms, r["rule"])
        return self._log(now_ms, "lab", "rule_live", key, None, r["rule"],
                         dict(self._evidence(r["stat"], None, t, p), source=r["source"]))

    def _rollbacks(self, now_ms: int) -> list[dict]:
        out = []
        for key in list(self.probation):
            rec = self.probation[key]
            st = rec["stat"]
            if st.n < self.rollback_n:
                continue
            t = one_t(st)
            if t >= self.rollback_t:
                if st.n >= 3 * self.rollback_n:
                    del self.probation[key]   # passed probation
                continue
            del self.probation[key]
            n, m, _ = st.part()
            ev = {"n": n, "mean_bps": round(m, 3), "t": round(t, 3)}
            if key in self.rules:
                r = self.rules.pop(key)
                out.append(self._log(now_ms, "lab", "rollback", key, r["rule"], None, ev))
            elif key in self.champ:
                cur, before = self.champ[key], rec["before"]
                self.champ[key] = dict(before)
                live = self.live.get(key)
                if live is not None:
                    live._p.update(before)
                self.champ_stats[key] = Stat()
                self.champ_bk[key] = {}
                self._reset_scanner(key, now_ms)
                out.append(self._log(now_ms, "lab", "rollback", key, _diff(before, cur), _diff(cur, before), ev))
            self._remember("rollback", key, now_ms, {})
        return out

    def _remember(self, kind: str, subject: str, now_ms: int, change: Any) -> None:
        self.history.append({"ts": now_ms, "kind": kind, "subject": subject, "change": change})
        del self.history[:-50]

    def _log(self, ts: int, source: str, kind: str, subject: str, before: Any, after: Any, evidence: Any) -> dict:
        ch = {"ts": ts, "source": source, "kind": kind, "subject": subject,
              "before": before, "after": after, "evidence": evidence}
        if self.brain is not None:
            try:
                self.brain.log_change(ts, source, kind, subject, before, after, evidence)
            except Exception as e:  # noqa: BLE001
                log.warning("lab: brain.log_change failed: %s", e)
        return ch

    # ------------------------------------------------------------------ reporting
    def leaderboard(self, now_ms: int) -> list[dict]:
        rows = []
        for name in self.classes:
            n, m, v = self.champ_stats[name].part()
            rows.append({"variant": "live", "scanner": name, "source": "champion", "n": n,
                         "mean_bps": round(m, 3), "sd_bps": round(math.sqrt(v), 3), "t": None,
                         "params": _diff(self.base[name], self.champ[name])})
            for vid, c in self.chal.items():
                if c["scanner"] != name:
                    continue
                w = self.champ_stats[name].minus(c["snap"])
                n, m, v = c["stat"].part()
                t, df, _ = bucket_test(c["bk"], self.champ_bk[name])
                rows.append({"variant": vid, "scanner": name, "source": c["source"], "n": n,
                             "mean_bps": round(m, 3), "sd_bps": round(math.sqrt(v), 3),
                             "vs_champ_bps": round(m - w.part()[1], 3), "t": round(t, 3), "buckets": df + 1 if df else 0,
                             "passed": c["passed"] is not None,
                             "age_s": (now_ms - c["created_ms"]) // 1000 if c["created_ms"] else 0,
                             "params": _diff(self.champ[name], c["params"])})
        for key, r in self.rules.items():
            n, m, v = r["stat"].part()
            rows.append({"variant": key, "scanner": key, "source": r["source"], "n": n,
                         "mean_bps": round(m, 3), "sd_bps": round(math.sqrt(v), 3),
                         "t": round(bucket_test(r["bk"], None)[0], 3), "live": r["live"],
                         "age_s": (now_ms - r["created_ms"]) // 1000 if r["created_ms"] else 0,
                         "params": r["rule"]})
        return rows

    def skills(self) -> list[dict]:
        """What the lab has learned: tuned scanners and live rules."""
        out = []
        for name in self.classes:
            d = _diff(self.base[name], self.champ[name])
            if d:
                out.append({"kind": "tuned", "subject": name, "params": d,
                            "probation": name in self.probation,
                            "promotions": sum(1 for h in self.history
                                              if h["subject"] == name and h["kind"] == "promote")})
        for key, r in self.rules.items():
            if r["live"]:
                out.append({"kind": "rule", "subject": key, "rule": r["rule"], "source": r["source"],
                            "probation": key in self.probation})
        return out

    # ------------------------------------------------------------------ persistence
    def export_state(self) -> dict:
        return {
            "v": 1,
            "champ": {n: _diff(self.base[n], p) for n, p in self.champ.items()},
            "champ_stats": {n: s.export() for n, s in self.champ_stats.items()},
            "champ_bk": {n: _bk_export(b) for n, b in self.champ_bk.items()},
            "wealth": self.wealth, "wealth_ts": self.wealth_ts,
            "counter": dict(self.counter),
            "challengers": [{"id": v, "scanner": c["scanner"], "params": c["params"], "source": c["source"],
                             "created_ms": c["created_ms"], "stat": c["stat"].export(), "snap": c["snap"].export(),
                             "bk": _bk_export(c["bk"]), "passed": c["passed"]}
                            for v, c in self.chal.items()],
            "rules": [{"rule": r["rule"], "source": r["source"], "created_ms": r["created_ms"],
                       "live": r["live"], "stat": r["stat"].export(), "bk": _bk_export(r["bk"]),
                       "passed": r["passed"]} for r in self.rules.values()],
            "probation": {k: {"before": r["before"], "after": r["after"], "ts": r["ts"], "stat": r["stat"].export()}
                          for k, r in self.probation.items()},
            "history": list(self.history),
            "last_cycle_ms": self.last_cycle_ms,
        }

    def import_state(self, d: dict) -> None:
        if not isinstance(d, dict) or not self.enabled:
            return
        for name, over in (d.get("champ") or {}).items():
            if name in self.classes and isinstance(over, dict):
                ok = {k: v for k, v in over.items() if k in self.classes[name].param_bounds and _is_num(v)
                      and self.classes[name].param_bounds[k][0] <= v <= self.classes[name].param_bounds[k][1]}
                self.champ[name] = dict(self.base[name], **ok)
                live = self.live.get(name)
                if live is not None:
                    live._p.update(self.champ[name])
        for name, h in (d.get("champ_stats") or {}).items():
            if name in self.champ_stats:
                self.champ_stats[name] = Stat(h)
        for name, b in (d.get("champ_bk") or {}).items():
            if name in self.champ_bk:
                self.champ_bk[name] = _bk_import(b)
        w = d.get("wealth")
        if _is_num(w):
            self.wealth = min(max(float(w), 0.0), self.alpha)
        wts = d.get("wealth_ts")
        self.wealth_ts = int(wts) if _is_num(wts) else None
        for name, k in (d.get("counter") or {}).items():
            if name in self.counter:
                self.counter[name] = max(self.counter[name], int(k))
        saved = [c for c in d.get("challengers") or [] if c.get("scanner") in self.classes]
        if saved:
            self.chal.clear()
        for c in saved:
            name = c["scanner"]
            params, _ = self.validate_params(name, {k: v for k, v in (c.get("params") or {}).items()
                                                    if k in self.classes[name].param_bounds})
            if params is None:
                continue
            try:
                inst = self.build_shadow(self.classes[name], params, c["id"], 0)
            except Exception as e:  # noqa: BLE001
                log.warning("lab: could not rebuild %s: %s", c.get("id"), e)
                continue
            self.chal[c["id"]] = {"scanner": name, "params": params, "source": c.get("source", "perturb"),
                                  "created_ms": int(c.get("created_ms") or 0), "stat": Stat(c.get("stat")),
                                  "snap": Stat(c.get("snap")), "bk": _bk_import(c.get("bk")),
                                  "passed": _passed(c.get("passed")), "inst": inst}
        for name in self.classes:
            self._fill(name, 0)
        for r in d.get("rules") or []:
            rule = r.get("rule") or {}
            key = f"Rule:{rule.get('id')}"
            try:
                inst = self._rule_inst(rule, bool(r.get("live")), 0)
            except Exception as e:  # noqa: BLE001
                log.warning("lab: could not rebuild rule %s: %s", key, e)
                continue
            self.rules[key] = {"rule": rule, "source": r.get("source", "?"), "created_ms": int(r.get("created_ms") or 0),
                               "live": bool(r.get("live")), "stat": Stat(r.get("stat")),
                               "bk": _bk_import(r.get("bk")), "passed": _passed(r.get("passed")), "inst": inst}
        for k, r in (d.get("probation") or {}).items():
            if k in self.champ or k in self.rules:
                self.probation[k] = {"before": r.get("before"), "after": r.get("after"), "ts": r.get("ts", 0),
                                     "stat": Stat(r.get("stat"))}
        self.history = list(d.get("history") or [])[-50:]
        self.last_cycle_ms = d.get("last_cycle_ms")
