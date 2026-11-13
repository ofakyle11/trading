"""PerformanceAnalyst (spec 9.7): statistics, deterministic weights, benching, kappa,
coin add-ons, optional Sonnet review with validated nudges. Publishes PerfWeights on
the retained topic ``perf.weights`` and every change on ``perf.changes``."""
from __future__ import annotations

import asyncio
import heapq
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from bot.core.agent import BaseAgent
from bot.core.models import FAMILIES, STRATEGIES, PerfWeights, RoundTrip, Signal
from bot.trade import perfstats as ps

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "performance.txt"
TOPICS = ("roundtrip", "signal", "fill.markout", "exec.stats", "intent.decision", "regime", "risk.state")
WIN_15M_S = 900
MAX_TRADES = 50_000
MAX_SIGNALS_PER_STRAT = 5_000

_STR = {"type": "string"}
_NUM = {"type": "number"}


def _arr(props: dict, req: list[str]) -> dict:
    return {"type": "array", "items": {"type": "object", "properties": props, "required": req,
                                        "additionalProperties": False}}


LLM_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["weight_nudges", "size_nudges", "bench", "unbench", "coin_threshold_nudges",
                 "diagnosis", "data_quality_flags", "commentary"],
    "properties": {
        "weight_nudges": _arr({"strategy": _STR, "delta": _NUM, "reason": _STR}, ["strategy", "delta", "reason"]),
        "size_nudges": _arr({"strategy": _STR, "delta": _NUM, "reason": _STR}, ["strategy", "delta", "reason"]),
        "bench": _arr({"strategy": _STR, "reason": _STR}, ["strategy", "reason"]),
        "unbench": _arr({"strategy": _STR, "reason": _STR}, ["strategy", "reason"]),
        "coin_threshold_nudges": _arr({"coin": _STR, "delta_bps": _NUM, "reason": _STR},
                                      ["coin", "delta_bps", "reason"]),
        "diagnosis": {"type": "array", "items": _STR},
        "data_quality_flags": {"type": "array", "items": _STR},
        "commentary": _STR,
    },
}


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def validate_llm(out: dict, ctx: dict, b: dict) -> tuple[dict, list[str]]:
    """Validate an LLM answer against bounds ``b`` (cfg.performance.llm_bounds).

    ctx: {"strat": {name: {"n", "mu", "tau", "P"}}, "coin": {coin: {"n"}},
          "benched": {name: {"since_ts", "shadow_n", "shadow_mean"}}, "now": ms}
    Returns (accepted, dropped_reasons). Out-of-bounds magnitudes are clamped;
    anything failing an eligibility rule is dropped.
    """
    acc = {"weight_nudges": {}, "size_nudges": {}, "bench": [], "unbench": [],
           "coin_threshold_nudges": {}, "diagnosis": [], "data_quality_flags": [], "commentary": ""}
    drop: list[str] = []
    if not isinstance(out, dict):
        return acc, ["not an object"]
    st = ctx.get("strat", {})
    total = 0.0
    for it in out.get("weight_nudges") or []:
        try:
            s, d = it["strategy"], float(it["delta"])
        except Exception:
            drop.append("weight_nudge malformed")
            continue
        info = st.get(s)
        if s not in STRATEGIES or info is None or not math.isfinite(d):
            drop.append(f"weight_nudge {s}: unknown")
            continue
        if info["n"] < b["weight_min_n"]:
            drop.append(f"weight_nudge {s}: n {info['n']:.0f} < {b['weight_min_n']}")
            continue
        d = _clamp(d, -b["weight_nudge"], b["weight_nudge"])
        z = info["mu"] / info["tau"] if info["tau"] > 0 else 0.0
        if abs(z) >= b["oppose_z"] and d * z < 0:
            drop.append(f"weight_nudge {s}: opposes data (z {z:.2f})")
            continue
        if total + abs(d) > b["weight_nudge_sum"] + 1e-12:
            drop.append(f"weight_nudge {s}: sum cap")
            continue
        total += abs(d)
        acc["weight_nudges"][s] = d
    for it in out.get("size_nudges") or []:
        try:
            s, d = it["strategy"], float(it["delta"])
        except Exception:
            drop.append("size_nudge malformed")
            continue
        info = st.get(s)
        if s not in STRATEGIES or info is None or not math.isfinite(d):
            drop.append(f"size_nudge {s}: unknown")
            continue
        if info["n"] < b["size_min_n"]:
            drop.append(f"size_nudge {s}: n {info['n']:.0f} < {b['size_min_n']}")
            continue
        acc["size_nudges"][s] = _clamp(d, -b["size_nudge"], b["size_nudge"])
    for it in out.get("bench") or []:
        s = it.get("strategy") if isinstance(it, dict) else None
        info = st.get(s)
        if s not in STRATEGIES or info is None:
            drop.append(f"bench {s}: unknown")
        elif info["n"] < b["bench_min_n"]:
            drop.append(f"bench {s}: n {info['n']:.0f} < {b['bench_min_n']}")
        elif info["P"] >= b["bench_p_pos"]:
            drop.append(f"bench {s}: P {info['P']:.2f} >= {b['bench_p_pos']}")
        else:
            acc["bench"].append(s)
    now = ctx.get("now", 0)
    for it in out.get("unbench") or []:
        s = it.get("strategy") if isinstance(it, dict) else None
        bi = ctx.get("benched", {}).get(s)
        if bi is None:
            drop.append(f"unbench {s}: not benched")
        elif now - bi["since_ts"] < b["unbench_min_s"] * 1000:
            drop.append(f"unbench {s}: benched < {b['unbench_min_s']} s")
        elif bi["shadow_n"] < b["unbench_min_signals"] or bi["shadow_mean"] <= 0:
            drop.append(f"unbench {s}: shadow evidence insufficient")
        else:
            acc["unbench"].append(s)
    lo, hi = b["coin_nudge"]
    for it in out.get("coin_threshold_nudges") or []:
        try:
            c, d = it["coin"], float(it["delta_bps"])
        except Exception:
            drop.append("coin_nudge malformed")
            continue
        ci = ctx.get("coin", {}).get(c)
        if ci is None or ci["n"] < b["coin_min_n"] or not math.isfinite(d):
            drop.append(f"coin_nudge {c}: insufficient data")
            continue
        acc["coin_threshold_nudges"][c] = _clamp(d, lo, hi)
    acc["diagnosis"] = [str(x)[:300] for x in (out.get("diagnosis") or [])][:10]
    acc["data_quality_flags"] = [str(x)[:200] for x in (out.get("data_quality_flags") or [])][:10]
    acc["commentary"] = str(out.get("commentary") or "")[: b["commentary_max_chars"]]
    return acc, drop


class PerformanceAnalyst(BaseAgent):
    name = "Performance"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.pc = ctx.cfg.performance.to_dict()
        self.start_ms = self.clock.now_ms()
        self.trades: deque[dict] = deque(maxlen=MAX_TRADES)
        self.sigmk: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_SIGNALS_PER_STRAT))
        self._pending: list[tuple[int, int, Signal, float]] = []
        self._pseq = 0
        self.strat_family: dict[str, str] = {}
        self.weight = {s: 1.0 for s in STRATEGIES}
        self.kappa = {s: self.pc["kappa"]["prior"] for s in STRATEGIES}
        self.size_mult = {s: 1.0 for s in STRATEGIES}
        self.bench: dict[str, dict] = {}          # strat -> {until_ts, since_ts, duration_s}
        self.bench_count: dict[str, int] = defaultdict(int)
        self.probation: dict[str, dict] = {}      # strat -> {vals, wts, duration_s}
        self.coin_addon: dict[str, float] = defaultdict(float)
        self.coin_bench: dict[str, int] = {}
        self.changes: list[dict] = []
        self.new_trades = 0
        self.risk_state = "NORMAL"
        self.regime: Any = None
        self.exec_stats: Any = None
        self.fill_markouts: deque = deque(maxlen=5000)
        self.rejects: dict[str, int] = defaultdict(int)
        self.decisions = {"approved": 0, "rejected": 0}
        self.seq = 0
        self.mode = "rules"
        self.last_stats: dict = {}
        self.last_llm: dict = {}
        self.last_report_ms = self.start_ms
        self.commentary = ""
        self.warm_start = False                   # True after import_state: skip the warm-up freeze

    # ------------------------------------------------------------ persistence (bot.learn.brain)
    def export_state(self) -> dict:
        return {"v": 1, "weight": dict(self.weight), "kappa": dict(self.kappa), "size_mult": dict(self.size_mult),
                "bench": {s: dict(v) for s, v in self.bench.items()}, "bench_count": dict(self.bench_count),
                "probation": {s: {**v, "vals": list(v["vals"]), "wts": list(v["wts"])}
                              for s, v in self.probation.items()},
                "coin_addon": {c: v for c, v in self.coin_addon.items() if v}, "coin_bench": dict(self.coin_bench)}

    def import_state(self, d: dict) -> None:
        """Restore learned state. Bench entries whose until_ts has passed are kept: the next
        cycle's _release_bench moves them to probation. Marks the agent as warm-started."""
        if not isinstance(d, dict):
            return
        pc = self.pc

        def num(x: Any) -> float | None:
            try:
                x = float(x)
            except (TypeError, ValueError):
                return None
            return x if math.isfinite(x) else None

        for attr, bk in (("weight", "weight"), ("kappa", "kappa"), ("size_mult", "size_mult")):
            tgt = getattr(self, attr)
            for s, v in (d.get(attr) or {}).items():
                v = num(v)
                if s in STRATEGIES and v is not None:
                    tgt[s] = _clamp(v, pc[bk]["min"], pc[bk]["max"])
        for s, v in (d.get("bench") or {}).items():
            try:
                self.bench[s] = {"until_ts": int(v["until_ts"]), "since_ts": int(v.get("since_ts", v["until_ts"])),
                                 "duration_s": float(v.get("duration_s", pc["bench"]["duration_s"]))}
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
        for s, v in (d.get("bench_count") or {}).items():
            if (v := num(v)) is not None:
                self.bench_count[s] = int(v)
        for s, v in (d.get("probation") or {}).items():
            try:
                vals, wts = [float(x) for x in v["vals"]], [float(x) for x in v["wts"]]
                if len(vals) != len(wts):
                    continue
                self.probation[s] = {"vals": vals, "wts": wts, "duration_s": float(v["duration_s"]),
                                     "since_ts": int(v.get("since_ts", 0))}
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
        for c, v in (d.get("coin_addon") or {}).items():
            v = num(v)
            if v is not None:
                self.coin_addon[c] = _clamp(v, 0.0, pc["coin"]["addon_max"])
        for c, v in (d.get("coin_bench") or {}).items():
            if (v := num(v)) is not None:
                self.coin_bench[c] = int(v)
        self.warm_start = True

    # ------------------------------------------------------------ lifecycle
    async def on_start(self) -> None:
        self._sub = self.bus.subscribe(list(TOPICS), name=self.name, maxsize=50_000)
        self._prompt = PROMPT_PATH.read_bytes().decode("utf-8") if PROMPT_PATH.exists() else ""
        self.every(self.pc["interval_s"], self.cycle, name="cycle")
        self.every(1.0, lambda: self.sample_signals(self.clock.now_ms()), name="markouts")
        self._publish_weights("")

    async def run(self) -> None:
        while True:
            batch = await self._sub.get_batch(1024, max_wait_ms=1000)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                try:
                    self.handle(env.topic, env.msg)
                except Exception as e:
                    self.record_error(e, f"handle:{env.topic}")
            if len(batch) >= 64:
                await asyncio.sleep(0)

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, "benched": {k: v["until_ts"] for k, v in self.bench.items()},
                "probation": list(self.probation), "trades": len(self.trades), "new_trades": self.new_trades,
                "pending_signal_checks": len(self._pending), "changes": self.changes[-200:]}

    # ------------------------------------------------------------ inputs
    def handle(self, topic: str, msg: Any) -> None:
        if topic == "roundtrip":
            self.on_roundtrip(msg)
        elif topic == "signal":
            self.on_signal(msg)
        elif topic == "fill.markout":
            self.fill_markouts.append(msg)
        elif topic == "exec.stats":
            self.exec_stats = msg
        elif topic == "intent.decision":
            if getattr(msg, "approved", False):
                self.decisions["approved"] += 1
            else:
                self.decisions["rejected"] += 1
                for c in getattr(msg, "checks_failed", ()) or ():
                    self.rejects[c] += 1
        elif topic == "regime":
            self.regime = msg
        elif topic == "risk.state":
            self.risk_state = getattr(msg, "state", self.risk_state)

    def on_roundtrip(self, rt: RoundTrip) -> None:
        rows = ps.attribute(rt)
        for r in rows:
            self.strat_family[r["strategy"]] = r["family"]
            pr = self.probation.get(r["strategy"])
            if pr is not None and not rt.explore:
                pr["vals"].append(rt.net_bps)
                pr["wts"].append(r["share"])
        self.trades.append({
            "ts": rt.close_ts, "coin": rt.coin, "side": rt.side, "net_bps": rt.net_bps,
            "gross_bps": rt.gross_bps, "fees_bps": rt.fees_bps, "funding_bps": rt.funding_bps,
            "mfe_bps": rt.mfe_bps, "mae_bps": rt.mae_bps, "regime": rt.regime,
            "hour": int(rt.close_ts // 3_600_000) % 24, "exit_reason": rt.exit_reason,
            "tactic": rt.entry_tactic, "family": rt.dominant_family, "explore": rt.explore, "attrib": rows})
        self.new_trades += 1

    def on_signal(self, sig: Signal) -> None:
        self.strat_family[sig.strategy] = sig.family
        ref = sig.ref_px
        if ref <= 0:
            ref = self._mid(sig.coin) or 0.0
        if ref <= 0:
            return
        self._pseq += 1
        heapq.heappush(self._pending, (sig.ts + int(sig.horizon_s * 1000), self._pseq, sig, ref))

    def _mid(self, coin: str) -> float | None:
        try:
            st = self.ctx.market.states[coin]
            m = st.mid
            return float(m) if m and m > 0 else None
        except Exception:
            return None

    def sample_signals(self, now: int) -> int:
        n = 0
        while self._pending and self._pending[0][0] <= now:
            _, _, sig, ref = heapq.heappop(self._pending)
            mid = self._mid(sig.coin)
            if mid is None:
                continue
            real = ps.signal_markout_bps(sig.side, ref, mid)
            self.sigmk[sig.strategy].append((sig.ts, min(sig.edge_bps, 15.0), real, sig.strategy in self.bench))
            n += 1
        return n

    # ------------------------------------------------------------ change log
    def _change(self, now: int, kind: str, key: str, before: Any, after: Any, cause: str) -> None:
        if isinstance(before, float):
            before = round(before, 4)
        if isinstance(after, float):
            after = round(after, 4)
        ch = {"ts": now, "kind": kind, "key": key, "before": before, "after": after, "cause": cause}
        self.changes.append(ch)
        if len(self.changes) > 2000:
            del self.changes[:1000]
        self.publish("perf.changes", ch)

    # ------------------------------------------------------------ samples
    def _strategy_samples(self, now: int, mode: str) -> dict[str, tuple[list, list]]:
        """mode 'decay' (2 h half-life), 'recent' (unweighted last half-life), '15m', 'session'.
        Explore trades are excluded: they are negative-EV by design and judged by the EdgeBook/allocator.
        Only strategies the analyst governs (models.STRATEGIES) are returned; lab rules ('Rule:<id>') are
        governed by the lab's rollback."""
        hl = self.pc["half_life_s"] * 1000
        out: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
        for t in self.trades:
            if t.get("explore"):
                continue
            age = now - t["ts"]
            if mode == "decay":
                d = 0.5 ** (max(age, 0) / hl)
            elif mode == "recent":
                d = 1.0 if age <= hl else 0.0
            elif mode == "15m":
                d = 1.0 if age <= WIN_15M_S * 1000 else 0.0
            else:
                d = 1.0
            if d <= 1e-6:
                continue
            for r in t["attrib"]:
                if r["strategy"] not in self.weight:
                    continue
                v, w = out[r["strategy"]]
                v.append(t["net_bps"])
                w.append(r["share"] * d)
        return out

    def _family_samples(self, samples: dict) -> dict[str, ps.WStats]:
        fam: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
        for s, (v, w) in samples.items():
            f = self.strat_family.get(s)
            if f:
                fam[f][0].extend(v)
                fam[f][1].extend(w)
        return {f: ps.weighted_stats(v, w) for f, (v, w) in fam.items()}

    def compute_stats(self, now: int) -> dict:
        hl = self.pc["half_life_s"] * 1000
        windows = {"15m": lambda a: 1.0 if a <= WIN_15M_S * 1000 else 0.0,
                   "2h": lambda a: 0.5 ** (max(a, 0) / hl), "session": lambda a: 1.0}
        dims = ("coin", "regime", "hour", "exit_reason", "tactic", "side")
        res: dict = {}
        for wn, fn in windows.items():
            groups: dict[str, dict] = {d: defaultdict(lambda: ([], [])) for d in dims}
            groups["strategy"] = defaultdict(lambda: ([], []))
            groups["family"] = defaultdict(lambda: ([], []))
            groups["strategy_solo"] = defaultdict(lambda: ([], []))
            groups["strategy_pivotal"] = defaultdict(lambda: ([], []))
            groups["all"] = defaultdict(lambda: ([], []))
            groups["core_vs_fill_in"] = defaultdict(lambda: ([], []))
            for t in self.trades:
                w = fn(now - t["ts"])
                if w <= 1e-6:
                    continue
                for d in dims:
                    g = groups[d][str(t[d])]
                    g[0].append(t)
                    g[1].append(w)
                groups["all"]["all"][0].append(t)
                groups["all"]["all"][1].append(w)
                k = "fill_in" if t["explore"] else "core"
                groups["core_vs_fill_in"][k][0].append(t)
                groups["core_vs_fill_in"][k][1].append(w)
                for r in t["attrib"]:
                    for gk, key, ww in (("strategy", r["strategy"], w * r["share"]),
                                        ("family", r["family"], w * r["share"])):
                        groups[gk][key][0].append(t)
                        groups[gk][key][1].append(ww)
                    if r["solo"]:
                        groups["strategy_solo"][r["strategy"]][0].append(t)
                        groups["strategy_solo"][r["strategy"]][1].append(w)
                    if r["pivotal"]:
                        groups["strategy_pivotal"][r["strategy"]][0].append(t)
                        groups["strategy_pivotal"][r["strategy"]][1].append(w)
            res[wn] = {d: {k: ps.summarize(v[0], v[1]) for k, v in g.items()} for d, g in groups.items()}
        res["signals"] = {}
        for s, dq in self.sigmk.items():
            a = ps.aggregate_markouts((c, r) for _, c, r, _ in dq)
            res["signals"][s] = {k: round(v, 4) if isinstance(v, float) else v for k, v in a.items()}
        fm: dict[str, list] = defaultdict(list)
        for m in self.fill_markouts:
            if m.markout_bps is not None:
                fm[f"{m.role}:{m.liquidity}:{m.horizon_s}s"].append(m.markout_bps)
        res["fill_markouts"] = {k: {"n": len(v), "mean": round(sum(v) / len(v), 3)} for k, v in fm.items()}
        tot = self.decisions["approved"] + self.decisions["rejected"]
        res["funnel"] = {"decisions": tot, "approved": self.decisions["approved"],
                         "reject_reasons": dict(self.rejects),
                         "trades": len(self.trades)}
        if self.exec_stats is not None:
            es = self.exec_stats
            res["exec"] = {"entry_fill_ratio_50": es.entry_fill_ratio_50, "entry_markout5_50": es.entry_markout5_50,
                           "taker_entry_share_1h": es.taker_entry_share_1h, "reject_ratio_50": es.reject_ratio_50}
        return res

    # ------------------------------------------------------------ freeze
    def freeze_reason(self, now: int) -> str | None:
        if self.risk_state in ("HALTED", "FLATTEN"):
            return f"risk {self.risk_state}"
        if not self.warm_start and now - self.start_ms < self.pc["freeze"]["warmup_s"] * 1000:
            return "warmup"
        if self.new_trades < self.pc["freeze"]["min_new_trades"]:
            return "few_new_trades"
        return None

    # ------------------------------------------------------------ main cycle
    async def cycle(self) -> PerfWeights:
        now = self.clock.now_ms()
        self.sample_signals(now)
        self.last_stats = self.compute_stats(now)
        frozen = self.freeze_reason(now)
        hard_frozen = frozen is not None and frozen != "few_new_trades"
        pc = self.pc
        pr, wc = pc["prior"], pc["weight"]

        # posterior per strategy on the 2 h window
        dec = self._strategy_samples(now, "decay")
        fam = self._family_samples(dec)
        post: dict[str, dict] = {}
        for s in STRATEGIES:
            v, w = dec.get(s, ([], []))
            st = ps.weighted_stats(v, w)
            f = fam.get(self.strat_family.get(s, ""))
            mu0 = ps.family_prior(f.n, f.mean, pr["family_pool"], pr["family_pool_clamp_bps"], pr["n0"]) if f else 0.0
            mu, tau, p = ps.posterior(st.n, st.mean, st.sd, mu0, pr["n0"], pr["sigma_floor_bps"])
            post[s] = {"n": st.n, "mean": st.mean, "sd": st.sd, "mu0": mu0, "mu": mu, "tau": tau, "P": p}
        self.posteriors = post

        # releases from bench run regardless of freeze (time-based)
        self._release_bench(now)

        if not hard_frozen:
            self._weight_rule(now, post, toward_one_only=(frozen == "few_new_trades"))
        if frozen is None:
            self._probation_check(now, post)
            self._bench_rule(now, post)
            self._coin_rule(now)
        if not hard_frozen:
            self._kappa_rule(now)

        commentary = ""
        report_due = now - self.last_report_ms >= pc["report_interval_s"] * 1000
        llm = self.ctx.services.get("llm") if isinstance(self.ctx.services, dict) else None
        self.mode = "rules"
        if llm is not None and getattr(llm, "available", False) and self._budget_ok(llm):
            out = await self._call_llm(llm, now, post)
            if out is not None:
                self.mode = "llm"
                acc, dropped = validate_llm(out, self._llm_ctx(now, post), pc["llm_bounds"])
                self.last_llm = {"accepted": acc, "dropped": dropped, "ts": now}
                if frozen is None:
                    self.apply_llm(now, acc)
                commentary = acc["commentary"]
        if report_due:
            self.last_report_ms = now
            if not commentary:
                commentary = self._rules_commentary(post, frozen)
            self.commentary = commentary
        else:
            commentary = ""
        if frozen is None:
            self.new_trades = 0
        return self._publish_weights(commentary)

    # ------------------------------------------------------------ rules
    def _weight_rule(self, now: int, post: dict, toward_one_only: bool) -> None:
        wc = self.pc["weight"]
        steps = {}
        for s in STRATEGIES:
            if s in self.bench or s in self.probation:
                continue
            w = self.weight[s]
            w_star = ps.weight_target(post[s]["P"])
            st = ps.weight_step(w, w_star, wc["gain"], wc["max_step"], wc["dead_band"])
            if toward_one_only and not (abs(w + st - 1.0) < abs(w - 1.0)):
                continue
            if st:
                steps[s] = st
        for s, st in ps.apply_turnover_cap(steps, wc["turnover_cap"]).items():
            before = self.weight[s]
            after = _clamp(before + st, wc["min"], wc["max"])
            if abs(after - before) > 1e-9:
                self.weight[s] = after
                self._change(now, "weight", s, before, after,
                             f"rule P={post[s]['P']:.3f} n={post[s]['n']:.1f}" + (" decay" if toward_one_only else ""))

    def _bench_inputs(self, now: int) -> dict[str, ps.BenchInput]:
        rec = self._strategy_samples(now, "recent")
        out = {}
        for s, (v, w) in rec.items():
            st = ps.weighted_stats(v, w)
            h1, h2 = ps.split_half(v, w)
            out[s] = ps.BenchInput(st.n, st.mean, st.sd, h1, h2)
        return out

    def _bench_rule(self, now: int, post: dict) -> None:
        b = self.pc["bench"]
        inputs = {s: v for s, v in self._bench_inputs(now).items() if s not in self.bench and s not in self.probation}
        mu0 = {s: post[s]["mu0"] for s in post}
        to_bench, refused = ps.bench_decide(inputs, len(self.bench), min_n=b["min_n"], p_pos_max=b["p_pos_max"],
                                            bh_q=b["bh_q"], max_benched=b["max_benched"], mu0=mu0,
                                            n0=self.pc["prior"]["n0"], s_floor=self.pc["prior"]["sigma_floor_bps"])
        for s in to_bench:
            self.bench_strategy(now, s, b["duration_s"], "rule: BH + P<0.10 + split-half")
        for s in refused:
            self._change(now, "bench_refused", s, None, None, f"max_benched {b['max_benched']} reached")

    def bench_strategy(self, now: int, s: str, duration_s: float, cause: str) -> bool:
        b = self.pc["bench"]
        if s in self.bench:
            return False
        if len(self.bench) >= b["max_benched"]:
            self._change(now, "bench_refused", s, None, None, f"max_benched {b['max_benched']} reached")
            return False
        self.probation.pop(s, None)
        self.bench[s] = {"until_ts": now + int(duration_s * 1000), "since_ts": now, "duration_s": duration_s}
        self.bench_count[s] += 1
        self._change(now, "bench", s, None, self.bench[s]["until_ts"], f"{cause}; {duration_s:.0f} s")
        return True

    def _release_bench(self, now: int) -> None:
        pb = self.pc["bench"]["probation"]
        for s in [k for k, v in self.bench.items() if v["until_ts"] <= now]:
            info = self.bench.pop(s)
            self._change(now, "unbench", s, info["until_ts"], None, "bench expired -> probation")
            self._start_probation(now, s, info["duration_s"])

    def _start_probation(self, now: int, s: str, duration_s: float) -> None:
        pb = self.pc["bench"]["probation"]
        if s not in self.weight:          # not an analyst strategy (e.g. a lab rule): no probation weights
            return
        self.probation[s] = {"vals": [], "wts": [], "duration_s": duration_s, "since_ts": now}
        bw, bs = self.weight[s], self.size_mult[s]
        self.weight[s], self.size_mult[s] = pb["weight"], pb["size_mult"]
        self._change(now, "weight", s, bw, pb["weight"], "probation")
        self._change(now, "size_mult", s, bs, pb["size_mult"], "probation")

    def _probation_check(self, now: int, post: dict) -> None:
        pb = self.pc["bench"]["probation"]
        pr = self.pc["prior"]
        for s in list(self.probation):
            p = self.probation[s]
            st = ps.weighted_stats(p["vals"], p["wts"])
            if st.n < pb["trades"]:
                continue
            _, _, P = ps.posterior(st.n, st.mean, st.sd, 0.0, pr["n0"], pr["sigma_floor_bps"])
            if P < pb["fail_p_pos"]:
                dur = min(p["duration_s"] * 2, self.pc["bench"]["max_duration_s"])
                self.probation.pop(s)
                self.bench_strategy(now, s, dur, f"probation failed P={P:.3f}")
            else:
                self.probation.pop(s)
                before = self.size_mult.get(s, 1.0)
                if s in self.size_mult:
                    self.size_mult[s] = 1.0
                self._change(now, "size_mult", s, before, 1.0, f"probation passed P={P:.3f}")

    def _coin_rule(self, now: int) -> None:
        c = self.pc["coin"]
        pr = self.pc["prior"]
        for coin in [k for k, v in self.coin_bench.items() if v <= now]:
            self._change(now, "coin_unbench", coin, self.coin_bench.pop(coin), None, "expired")
        hl = self.pc["half_life_s"] * 1000
        by: dict[str, list] = defaultdict(list)
        for t in self.trades:
            if now - t["ts"] <= hl and not t.get("explore"):    # explore trades lose by design
                by[t["coin"]].append(t["net_bps"])
        for coin, v in by.items():
            st = ps.weighted_stats(v)
            _, _, P = ps.posterior(st.n, st.mean, st.sd, 0.0, pr["n0"], pr["sigma_floor_bps"])
            before = self.coin_addon[coin]
            after = before
            if st.n >= c["up_min_n"] and P < c["up_p_pos"]:
                after = min(c["addon_max"], before + c["addon_step_up"])
            elif P >= c["down_p_pos"]:
                after = max(0.0, before - c["addon_step_down"])
            if after != before:
                self.coin_addon[coin] = after
                self._change(now, "coin_addon", coin, before, after, f"P={P:.3f} n={st.n:.0f}")
            if st.n >= c["bench_min_n"] and P < c["bench_p_pos"] and coin not in self.coin_bench:
                self.coin_bench[coin] = now + c["bench_s"] * 1000
                self._change(now, "coin_bench", coin, None, self.coin_bench[coin], f"P={P:.3f} n={st.n:.0f}")

    def _kappa_rule(self, now: int) -> None:
        k = self.pc["kappa"]
        for s, dq in self.sigmk.items():
            if s not in self.kappa:
                continue
            a = ps.aggregate_markouts((c, r) for _, c, r, _ in dq)
            raw, shrunk, new = ps.kappa_update(a["n"], a["claimed_sum"], a["realised_sum"], self.kappa[s],
                                               prior=k["prior"], prior_n=k["prior_n"], min_signals=k["min_signals"],
                                               max_step=k["max_step"], lo=k["min"], hi=k["max"])
            if abs(new - self.kappa[s]) > 1e-9:
                before = self.kappa[s]
                self.kappa[s] = new
                self._change(now, "kappa", s, before, new, f"raw {raw:.3f} shrunk {shrunk:.3f} n {a['n']}")

    # ------------------------------------------------------------ LLM
    def _budget_ok(self, llm: Any) -> bool:
        bg = self.ctx.services.get("budget") or getattr(llm, "budget", None)
        if bg is None:
            return True
        try:
            if bg.degraded("performance"):
                return False
            return bool(bg.allow("performance", 0.25))
        except Exception:
            return False

    def _llm_ctx(self, now: int, post: dict) -> dict:
        hl = self.pc["half_life_s"] * 1000
        coin_n: dict[str, int] = defaultdict(int)
        for t in self.trades:
            if now - t["ts"] <= hl:
                coin_n[t["coin"]] += 1
        benched = {}
        for s, info in self.bench.items():
            sh = [r for ts, _, r, b in self.sigmk.get(s, ()) if b and ts >= info["since_ts"]]
            benched[s] = {"since_ts": info["since_ts"], "shadow_n": len(sh),
                          "shadow_mean": sum(sh) / len(sh) if sh else 0.0}
        return {"strat": post, "coin": {c: {"n": n} for c, n in coin_n.items()}, "benched": benched, "now": now}

    async def _call_llm(self, llm: Any, now: int, post: dict) -> dict | None:
        lc = self.cfg.llm
        payload = {
            "now_ms": now, "risk_state": self.risk_state, "new_trades_since_last_cycle": self.new_trades,
            "strategies": {s: {**{k: round(v, 4) for k, v in post[s].items()}, "weight": round(self.weight[s], 3),
                               "kappa": round(self.kappa[s], 3), "size_mult": self.size_mult[s],
                               "family": self.strat_family.get(s, ""),
                               "benched_until": self.bench.get(s, {}).get("until_ts"),
                               "probation": s in self.probation} for s in STRATEGIES},
            "coin_threshold_addon_bps": dict(self.coin_addon), "coin_benched": dict(self.coin_bench),
            "stats": self.last_stats, "llm_context": self._llm_ctx(now, post)["benched"],
            "recent_changes": self.changes[-30:],
        }
        try:
            return await llm.call(agent="performance", model=lc.sonnet_model, system_text=self._prompt_text(),
                                  user_text=json.dumps(payload, default=str), schema=LLM_SCHEMA,
                                  max_tokens=lc.max_tokens.performance, timeout_s=lc.timeouts_s.performance,
                                  purpose="performance_review")
        except Exception as e:
            self.log.warning("llm call failed: %s", e)
            return None

    def _prompt_text(self) -> str:
        p = getattr(self, "_prompt", None)
        if p is None:
            p = PROMPT_PATH.read_bytes().decode("utf-8") if PROMPT_PATH.exists() else ""
            self._prompt = p
        return p

    def apply_llm(self, now: int, acc: dict) -> None:
        wc, sc = self.pc["weight"], self.pc["size_mult"]
        for s, d in acc["weight_nudges"].items():
            if s in self.bench:
                continue
            before = self.weight[s]
            after = _clamp(before + d, wc["min"], wc["max"])
            if after != before:
                self.weight[s] = after
                self._change(now, "weight", s, before, after, f"llm nudge {d:+.3f}")
        for s, d in acc["size_nudges"].items():
            before = self.size_mult[s]
            after = _clamp(before + d, sc["min"], sc["max"])
            if after != before:
                self.size_mult[s] = after
                self._change(now, "size_mult", s, before, after, f"llm nudge {d:+.3f}")
        for s in acc["bench"]:
            self.bench_strategy(now, s, self.pc["bench"]["duration_s"], "llm bench")
        for s in acc["unbench"]:
            info = self.bench.pop(s, None)
            if info:
                self._change(now, "unbench", s, info["until_ts"], None, "llm unbench -> probation")
                self._start_probation(now, s, info["duration_s"])
        c = self.pc["coin"]
        for coin, d in acc["coin_threshold_nudges"].items():
            before = self.coin_addon[coin]
            after = _clamp(before + d, 0.0, c["addon_max"])
            if after != before:
                self.coin_addon[coin] = after
                self._change(now, "coin_addon", coin, before, after, f"llm nudge {d:+.2f}")

    def _rules_commentary(self, post: dict, frozen: str | None) -> str:
        a = self.last_stats.get("2h", {}).get("all", {}).get("all", {"n": 0})
        best = sorted(post, key=lambda s: post[s]["P"], reverse=True)
        txt = (f"Rules mode. 2h window: n {a.get('n', 0)}, mean net {a.get('mean', 0)} bps"
               f"{', CI ' + str(a['ci95']) if 'ci95' in a else ''}. "
               f"Highest P: {best[0]} {post[best[0]]['P']:.2f}; lowest: {best[-1]} {post[best[-1]]['P']:.2f}. "
               f"Benched: {sorted(self.bench) or 'none'}. Freeze: {frozen or 'no'}.")
        return txt[: self.pc["llm_bounds"]["commentary_max_chars"]]

    # ------------------------------------------------------------ output
    def _publish_weights(self, commentary: str) -> PerfWeights:
        self.seq += 1
        pw = PerfWeights(
            ts=self.clock.now_ms(), seq=self.seq,
            strategy_weight={s: round(self.weight[s], 4) for s in STRATEGIES},
            strategy_kappa={s: round(self.kappa[s], 4) for s in STRATEGIES},
            strategy_size_mult={s: round(self.size_mult[s], 4) for s in STRATEGIES},
            benched={s: v["until_ts"] for s, v in self.bench.items()},
            coin_threshold_addon_bps={c: v for c, v in self.coin_addon.items() if v},
            coin_benched=dict(self.coin_bench), mode=self.mode, commentary=commentary)
        self.publish("perf.weights", pw)
        return pw
