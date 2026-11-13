"""Hourly and final reports from the run database.

Every report opens with PAPER TRADING - SIMULATED FILLS and the config hash,
splits core (edge-floor) trades from fill-in trades, shows optimistic / base /
pessimistic fill variants, and states the simulation limits. The final report
evaluates the acceptance gates and prints exactly one verdict.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from pathlib import Path

from ..core.config import PROJECT_DIR


def _q(con, sql, args=()):
    try:
        return con.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []


def _stats(rows: list[float]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "se": 0.0, "sum": 0.0}
    m = sum(rows) / n
    sd = statistics.pstdev(rows) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "se": sd / math.sqrt(n) if n > 1 else 0.0, "sum": sum(rows)}


def _block_bootstrap(by_hour: dict[int, list[float]], reps: int, seed: int = 1) -> tuple[float, float]:
    """95% CI of mean net bps per trade, resampling whole hours (trades within an hour are correlated)."""
    hours = [v for v in by_hour.values() if v]
    if len(hours) < 3:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        pick = [hours[rng.randrange(len(hours))] for _ in hours]
        flat = [x for h in pick for x in h]
        means.append(sum(flat) / len(flat))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


def analyse(db: Path, cfg, final: bool) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    R: dict = {}
    rts = _q(con, "SELECT coin, side, open_ts, close_ts, hold_s, gross_bps, fees_bps, funding_bps, net_bps, net_usd, "
                  "gross_usd, fees_usd, funding_usd, exit_reason, entry_liquidity, exit_liquidity, explore, "
                  "pess_entry_confirmed, pess_exit_confirmed, dominant_family, contributions, notional_usd, entry_tactic, "
                  "mfe_bps, mae_bps, regime FROM round_trips ORDER BY close_ts")
    cols = ["coin", "side", "open_ts", "close_ts", "hold_s", "gross_bps", "fees_bps", "funding_bps", "net_bps",
            "net_usd", "gross_usd", "fees_usd", "funding_usd", "exit_reason", "entry_liq", "exit_liq", "explore",
            "pess_entry", "pess_exit", "family", "contributions", "notional", "tactic", "mfe", "mae", "regime"]
    T = [dict(zip(cols, r)) for r in rts]
    R["trades"] = T
    if T:
        t0, t1 = T[0]["open_ts"], T[-1]["close_ts"]
    else:
        t0 = t1 = int(time.time() * 1000)
    runs = _q(con, "SELECT MIN(ts), MAX(ts) FROM account_snapshots")
    if runs and runs[0][0]:
        t0, t1 = min(t0, runs[0][0]), max(t1, runs[0][1])
    hours = max((t1 - t0) / 3_600_000, 1e-9)
    R["window"] = (t0, t1, hours)
    core = [t for t in T if not t["explore"]]
    fill = [t for t in T if t["explore"]]

    def block(ts: list[dict]) -> dict:
        net = [t["net_bps"] for t in ts]
        s = _stats(net)
        wins = [t for t in ts if t["net_usd"] > 0]
        losses = [t for t in ts if t["net_usd"] <= 0]
        gw = sum(t["net_usd"] for t in wins)
        gl = -sum(t["net_usd"] for t in losses)
        return {**s, "net_usd": sum(t["net_usd"] for t in ts), "gross_usd": sum(t["gross_usd"] for t in ts),
                "fees_usd": sum(t["fees_usd"] for t in ts), "funding_usd": sum(t["funding_usd"] for t in ts),
                "win_rate": len(wins) / len(ts) if ts else 0.0, "pf": gw / gl if gl > 0 else float("inf") if gw > 0 else 0.0,
                "avg_hold": statistics.mean(t["hold_s"] for t in ts) if ts else 0.0,
                "per_hour": len(ts) / hours}
    R["all"], R["core"], R["fill_in"] = block(T), block(core), block(fill)
    # hourly
    by_hour: dict[int, list[dict]] = defaultdict(list)
    for t in T:
        by_hour[t["close_ts"] // 3_600_000].append(t)
    R["hours"] = [(h, len(v), sum(t["net_usd"] for t in v), statistics.mean(t["net_bps"] for t in v),
                   sum(1 for t in v if t["net_usd"] > 0) / len(v)) for h, v in sorted(by_hour.items())]
    R["ci"] = _block_bootstrap({h: [t["net_bps"] for t in v] for h, v in by_hour.items()},
                               int(cfg.reports.bootstrap_resamples))
    # fill variants
    pess = []
    for t in T:
        if t["entry_liq"] == "MAKER" and not t["pess_entry"]:
            continue                     # entry would not have filled: trade did not happen
        if t["pess_exit"] == 0:
            # TP not confirmed: exit as taker at the 5 s markout proxy (lose the spread + taker fee difference)
            pess.append(t["net_usd"] - t["notional"] * (cfg.fees.taker_bps - cfg.fees.maker_bps) / 1e4
                        - t["notional"] * max(0.0, t["gross_bps"]) / 1e4 * 0.5)
        else:
            pess.append(t["net_usd"])
    R["pess_usd"] = sum(pess)
    R["pess_n"] = len(pess)
    opt_extra = _q(con, "SELECT COUNT(*) FROM orders WHERE role='ENTRY' AND status='CANCELED'")
    R["unfilled_entries"] = opt_extra[0][0] if opt_extra else 0
    # fee sensitivity: recompute fees per trade
    def refee(mk, tk):
        tot = 0.0
        for t in T:
            n = t["notional"]
            fe = (mk if t["entry_liq"] == "MAKER" else tk) + (mk if t["exit_liq"] == "MAKER" else tk)
            tot += t["gross_usd"] + t["funding_usd"] - n * fe / 1e4
        return tot
    R["fee_sens"] = {"1.5/4.5": refee(1.5, 4.5), "2.0/5.0": refee(2.0, 5.0), "0/4.5": refee(0.0, 4.5)}
    # breakdowns
    def group(key):
        g = defaultdict(list)
        for t in T:
            g[key(t)].append(t)
        return sorted(((k, len(v), sum(x["net_usd"] for x in v), statistics.mean(x["net_bps"] for x in v),
                        sum(1 for x in v if x["net_usd"] > 0) / len(v)) for k, v in g.items()), key=lambda r: -r[1])
    R["by_coin"] = group(lambda t: t["coin"])
    R["by_exit"] = group(lambda t: t["exit_reason"])
    R["by_family"] = group(lambda t: t["family"] or "?")
    R["by_tactic"] = group(lambda t: t["tactic"])
    strat = defaultdict(lambda: [0.0, 0.0, 0.0])   # weighted n, weighted net bps sum, net usd
    for t in T:
        try:
            cs = json.loads(t["contributions"] or "[]")
        except json.JSONDecodeError:
            cs = []
        for c in cs:
            sh = c.get("share", 0) if isinstance(c, dict) else 0
            name = c.get("strategy", "?") if isinstance(c, dict) else "?"
            strat[name][0] += sh
            strat[name][1] += sh * t["net_bps"]
            strat[name][2] += sh * t["net_usd"]
    R["by_strategy"] = sorted(((k, v[0], v[1] / v[0] if v[0] else 0.0, v[2]) for k, v in strat.items()),
                              key=lambda r: -r[1])
    sig = _q(con, "SELECT strategy, role, COUNT(*) FROM signals GROUP BY strategy, role")
    R["signals"] = sig
    # markouts
    R["markouts"] = _q(con, "SELECT role, liquidity, horizon_s, COUNT(markout_bps), AVG(markout_bps), AVG(ref_markout_bps) "
                            "FROM markouts GROUP BY role, liquidity, horizon_s ORDER BY role, liquidity, horizon_s")
    R["fill_reasons"] = _q(con, "SELECT reason, liquidity, COUNT(*) FROM fills WHERE kind='TRADE' GROUP BY reason, liquidity")
    R["entry_orders"] = _q(con, "SELECT status, COUNT(*) FROM orders WHERE role='ENTRY' GROUP BY status")
    R["rejects"] = _q(con, "SELECT reject_reason, COUNT(*) FROM orders WHERE status='REJECTED' GROUP BY reject_reason")
    R["risk_rejects"] = _q(con, "SELECT reason, COUNT(*) FROM intents WHERE approved=0 GROUP BY reason ORDER BY 2 DESC")
    R["intents"] = _q(con, "SELECT COUNT(*), SUM(approved) FROM intents")
    eq = _q(con, "SELECT ts, equity_liq, equity_mark, leverage FROM account_snapshots ORDER BY ts")
    R["equity"] = eq
    peak, mdd = -1e18, 0.0
    for _, e, _, _ in eq:
        peak = max(peak, e)
        mdd = min(mdd, e - peak)
    R["max_dd"] = mdd
    R["max_lev"] = max((r[3] for r in eq if r[3] is not None and r[3] < 1e6), default=0.0)
    R["eq_end"] = eq[-1][1] if eq else cfg.account.initial_capital_usd
    R["llm"] = _q(con, "SELECT agent, COUNT(*), SUM(cost_usd), SUM(ok) FROM llm_calls GROUP BY agent")
    R["incidents"] = _q(con, "SELECT ts, severity, source, code, message FROM incidents WHERE severity!='info' "
                             "ORDER BY ts DESC LIMIT 15")
    R["inc_counts"] = _q(con, "SELECT code, COUNT(*) FROM incidents GROUP BY code ORDER BY 2 DESC LIMIT 15")
    mdq = _q(con, "SELECT payload FROM md_quality ORDER BY ts")
    recon, side = [], []
    for (p,) in mdq:
        d = json.loads(p)
        if d.get("recon_pass") is not None:
            recon.append(d["recon_pass"])
        if d.get("side_agree_pooled") is not None:
            side.append(d["side_agree_pooled"])
        if d.get("side_agree_min") is not None:
            R.setdefault("side_min_list", []).append(d["side_agree_min"])
    R["recon_pass"] = statistics.mean(recon) if recon else None
    R["side_agree_min"] = min(side) if side else None
    R["regimes"] = _q(con, "SELECT market_label, COUNT(*) FROM regime_history GROUP BY market_label")
    R["weights_last"] = _q(con, "SELECT ts, mode, weights, benched, commentary FROM weights_history ORDER BY ts DESC LIMIT 1")
    R["health_bad"] = _q(con, "SELECT agent, COUNT(*) FROM agent_health WHERE state IN ('FAILED','DISABLED') GROUP BY agent")
    con.close()
    return R


def gates(R: dict, cfg) -> tuple[list[tuple[str, str, bool]], str]:
    t0, t1, hours = R["window"]
    T = R["trades"]
    g: list[tuple[str, str, bool]] = []
    g.append(("A1 duration >= 24 h", f"{hours:.2f} h", hours >= 24 - 0.01))
    g.append(("A4 trade-stream reconciliation >= 98%", _fmt((R["recon_pass"] or 0) * 100, 1) + "%",
              (R["recon_pass"] or 0) >= 0.98))
    g.append(("A10 trade-side agreement >= 90% (pooled, worst minute)", _fmt((R["side_agree_min"] or 0) * 100, 1) + "%",
              (R["side_agree_min"] or 0) >= 0.90))
    inv = [c for c, n in R["inc_counts"] if c == "invariant"]
    g.append(("A5 invariant violations = 0", str(len(inv)), not inv))
    llm_cost = sum((r[2] or 0) for r in R["llm"])
    g.append(("A12 LLM spend within cap", f"${llm_cost:.2f}", llm_cost <= cfg.llm.hard_cap_usd_24h))
    rate = R["all"]["per_hour"]
    g.append(("B1 mean 100-500 round trips/h", f"{rate:.1f}/h", 100 <= rate <= 500))
    busy = sum(1 for h in R["hours"] if h[1] >= 50)
    g.append(("B2 >= 20 of 24 hours with >= 50 trades", f"{busy}", busy >= 20))
    g.append(("B3 max leverage <= 3.15x", f"{R['max_lev']:.2f}x", R["max_lev"] <= 3.15))
    inside = sum(1 for t in T if 10 <= t["hold_s"] <= 300) / len(T) if T else 0.0
    g.append(("B4 >= 90% holds within 10 s - 5 min", f"{inside * 100:.1f}%", inside >= 0.90))
    a = R["all"]
    g.append(("C1 net PnL > 0", f"${a['net_usd']:.2f}", a["net_usd"] > 0))
    lo, hi = R["ci"]
    g.append(("C2 hourly-bootstrap 95% CI lower bound > 0", f"[{_fmt(lo)}, {_fmt(hi)}] bps", lo == lo and lo > 0))
    g.append(("C3 pessimistic-fill PnL > 0", f"${R['pess_usd']:.2f}", R["pess_usd"] > 0))
    g.append(("C4 max drawdown < 3%", f"${R['max_dd']:.2f}",
              R["max_dd"] > -0.03 * cfg.account.initial_capital_usd))
    prof_h = sum(1 for h in R["hours"] if h[2] > 0)
    g.append(("C5 >= 14 of 24 hours profitable", f"{prof_h}", prof_h >= 14))
    pos_strats = [s for s in R["by_strategy"] if s[1] >= 100 and s[2] > 0]
    top_share = max((s[3] for s in R["by_strategy"]), default=0.0) / a["net_usd"] if a["net_usd"] > 0 else 0.0
    g.append(("C7 breadth (>= 3 strategies positive on >= 100 trades, none > 60% of PnL)",
              f"{len(pos_strats)} positive, top share {top_share * 100:.0f}%", len(pos_strats) >= 3 and top_share <= 0.6))
    ok = {name.split(" ")[0]: passed for name, _, passed in g}
    A = all(v for k, v in ok.items() if k.startswith("A"))
    B = all(v for k, v in ok.items() if k.startswith("B"))
    C = all(v for k, v in ok.items() if k.startswith("C"))
    if not A:
        verdict = "INVALID"
    elif not B:
        verdict = "FAIL-ACTIVITY"
    elif not ok["C1"]:
        verdict = "FAIL-UNPROFITABLE"
    elif not (ok["C2"] and ok["C3"]):
        verdict = "PASS-FRAGILE"
    else:
        verdict = "PASS" if C else "PASS-FRAGILE"
    return g, verdict


LIMITS = """## Simulation limits
- Fills are simulated from public Hyperliquid L2 snapshots and trade prints; queue position is estimated, not observed.
- Our orders had no market impact; other participants could not react to them.
- Order latency was simulated (lognormal, median 400 ms, cap 1.5 s); real latency may differ.
- Fees are tier 0 (maker 1.5 bps, taker 4.5 bps) with no rebates or discounts.
- One day is one sample of market conditions. This is a measurement of a simulation, not evidence of live profitability, and not investment advice.
"""


def render(R: dict, cfg, cfg_hash: str, run_id: str, final: bool) -> str:
    t0, t1, hours = R["window"]
    ts = lambda ms: time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ms / 1000))
    a, c, f = R["all"], R["core"], R["fill_in"]
    L: list[str] = []
    L.append(f"# {'Final' if final else 'Interim'} report: {run_id}\n")
    L.append("**PAPER TRADING - SIMULATED FILLS.** "
             f"Config `{cfg_hash[:12]}`. Window {ts(t0)} to {ts(t1)} ({hours:.2f} h).\n")
    if final:
        g, verdict = gates(R, cfg)
        L.append(f"## Verdict: **{verdict}**\n")
    L.append("## Headline\n")
    L.append("| | All | Core (edge floor) | Fill-in (tagged) |\n|---|---|---|---|")
    for label, key, fmt in [("Round trips", "n", "{:.0f}"), ("Per hour", "per_hour", "{:.1f}"),
                            ("Net PnL $", "net_usd", "{:.2f}"), ("Gross PnL $", "gross_usd", "{:.2f}"),
                            ("Fees $", "fees_usd", "{:.2f}"), ("Funding $", "funding_usd", "{:.2f}"),
                            ("Mean net bps/trade", "mean", "{:.2f}"), ("Std err bps", "se", "{:.2f}"),
                            ("Win rate", "win_rate", "{:.1%}"), ("Profit factor", "pf", "{:.2f}"),
                            ("Avg hold s", "avg_hold", "{:.1f}")]:
        L.append(f"| {label} | {fmt.format(a[key])} | {fmt.format(c[key])} | {fmt.format(f[key])} |")
    lo, hi = R["ci"]
    L.append(f"\nHourly block-bootstrap 95% CI of mean net bps/trade: [{_fmt(lo)}, {_fmt(hi)}] "
             "(hours are the resampling unit; the effective sample is the number of hours, not trades).")
    L.append(f"Equity (liquidation value) at end: ${R['eq_end']:,.2f}; max drawdown ${R['max_dd']:.2f}; "
             f"max leverage {R['max_lev']:.2f}x.\n")
    L.append("## Fill-model variants\n")
    L.append(f"- **Base** (conservative rules): ${a['net_usd']:.2f} over {a['n']} trades.")
    L.append(f"- **Pessimistic** (twin: 2x queue, 2-tick trade-through, +400 ms; unconfirmed fills removed or "
             f"exited as taker): ${R['pess_usd']:.2f} over {R['pess_n']} trades.")
    L.append(f"- **Optimistic** (touch = fill) would have added fills on some of {R['unfilled_entries']} cancelled "
             "entry orders; not counted in any PnL.\n")
    L.append("Fee sensitivity (maker/taker bps -> net $): " +
             ", ".join(f"{k}: ${v:.2f}" for k, v in R["fee_sens"].items()) + "\n")
    if R["hours"]:
        L.append("## Hour by hour\n\n| Hour (UTC) | Trades | Net $ | Net bps/trade | Win rate |\n|---|---|---|---|---|")
        for h, n, usd, bps, wr in R["hours"]:
            L.append(f"| {time.strftime('%m-%d %H:00', time.gmtime(h * 3600))} | {n} | {usd:.2f} | {bps:.2f} | {wr:.0%} |")
        L.append("")
    for title, key in [("By strategy (share-weighted)", "by_strategy")]:
        L.append(f"## {title}\n\n| Strategy | Weighted trades | Net bps | Net $ |\n|---|---|---|---|")
        for k, n, bps, usd in R[key]:
            L.append(f"| {k} | {n:.1f} | {bps:.2f} | {usd:.2f} |")
        L.append("")
    for title, key in [("By coin", "by_coin"), ("By exit reason", "by_exit"), ("By dominant family", "by_family"),
                       ("By entry tactic", "by_tactic")]:
        L.append(f"## {title}\n\n| | Trades | Net $ | Net bps | Win rate |\n|---|---|---|---|---|")
        for k, n, usd, bps, wr in R[key][:30]:
            L.append(f"| {k} | {n} | {usd:.2f} | {bps:.2f} | {wr:.0%} |")
        L.append("")
    L.append("## Signals emitted\n\n| Strategy | Role | Count |\n|---|---|---|")
    for s, r, n in sorted(R["signals"], key=lambda x: -x[2]):
        L.append(f"| {s} | {r} | {n} |")
    L.append("\n## Execution quality\n")
    L.append("Entry orders by final status: " + ", ".join(f"{s}: {n}" for s, n in R["entry_orders"]))
    L.append("\nFills by reason: " + ", ".join(f"{r}/{l}: {n}" for r, l, n in R["fill_reasons"]))
    L.append("\nBroker rejects: " + (", ".join(f"{r}: {n}" for r, n in R["rejects"]) or "none"))
    it = R["intents"][0] if R["intents"] else (0, 0)
    L.append(f"\nIntents: {it[0]} sent, {it[1] or 0} approved. Risk rejects: " +
             (", ".join(f"{r}: {n}" for r, n in R["risk_rejects"][:10]) or "none"))
    L.append("\n## Markouts (signed in our favour, bps)\n\n| Role | Liquidity | Horizon s | n | HL mid | Binance mid |\n|---|---|---|---|---|---|")
    for role, liq, h, n, m, rm in R["markouts"]:
        L.append(f"| {role} | {liq} | {h} | {n} | {_fmt(m)} | {_fmt(rm)} |")
    L.append("\n## System\n")
    L.append(f"Trade-stream reconciliation pass rate: {_fmt((R['recon_pass'] or 0) * 100, 1)}%; "
             f"minimum trade-side agreement: {_fmt((R['side_agree_min'] or 0) * 100, 1)}%.")
    L.append("LLM: " + (", ".join(f"{a_}: {n} calls, ${c_ or 0:.3f}, {ok or 0} ok" for a_, n, c_, ok in R["llm"]) or "no calls (rule mode)"))
    L.append("Regime labels seen: " + (", ".join(f"{l}: {n}" for l, n in R["regimes"]) or "none"))
    if R["weights_last"]:
        w = R["weights_last"][0]
        L.append(f"\nLatest PerformanceAnalyst weights ({w[1]}): {w[2]}; benched: {w[3]}")
        if w[4]:
            L.append(f"\n> {w[4]}")
    L.append("\nIncident counts: " + (", ".join(f"{c_}: {n}" for c_, n in R["inc_counts"]) or "none"))
    if final:
        L.append("\n## Gates\n\n| Gate | Value | Pass |\n|---|---|---|")
        for name, val, ok in g:
            L.append(f"| {name} | {val} | {'yes' if ok else 'NO'} |")
        L.append("\nGates not measured automatically by this report (check the run log): A2 uptime and restarts, "
                 "A3 data coverage, A6 bus drops, A7 loop lag, A8 config hash unchanged, A9 venue, A11 liquidation.")
    L.append("\n" + LIMITS)
    return "\n".join(L)


def write_report(db: Path, cfg, cfg_hash: str, run_id: str, final: bool = False) -> Path | None:
    if not Path(db).exists():
        return None
    R = analyse(Path(db), cfg, final)
    out_dir = PROJECT_DIR / cfg.run.reports_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "final_report.md" if final else time.strftime("report_%Y%m%d_%H%M.md", time.gmtime())
    p = out_dir / name
    p.write_text(render(R, cfg, cfg_hash, run_id, final), encoding="utf-8")
    with open(out_dir / "round_trips.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if R["trades"]:
            keys = [k for k in R["trades"][0] if k != "contributions"]
            w.writerow(keys)
            for t in R["trades"]:
                w.writerow([t[k] for k in keys])
    if final:
        g, verdict = gates(R, cfg)
        (out_dir / "final_report.json").write_text(json.dumps(
            {"verdict": verdict, "gates": g, "all": R["all"], "core": R["core"], "fill_in": R["fill_in"],
             "ci": R["ci"], "pess_usd": R["pess_usd"], "fee_sens": R["fee_sens"], "max_dd": R["max_dd"]},
            default=str, indent=1), encoding="utf-8")
    return p
