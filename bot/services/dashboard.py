"""Local dashboard: plain ASGI app served by uvicorn on 127.0.0.1 (no frameworks,
no CDN). Live values come from in-memory state; control actions need the
per-run token printed in the log."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any

import uvicorn

from ..core.models import ControlMsg

log = logging.getLogger("bot.dashboard")
STATIC = Path(__file__).parent / "static" / "index.html"
CELLS_TTL_MS = 30_000      # /api/learning recomputes the EdgeBook cell ranking at most this often


def _j(x: Any) -> bytes:
    def conv(o):
        if hasattr(o, "__dataclass_fields__"):
            return {k: getattr(o, k) for k in o.__dataclass_fields__}
        if isinstance(o, (set, frozenset, tuple)):
            return list(o)
        if isinstance(o, float) and o != o:
            return None
        return str(o)
    def clean(o):
        if isinstance(o, float):
            return o if o == o and o not in (float("inf"), float("-inf")) else None
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o
    return json.dumps(clean(json.loads(json.dumps(x, default=conv))), allow_nan=False).encode()


def _safe(fn, default: Any = None) -> Any:
    """Optional learning services may be absent or half-built: never let one break the endpoint."""
    try:
        out = fn()
        return default if out is None else out
    except Exception as e:      # noqa: BLE001 - dashboard must keep serving
        log.debug("learning view: %s", e)
        return default


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


class Dashboard:
    def __init__(self, ctx, app):
        self.ctx = ctx
        self.app = app
        self.cfg = ctx.cfg
        self.token = secrets.token_hex(8)
        self.bus = ctx.bus
        self.rts: deque = deque(maxlen=300)
        self.fills: deque = deque(maxlen=300)
        self.equity: deque = deque(maxlen=20_000)
        self.incidents: deque = deque(maxlen=200)
        self.positions: dict[str, Any] = {}
        self.rts_1h: deque = deque(maxlen=5000)      # (close_ts, net_bps, explore) for the learning panel
        self.hourly: dict[int, list[float]] = {}     # hour start ms -> [n_proven, sum_proven, n_explore, sum_explore]
        self.changes: deque = deque(maxlen=100)      # "learn.change" messages (used when no brain is attached)
        self.server: uvicorn.Server | None = None
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        self.sub = self.bus.subscribe(["roundtrip", "fill", "account", "control", "position", "learn.change"],
                                      name="dashboard",
                                      maxsize=20_000)
        self.collector = asyncio.create_task(self._collect())
        cfg = uvicorn.Config(self.asgi, host=self.cfg.dashboard.host, port=self.cfg.dashboard.port,
                             log_level="warning", loop="none", lifespan="off", interface="asgi3")
        self.server = uvicorn.Server(cfg)
        self.server.install_signal_handlers = lambda: None   # type: ignore[assignment]
        self.task = asyncio.create_task(self.server.serve())
        log.warning("dashboard: http://%s:%d  (control token: %s)", self.cfg.dashboard.host, self.cfg.dashboard.port,
                    self.token)
        (self.ctx.services["run_dir"] / "dashboard_token.txt").write_text(self.token)

    async def stop(self) -> None:
        if self.server:
            self.server.should_exit = True
        if self.task:
            try:
                await asyncio.wait_for(self.task, 5)
            except Exception:
                pass
        self.collector.cancel()

    async def _collect(self) -> None:
        while True:
            for env in await self.sub.get_batch(2000, 1000):
                m = env.msg
                if env.topic == "roundtrip":
                    self.rts.append(m)
                    self.record_rt(m)
                elif env.topic == "learn.change":
                    self.changes.append(m)
                elif env.topic == "fill":
                    self.fills.append(m)
                elif env.topic == "account":
                    if not self.equity or m.ts - self.equity[-1][0] >= 5000:
                        self.equity.append((m.ts, round(m.equity_liq, 2), round(m.equity_mark, 2)))
                elif env.topic == "control":
                    self.incidents.append(m)
                elif env.topic == "position":
                    if m.status == "CLOSED":
                        self.positions.pop(m.coin, None)
                    else:
                        self.positions[m.coin] = m

    # ------------------------------------------------------------ data
    def summary(self) -> dict:
        now = int(time.time() * 1000)
        broker = self.ctx.services.get("broker")
        acct = broker.account() if broker else None
        rts = list(self.rts)
        last_h = [r for r in rts if now - r.close_ts <= 3_600_000]
        rs = self.bus.last("risk.state")
        agg = self.app.agents.get("Aggregator")
        llm = self.ctx.services.get("budget")
        lag = self.ctx.services.get("looplag")
        return {
            "run_id": self.app.run_id, "session": self.app.session, "elapsed_h": round((now - self.app.started_ms) / 3.6e6, 3),
            "config_hash": self.app.cfg_hash[:12], "mode": rs.state if rs else "?", "reasons": list(rs.reasons) if rs else [],
            "equity_liq": acct.equity_liq if acct else None, "equity_mark": acct.equity_mark if acct else None,
            "net_pnl": (acct.equity_liq - self.cfg.account.initial_capital_usd) if acct else None,
            "fees": acct.fees_usd if acct else 0, "leverage": acct.leverage if acct else 0,
            "open_positions": acct.open_positions if acct else 0, "open_orders": acct.open_orders if acct else 0,
            "rt_last_hour": len(last_h), "rt_total_shown": len(rts),
            "net_bps_last_hour": (sum(r.net_bps for r in last_h) / len(last_h)) if last_h else None,
            "win_rate_last_hour": (sum(1 for r in last_h if r.net_usd > 0) / len(last_h)) if last_h else None,
            "maker_exit_share": (sum(1 for r in last_h if r.exit_liquidity == "MAKER") / len(last_h)) if last_h else None,
            "theta_bps": agg.ctrl.theta if agg else None, "rate_flags": sorted(agg.ctrl.flags) if agg else [],
            "loop_lag_p99_ms": lag.p99() if lag else None,
            "llm_spent_usd": getattr(llm, "spent_total", None) if llm else None,
        }

    def agents(self) -> list:
        out = []
        for name, a in self.app.agents.items():
            h = a.health()
            out.append({"agent": name, "state": h.state, "progress_age_ms": h.progress_age_ms, "errors": h.errors,
                        "restarts": h.restarts, "p99_ms": h.handler_p99_ms, "msgs_in": h.msgs_in, "msgs_out": h.msgs_out,
                        "detail": h.detail})
        return out

    def md(self) -> list:
        st = self.ctx.market
        out = []
        for c in st.universe + sorted(st.draining):
            s = st.states.get(c)
            if s:
                out.append({"coin": c, "status": s.status, "mid": s.mid, "spread_bps": round(s.spread_bps, 3),
                            "sig60": round(s.sig(60), 2), "trades": len(s.trades),
                            "ref": round(s.ref_mid, 6) if s.ref_mid else None})
        return out

    def strategies(self) -> list:
        agg: dict[str, list[float]] = {}
        for r in self.rts:
            for c in r.contributions:
                a = agg.setdefault(c.strategy, [0.0, 0.0, 0.0])
                a[0] += c.share
                a[1] += c.share * r.net_bps
                a[2] += c.share * r.net_usd
        sched = self.app.agents.get("ScanScheduler")
        emits = sched.per_scanner_emits if sched else {}
        w = self.bus.last("perf.weights")
        return [{"strategy": k, "signals": emits.get(k, 0), "weighted_trades": round(v[0], 1),
                 "net_bps": round(v[1] / v[0], 2) if v[0] else None, "net_usd": round(v[2], 2),
                 "weight": (w.strategy_weight.get(k) if w else 1.0)} for k, v in
                sorted({**{k: [0.0, 0.0, 0.0] for k in emits}, **agg}.items())]

    # ------------------------------------------------------------ learning
    def _now(self) -> int:
        clock = getattr(self.ctx, "clock", None)
        return int(clock.now_ms()) if clock else int(time.time() * 1000)

    def record_rt(self, r) -> None:
        """Keep a long, light record of round trips (the 300-entry deque is too short at 500/h)."""
        ts, nb, ex = int(r.close_ts), float(r.net_bps), bool(getattr(r, "explore", False))
        self.rts_1h.append((ts, nb, ex))
        h = self.hourly.setdefault(ts // 3_600_000 * 3_600_000, [0, 0.0, 0, 0.0])
        i = 2 if ex else 0
        h[i] += 1
        h[i + 1] += nb
        while len(self.hourly) > 336:            # two weeks of hours
            self.hourly.pop(min(self.hourly))

    def _warming(self, now: int) -> dict | None:
        """Live scanners still inside their warm-up window (None when there are no scanners)."""
        sched = self.app.agents.get("ScanScheduler") if self.app else None
        scs = [s for s in (getattr(sched, "scanners", None) or []) if not getattr(s, "shadow", False)]
        if not scs:
            return None
        left = [max(0.0, float(s.warmup_s) * float(getattr(s, "warmup_scale", 1.0)) - (now - s.start_ms) / 1000)
                for s in scs]
        return {"ready": sum(1 for x in left if x <= 0), "total": len(scs), "next_ready_s": round(min(left)),
                "all_ready_s": round(max(left))}

    def _edge_cells(self, eb, now: int) -> tuple[list, list]:
        """EdgeBook top/bottom cells: one O(cells) scan on the trading loop at most every 30 s."""
        if eb is None:
            return [], []
        c = getattr(self, "_cells_cache", None)
        if c is not None and c[0] is eb and 0 <= now - c[1] < CELLS_TTL_MS:
            return c[2], c[3]
        if hasattr(eb, "extremes"):
            top, bottom = _safe(lambda: eb.extremes(now, n=10), ([], []))
        else:
            top, bottom = _safe(lambda: eb.top_cells(now, n=10), []), _safe(lambda: eb.bottom_cells(now, n=10), [])
        self._cells_cache = (eb, now, top, bottom)
        return top, bottom

    def learning(self) -> dict:
        """Everything the Learning panel shows; each part tolerates its service being absent."""
        now = self._now()
        sv = getattr(self.ctx, "services", None) or {}
        eb, lab, brain = sv.get("edgebook"), sv.get("lab"), sv.get("brain")
        agg = self.app.agents.get("Aggregator") if self.app else None
        rate = _safe(lambda: agg.gauges["rate_per_h"]) if agg is not None else None
        if rate is None and agg is not None:
            rate = _safe(lambda: round(type(agg.ctrl).rate(agg.opens, now)[0], 1))
        target = _safe(lambda: float(self.cfg.aggregator.controller.setpoint_per_h), 500.0)
        last = [r for r in self.rts_1h if now - r[0] <= 3_600_000]
        proven = [r[1] for r in last if not r[2]]
        explore = [r[1] for r in last if r[2]]
        hourly = [{"hour_ts": h, "n_proven": v[0], "proven_bps": round(v[1] / v[0], 3) if v[0] else None,
                   "n_explore": v[2], "explore_bps": round(v[3] / v[2], 3) if v[2] else None}
                  for h, v in sorted(self.hourly.items())]
        top, bottom = self._edge_cells(eb, now)
        if brain is not None:
            hist = [c for c in _safe(lambda: list(brain.recent_changes(100)), []) if isinstance(c, dict)]
        else:
            hist = [c for c in list(self.changes)[::-1] if isinstance(c, dict)]
        changes = hist[:20]
        promos = [c for c in hist if c.get("source") == "lab" or "promot" in str(c.get("kind", "")).lower()]
        return {
            "ts": now, "rate_per_h": rate, "target_per_h": target, "warming": _safe(lambda: self._warming(now)),
            "trades_1h": len(last), "explore_share_1h": round(len(explore) / len(last), 4) if last else None,
            "proven_bps_1h": _mean(proven), "explore_bps_1h": _mean(explore),
            "n_proven_1h": len(proven), "n_explore_1h": len(explore), "hourly": hourly,
            "top_cells": top, "bottom_cells": bottom,
            "leaderboard": _safe(lambda: lab.leaderboard(now), []) if lab is not None else [],
            "skills": _safe(lambda: lab.skills(), []) if lab is not None else [],
            "promotions": promos[:10], "changes": changes,
            "strategist_notes": _safe(lambda: brain.load("strategist_notes")) if brain is not None else None,
            "services": {k: sv.get(k) is not None for k in ("brain", "edgebook", "allocator", "exits", "lab")},
        }

    # ------------------------------------------------------------ ASGI
    async def asgi(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        path, method = scope["path"], scope["method"]
        status, body, ctype = 200, b"", "application/json"
        try:
            if path == "/" and method == "GET":
                body, ctype = STATIC.read_bytes(), "text/html; charset=utf-8"
            elif path == "/api/summary":
                body = _j(self.summary())
            elif path == "/api/equity":
                body = _j(list(self.equity))
            elif path == "/api/positions":
                body = _j(list(self.positions.values()))
            elif path == "/api/roundtrips":
                body = _j([{k: getattr(r, k) for k in ("coin", "side", "close_ts", "hold_s", "net_bps", "net_usd",
                                                       "exit_reason", "entry_liquidity", "exit_liquidity",
                                                       "dominant_family", "explore")} for r in list(self.rts)[-100:]][::-1])
            elif path == "/api/fills":
                body = _j(list(self.fills)[-100:][::-1])
            elif path == "/api/agents":
                body = _j(self.agents())
            elif path == "/api/md":
                body = _j(self.md())
            elif path == "/api/strategies":
                body = _j(self.strategies())
            elif path == "/api/learning":
                body = _j(self.learning())
            elif path == "/api/incidents":
                body = _j(list(self.incidents)[-50:][::-1])
            elif path == "/api/regime":
                body = _j(self.bus.last("regime"))
            elif path == "/api/health":
                rs = self.bus.last("risk.state")
                body = _j({"ok": True, "mode": rs.state if rs else "?"})
            elif path.startswith("/api/control/") and method == "POST":
                headers = dict(scope.get("headers") or [])
                if headers.get(b"x-dashboard-token", b"").decode() != self.token:
                    status, body = 403, _j({"error": "bad token"})
                else:
                    kind = path.rsplit("/", 1)[-1].upper()
                    if kind not in ("PAUSE", "RESUME", "FLATTEN", "SHUTDOWN"):
                        status, body = 400, _j({"error": "unknown action"})
                    else:
                        self.bus.publish("control", ControlMsg(int(time.time() * 1000), kind, "dashboard", "operator"))
                        body = _j({"ok": True, "action": kind})
            else:
                status, body = 404, _j({"error": "not found"})
        except Exception as e:
            status, body = 500, _j({"error": str(e)})
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", ctype.encode()), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})
