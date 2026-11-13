"""Recorder: persists everything that matters to SQLite (WAL), batched.

Ledger tables (fills, orders, round trips, incidents) flush within
``critical_flush_ms``; everything else every ``flush_ms`` or ``flush_rows``.
A failed flush (3 retries) raises a critical incident: an unrecorded trade
must not exist.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import aiosqlite

from ..core.agent import BaseAgent
from ..core.bus import Overflow
from ..core.models import ControlMsg

CRITICAL = {"fills", "orders", "order_events", "round_trips", "incidents"}


def _j(x: Any) -> str:
    def conv(o):
        if hasattr(o, "__dataclass_fields__"):
            return {k: getattr(o, k) for k in o.__dataclass_fields__}
        if isinstance(o, (set, frozenset)):
            return list(o)
        return str(o)
    return json.dumps(x, default=conv, separators=(",", ":"))


class Recorder(BaseAgent):
    name = "Recorder"
    critical = True

    def __init__(self, ctx, db_path: Path):
        super().__init__(ctx)
        self.path = db_path
        self.c = self.cfg.recorder
        self.db: aiosqlite.Connection | None = None
        self.rows: dict[str, list[tuple]] = defaultdict(list)
        self.sql: dict[str, str] = {}
        self.last_flush = time.monotonic()
        self.last_crit = time.monotonic()
        self.last_acct = 0
        self.health_n: dict[str, int] = defaultdict(int)
        self.written = 0
        self.failures = 0

    async def on_start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = await aiosqlite.connect(self.path)
        schema = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
        await self.db.executescript(schema)
        await self.db.commit()
        topics = ["signal", "intent", "intent.decision", "order.request", "order.update", "fill", "fill.markout",
                  "roundtrip", "account", "risk.state", "md.quality", "md.gap", "regime", "perf.weights",
                  "perf.changes", "intel.item", "intel.score", "llm.call", "control", "universe",
                  "signal.outcome", "learn.change"]
        self.sub = self.bus.subscribe(topics, name="recorder", maxsize=self.cfg.bus.recorder_maxsize,
                                      overflow=Overflow.HALT, critical=False)
        self.hsub = self.bus.subscribe("health", name="recorder.health", maxsize=2048)
        self._prepare()

    def _prepare(self) -> None:
        cols = {
            "signals": 14, "intents": 23, "orders": 16, "order_events": 5, "fills": 16, "markouts": 8,
            "round_trips": 34, "account_snapshots": 12, "risk_state": 12, "agent_health": 10, "md_quality": 2,
            "md_gaps": 5, "regime_history": 6, "weights_history": 6, "perf_changes": 2, "intel_items": 7,
            "intel_scores": 12, "halts": 8, "llm_calls": 12, "incidents": 6, "universe_history": 4,
            "signal_outcomes": 17, "learn_changes": 2,
        }
        named = {"order_events": "(cloid,ts,status,filled_qty,detail)",
                 "llm_calls": "(ts,agent,model,purpose,in_tok,out_tok,cache_read_tok,cache_write_tok,cost_usd,latency_ms,ok,error)",
                 "incidents": "(ts,severity,source,code,message,detail)"}
        for t, n in cols.items():
            verb = "INSERT OR REPLACE" if t not in ("intents",) else "INSERT OR IGNORE"
            self.sql[t] = f"{verb} INTO {t}{named.get(t, '')} VALUES({','.join('?' * n)})"
        self.sql["intents_decision"] = ("UPDATE intents SET approved=?, approved_notional=?, reason=?, checks_failed=?, "
                                        "decided_ms=? WHERE id=?")
        self.sql["orders_update"] = ("UPDATE orders SET status=?, filled_qty=?, avg_px=?, reject_reason=?, "
                                     "cancel_reason=?, done_ms=? WHERE cloid=?")

    async def run(self) -> None:
        while True:
            batch = await self.sub.get_batch(5000, max_wait_ms=self.c.critical_flush_ms)
            self.beat()
            for env in batch:
                self.msgs_in += 1
                try:
                    self._row(env.topic, env.msg)
                except Exception as e:
                    self.record_error(e, f"row:{env.topic}")
            for env in self.hsub.drain_nowait():
                h = env.msg
                self.health_n[h.agent] += 1
                if self.health_n[h.agent] % 2 == 0:
                    self.rows["agent_health"].append((h.ts, h.agent, h.state, h.progress_age_ms, h.msgs_in, h.msgs_out,
                                                      h.errors, h.restarts, h.handler_p99_ms, _j(h.detail)[:4000]))
            now = time.monotonic()
            crit_due = any(self.rows.get(t) for t in CRITICAL) and (now - self.last_crit) * 1000 >= self.c.critical_flush_ms
            n = sum(len(v) for v in self.rows.values())
            if crit_due or n >= self.c.flush_rows or (now - self.last_flush) * 1000 >= self.c.flush_ms:
                await self.flush()

    def _row(self, topic: str, m: Any) -> None:
        R = self.rows
        if topic == "signal":
            R["signals"].append((m.id, m.ts, m.coin, m.side, m.strategy, m.mode, m.family, m.role, m.strength,
                                 m.edge_bps, m.horizon_s, m.ttl_ms, m.ref_px, _j(m.features)))
        elif topic == "intent":
            if m.kind == "ENTRY":
                R["intents"].append((m.id, m.ts, m.coin, m.side, m.notional_usd, m.e_gross_bps, m.e_net_bps,
                                     m.threshold_bps, m.tp_bps, m.sl_bps, m.max_hold_s, m.horizon_s, m.dominant_family,
                                     m.regime, m.agreement, int(m.explore), int(m.allow_taker), _j(m.contributions),
                                     None, None, None, None, None))
        elif topic == "intent.decision":
            R["intents_decision"].append((int(m.approved), m.notional_usd, m.reason, ",".join(m.checks_failed), m.ts,
                                          m.intent_id))
        elif topic == "order.request":
            if m.action == "NEW":
                R["orders"].append((m.cloid, m.ts, m.intent_id, m.coin, m.side, m.qty, m.price, m.tif,
                                    int(m.reduce_only), m.role, "SENT", 0.0, 0.0, None, None, None))
        elif topic == "order.update":
            R["order_events"].append((m.cloid, m.ts, m.status, m.filled_qty, m.reject_reason or m.cancel_reason))
            if m.status in ("FILLED", "CANCELED", "REJECTED"):
                R["orders_update"].append((m.status, m.filled_qty, m.avg_px, m.reject_reason, m.cancel_reason, m.ts,
                                           m.cloid))
        elif topic == "fill":
            R["fills"].append((m.fill_id, m.ts, m.cloid, m.intent_id, m.coin, m.side, m.qty, m.price, m.fee_usd,
                               m.liquidity, m.kind, m.reason, m.role, m.mid_at_fill,
                               None if m.pess_confirmed is None else int(m.pess_confirmed), m.funding_usd))
        elif topic == "fill.markout":
            R["markouts"].append((m.fill_id, m.horizon_s, m.ts, m.coin, m.role, m.liquidity, m.markout_bps,
                                  m.ref_markout_bps))
        elif topic == "roundtrip":
            R["round_trips"].append((m.position_id, m.intent_id, m.coin, m.side, m.qty, m.entry_vwap, m.exit_vwap,
                                     m.notional_usd, m.open_ts, m.close_ts, m.hold_s, m.gross_bps, m.fees_bps,
                                     m.funding_bps, m.net_bps, m.gross_usd, m.fees_usd, m.funding_usd, m.net_usd,
                                     m.mfe_bps, m.mae_bps, m.entry_liquidity, m.exit_liquidity, m.exit_reason,
                                     m.entry_tactic, m.regime, m.dominant_family, m.e_gross_bps, m.e_net_bps,
                                     m.threshold_bps, int(m.explore), int(bool(m.pess_entry_confirmed)),
                                     None if m.pess_exit_confirmed is None else int(m.pess_exit_confirmed),
                                     _j(m.contributions)))
        elif topic == "account":
            if m.ts - self.last_acct >= self.c.equity_snapshot_s * 1000:
                self.last_acct = m.ts
                R["account_snapshots"].append((m.ts, m.cash, m.equity_mark, m.equity_liq, m.gross_notional,
                                               m.net_notional, m.leverage, m.open_positions, m.open_orders,
                                               m.realized_pnl, m.fees_usd, m.funding_usd))
        elif topic == "risk.state":
            if m.seq % 5 == 0 or m.state != "NORMAL":
                R["risk_state"].append((m.ts, m.state, ",".join(m.reasons), m.equity_usd, m.pnl_15m_usd, m.pnl_day_usd,
                                        m.drawdown_usd, m.loss_streak, m.gross_usd, m.net_usd, m.beta_net_usd,
                                        m.n_positions))
        elif topic == "md.quality":
            R["md_quality"].append((m["ts"], _j(m)))
        elif topic == "md.gap":
            R["md_gaps"].append((int(time.time() * 1000), m["coin"], m["minute"], m["dv"], m["dn"]))
        elif topic == "regime":
            R["regime_history"].append((m.ts, m.mode, m.market_label, m.global_risk_mult, m.summary,
                                        _j({c: (r.regime, round(r.confidence, 2)) for c, r in m.coins.items()})))
        elif topic == "perf.weights":
            R["weights_history"].append((m.ts, m.mode, _j(m.strategy_weight), _j(m.benched), _j(m.strategy_kappa),
                                         m.commentary))
        elif topic == "perf.changes":
            R["perf_changes"].append((int(time.time() * 1000), _j(m)))
        elif topic == "intel.item":
            R["intel_items"].append((m.id, m.ts, m.source, m.domain, m.title[:500], m.url, ",".join(m.coins_hint)))
        elif topic == "intel.score":
            for e in m.events:
                R["intel_scores"].append((e.ts, e.item_id, e.coin, e.direction, e.magnitude, e.confidence, e.novelty,
                                          e.half_life_s, int(e.event_risk), e.category, e.scored_by, e.rationale[:300]))
            for h in m.halts:
                R["halts"].append((h.until_ts, h.scope, h.coin or "", h.mode, h.until_ts, h.reason[:200],
                                   int(h.provisional), int(h.scheduled)))
        elif topic == "llm.call":
            R["llm_calls"].append((m.ts, m.agent, m.model, m.purpose, m.in_tok, m.out_tok, m.cache_read_tok,
                                   m.cache_write_tok, m.cost_usd, m.latency_ms, int(m.ok), m.error[:500]))
        elif topic == "control":
            sev = (m.payload or {}).get("severity", "info") if m.kind == "INCIDENT" else "info"
            R["incidents"].append((m.ts, sev, m.source, m.kind, m.reason[:300], _j(m.payload)[:4000]))
        elif topic == "universe":
            R["universe_history"].append((m.ts, m.version, ",".join(m.all()), _j(m.members)[:20000]))
        elif topic == "signal.outcome":
            tf = m.get("touch_fill")
            R["signal_outcomes"].append((m.get("signal_id"), m.get("ts"), m.get("strategy"), m.get("mode"),
                                         m.get("family"), m.get("variant", "live"), int(bool(m.get("shadow"))),
                                         m.get("coin"), m.get("side"), m.get("regime") or "", m.get("trend") or "",
                                         m.get("claimed_bps"), m.get("horizon_s"), m.get("realised_half_bps"),
                                         m.get("realised_bps"), m.get("realised_double_bps"),
                                         None if tf is None else int(bool(tf))))
        elif topic == "learn.change":
            ts = m.get("ts") if isinstance(m, dict) else None
            R["learn_changes"].append((ts if ts is not None else self.clock.now_ms(), _j(m)[:20000]))

    async def flush(self) -> None:
        if not self.db:
            return
        rows, self.rows = self.rows, defaultdict(list)
        order = [t for t in rows if not t.endswith(("_decision", "_update"))] + \
                [t for t in rows if t.endswith(("_decision", "_update"))]
        prim = (int, float, str, bytes, type(None))
        for t in order:
            rows[t] = [tuple(v if isinstance(v, prim) else (int(v) if isinstance(v, bool) else _j(v)) for v in r)
                       for r in rows[t]]
        for attempt in range(3):
            try:
                for t in order:
                    if not rows[t]:
                        continue
                    try:
                        await self.db.executemany(self.sql[t], rows[t])
                    except Exception as e:
                        # one malformed table must not stop the ledger: write row by row, drop bad ones
                        self.log.error("recorder: table %s batch failed (%s); retrying row by row", t, e)
                        for r in rows[t]:
                            try:
                                await self.db.execute(self.sql[t], r)
                            except Exception as e2:
                                self.failures += 1
                                if t in CRITICAL:
                                    raise
                                self.log.error("recorder: dropped %s row: %s", t, e2)
                await self.db.commit()
                self.written += sum(len(v) for v in rows.values())
                break
            except Exception as e:
                self.failures += 1
                self.log.error("recorder flush failed (attempt %d): %s", attempt + 1, e)
                await asyncio.sleep(0.1)
        else:
            self.publish("control", ControlMsg(int(time.time() * 1000), "INCIDENT", self.name, "recorder_flush_failed",
                                               {"severity": "critical"}))
        self.last_flush = self.last_crit = time.monotonic()

    async def incident(self, severity: str, source: str, code: str, message: str, detail: dict | None = None) -> None:
        self.rows["incidents"].append((int(time.time() * 1000), severity, source, code, message, _j(detail or {})))

    async def kv(self, key: str, value: Any) -> None:
        if self.db:
            await self.db.execute("INSERT OR REPLACE INTO kv_state VALUES(?,?,?)", (key, _j(value), int(time.time() * 1000)))
            await self.db.commit()

    async def on_stop(self) -> None:
        for env in self.sub.drain_nowait():
            try:
                self._row(env.topic, env.msg)
            except Exception:
                pass
        await self.flush()
        if self.db:
            try:
                await self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass
            await self.db.close()
            self.db = None

    def status(self) -> dict[str, Any]:
        free_gb = shutil.disk_usage(self.path.parent).free / 2**30
        return {"written": self.written, "failures": self.failures, "free_gb": round(free_gb, 1),
                "backlog": self.sub.depth}
