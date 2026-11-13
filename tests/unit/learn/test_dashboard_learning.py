from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from bot.services.dashboard import Dashboard

NOW = 1_800_000_000_000


class FakeClock:
    def now_ms(self) -> int:
        return NOW


def make(services=None, agents=None) -> Dashboard:
    cfg = SimpleNamespace(aggregator=SimpleNamespace(controller=SimpleNamespace(setpoint_per_h=500)))
    ctx = SimpleNamespace(cfg=cfg, bus=None, clock=FakeClock(), services=services or {})
    return Dashboard(ctx, SimpleNamespace(agents=agents or {}))


def get(d: Dashboard, path: str) -> tuple[int, dict]:
    sent: list[dict] = []

    async def send(m):
        sent.append(m)

    asyncio.run(d.asgi({"type": "http", "path": path, "method": "GET"}, None, send))
    return sent[0]["status"], json.loads(sent[1]["body"])


def rt(ts: int, net: float, explore: bool):
    return SimpleNamespace(close_ts=ts, net_bps=net, explore=explore)


def test_learning_without_services():
    status, body = get(make(), "/api/learning")
    assert status == 200
    assert body["target_per_h"] == 500 and body["rate_per_h"] is None
    assert body["top_cells"] == [] and body["leaderboard"] == [] and body["skills"] == []
    assert body["changes"] == [] and body["promotions"] == [] and body["strategist_notes"] is None
    assert body["explore_share_1h"] is None and body["hourly"] == [] and body["warming"] is None


def test_learning_with_roundtrips_and_services():
    class Broken:
        def top_cells(self, now_ms, n=10):
            raise RuntimeError("boom")

        def bottom_cells(self, now_ms, n=10):
            return [{"cell": "OBI:taker|BTC|trend|with", "mean": -3.2, "n_eff": 40.0}]

    class Brain:
        def recent_changes(self, n=50):
            return [{"ts": NOW - 5, "source": "lab", "kind": "promote", "subject": "OBI", "before": {}, "after": {"z": 1.2},
                     "evidence": {}},
                    {"ts": NOW - 9, "source": "strategist", "kind": "rule", "subject": "Rule:r1", "before": None,
                     "after": None, "evidence": None}][:n]

        def load(self, key, default=None):
            return {"notes": "lean into OBI", "ts": NOW} if key == "strategist_notes" else default

    lab = SimpleNamespace(leaderboard=lambda now: [{"scanner": "OBI", "variant": "live", "n": 200, "mean": float("nan")}],
                          skills=lambda: [{"name": "Rule:r1", "n": 12}])
    agg = SimpleNamespace(gauges={"rate_per_h": 420.0})
    sched = SimpleNamespace(scanners=[SimpleNamespace(warmup_s=600, warmup_scale=1.0, start_ms=NOW - 60_000)])
    d = make({"edgebook": Broken(), "brain": Brain(), "lab": lab}, {"Aggregator": agg, "ScanScheduler": sched})
    for i in range(6):
        d.record_rt(rt(NOW - 60_000 * i, 2.0 if i % 2 else -1.0, explore=bool(i % 2)))
    d.record_rt(rt(NOW - 7_200_000, 5.0, False))          # outside the last hour, still in the hourly series
    status, b = get(d, "/api/learning")
    assert status == 200
    assert b["rate_per_h"] == 420.0 and b["trades_1h"] == 6 and b["explore_share_1h"] == 0.5
    assert b["proven_bps_1h"] == -1.0 and b["explore_bps_1h"] == 2.0
    assert len(b["hourly"]) >= 2 and sum(h["n_proven"] + h["n_explore"] for h in b["hourly"]) == 7
    assert b["top_cells"] == [] and b["bottom_cells"][0]["mean"] == -3.2
    assert b["leaderboard"][0]["mean"] is None                 # NaN is sanitised to null
    assert [p["kind"] for p in b["promotions"]] == ["promote"] and len(b["changes"]) == 2
    assert b["strategist_notes"]["notes"] == "lean into OBI"
    assert b["warming"] == {"ready": 0, "total": 1, "next_ready_s": 540, "all_ready_s": 540}


def test_learning_uses_bus_changes_without_brain():
    d = make()
    d.changes.append({"ts": NOW, "source": "lab", "kind": "promote", "subject": "Trend"})
    _, b = get(d, "/api/learning")
    assert b["promotions"][0]["subject"] == "Trend" and b["changes"][0]["kind"] == "promote"
