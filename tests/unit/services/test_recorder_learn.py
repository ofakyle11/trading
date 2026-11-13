import asyncio
import sqlite3
from types import SimpleNamespace

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.clock import ReplayClock
from bot.core.config import load_config
from bot.services.recorder import Recorder

T0 = 1_700_000_000_000


def outcome(i, **kw):
    d = {"signal_id": f"s{i}", "ts": T0 + i, "strategy": "MeanReversion", "mode": "REVERT", "family": "REVERT",
         "variant": "live", "shadow": False, "coin": "BTC", "side": 1, "claimed_bps": 4.0, "horizon_s": 30.0,
         "realised_half_bps": 1.0, "realised_bps": 2.5, "realised_double_bps": 3.0, "touch_fill": True,
         "regime": "RANGE", "trend": "with"}
    d.update(kw)
    return d


def make(tmp_path):
    cfg, _ = load_config()
    ctx = AgentContext(bus=Bus(), clock=ReplayClock(T0), cfg=cfg, market=SimpleNamespace(states={}))
    return Recorder(ctx, tmp_path / "rec.sqlite"), ctx


def test_outcomes_and_changes_flushed(tmp_path):
    rec, ctx = make(tmp_path)

    async def go():
        await rec.on_start()
        ctx.bus.publish("signal.outcome", outcome(1))
        ctx.bus.publish("signal.outcome", outcome(2, variant="MeanReversion#v1", shadow=True, touch_fill=None,
                                                  regime="", trend="flat", side=-1))
        ctx.bus.publish("learn.change", {"ts": T0 + 5, "kind": "promote", "subject": "MeanReversion",
                                         "after": {"z": 2.1}})
        ctx.bus.publish("learn.change", {"kind": "note"})          # no ts -> clock time
        for env in rec.sub.drain_nowait():
            rec._row(env.topic, env.msg)
        assert len(rec.rows["signal_outcomes"]) == 2 and len(rec.rows["learn_changes"]) == 2
        await rec.flush()
        assert not rec.rows.get("signal_outcomes")
        await rec.on_stop()

    asyncio.run(go())
    db = sqlite3.connect(tmp_path / "rec.sqlite")
    rows = db.execute("SELECT signal_id, variant, shadow, side, regime, trend, realised_bps, touch_fill "
                      "FROM signal_outcomes ORDER BY signal_id").fetchall()
    assert rows == [("s1", "live", 0, 1, "RANGE", "with", 2.5, 1),
                    ("s2", "MeanReversion#v1", 1, -1, "", "flat", 2.5, None)]
    ch = db.execute("SELECT ts, payload FROM learn_changes ORDER BY ts DESC").fetchall()
    assert ch[0][0] == T0 + 5 and '"promote"' in ch[0][1] and ch[1][0] == T0
    idx = {r[1] for r in db.execute("PRAGMA index_list(signal_outcomes)")}
    assert {"ix_so_strat", "ix_so_variant"} <= idx
    db.close()


def test_on_stop_drains_high_volume_outcomes(tmp_path):
    rec, ctx = make(tmp_path)

    async def go():
        await rec.on_start()
        for i in range(500):
            ctx.bus.publish("signal.outcome", outcome(i))
        ctx.bus.publish("signal", None)      # malformed message on another topic must not block the batch
        await rec.on_stop()

    asyncio.run(go())
    db = sqlite3.connect(tmp_path / "rec.sqlite")
    assert db.execute("SELECT COUNT(*) FROM signal_outcomes").fetchone()[0] == 500
    db.close()