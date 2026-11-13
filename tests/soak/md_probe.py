"""Live read-only probe of the market-data layer (no trading).

Usage: python -m tests.soak.md_probe [seconds] [coins...]
Prints book cadence, latency, trade-side agreement and reconciliation.
"""
from __future__ import annotations

import asyncio
import sys
import time

from bot.core.agent import AgentContext
from bot.core.bus import Bus
from bot.core.clock import LiveClock
from bot.core.config import load_config
from bot.core.logsetup import setup_logging
from bot.core.models import Universe, UniverseMember
from bot.data.market_data import MarketDataAgent
from bot.data.market_state import MarketStore


async def main(seconds: float, coins: list[str]) -> None:
    setup_logging(None, "INFO")
    cfg, _ = load_config(None, ["md.capture.enabled=false"])
    bus = Bus(retained=["universe", "md.status.*"])
    store = MarketStore(cfg.md.state)
    ctx = AgentContext(bus, LiveClock(), cfg, store, run_id="probe")
    md = MarketDataAgent(ctx)
    bus.publish("universe", Universe(int(time.time() * 1000), 1,
                                     tuple(UniverseMember(c, 1.0, i, "ACTIVE") for i, c in enumerate(coins))))
    books = bus.subscribe("md.book.*", name="probe.books")
    full_seen: dict[str, int] = {}
    await md.start()
    t_end = time.time() + seconds
    arrivals: dict[str, list[int]] = {}
    while time.time() < t_end:
        for env in await books.get_batch(1000, 500):
            arrivals.setdefault(env.msg.coin, []).append(env.msg.recv_ms)
        for c in coins:
            st = store.get(c)
            if st.full_book_ts:
                full_seen[c] = len(st.full_bids)
    md._quality_minute()
    print("\n=== probe results ===")
    for c in coins:
        st = store.get(c)
        a = arrivals.get(c, [])
        gaps = sorted(b - x for x, b in zip(a, a[1:]))
        p50 = gaps[len(gaps) // 2] if gaps else None
        p99 = gaps[int(0.99 * (len(gaps) - 1))] if gaps else None
        print(f"{c:6s} status={st.status:8s} mid={st.mid:.6g} spread={st.spread_bps:.2f}bps tick={st.tick_bps:.3f}bps "
              f"fast_books={len(a)} gap_p50={p50}ms p99={p99}ms full_levels={full_seen.get(c)} "
              f"trades={len(st.trades)} sig60={st.sig(60):.2f} candles={len(st.candles)}")
    print("status:", md.status())
    print("latency:", {k: (md._pct(list(v), .5), md._pct(list(v), .99), min(v) if v else None) for k, v in md.lat.items()})
    await md.stop()
    await md.rest.close()


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 45
    cs = sys.argv[2:] or ["BTC", "ETH", "SOL", "HYPE"]
    asyncio.run(main(secs, cs))
