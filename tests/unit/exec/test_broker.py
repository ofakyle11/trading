"""Paper broker scenarios: queue model, trade-through, cross, post-only, latency,
cancel race, taker walk, reduce-only, fees, funding, invariants, determinism."""
from __future__ import annotations

import pytest

from bot.core.config import load_config
from bot.core.models import AssetCtx, Bbo, BookSnapshot, Level, OrderRequest, Trade, TradeBatch
from bot.data.market_state import MarketStore
from bot.data.spec import AssetSpec
from bot.exec.paper_broker import PaperExchange


class Clock:
    def __init__(self, t=1_000_000):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def env():
    cfg, _ = load_config(None, ["broker.funding_enabled=false"])
    store = MarketStore()
    store.specs["X"] = AssetSpec("X", 2, 20)
    store.universe = ["X"]
    st = store.get("X")
    st.spec = store.specs["X"]
    st.status = "OK"
    clk = Clock()
    out = []
    ex = PaperExchange(cfg, store, lambda t, m: out.append((t, m)), clk)
    ex.lat.draw = lambda: 400
    book(st, clk.t - 100, bids=[(100.00, 10), (99.99, 5)], asks=[(100.01, 8), (100.02, 5)])
    st.last_recv_ms = clk.t
    st.ctx = AssetCtx("X", clk.t, "ws", 100.0, 100.0, 100.0, 0.0001, 0.0, 1000, 1e7, 100)
    return cfg, store, st, clk, ex, out


def book(st, ts, bids, asks):
    st.apply_book(BookSnapshot("X", ts, ts, tuple(Level(p, s, 1) for p, s in bids),
                               tuple(Level(p, s, 1) for p, s in asks), "fast"))


def trade(ex, ts, px, sz, side):
    ex.on_trades(TradeBatch("X", ts, (Trade("X", ts, ts, px, sz, side, ts),)))


def fills(out):
    return [m for t, m in out if t == "fill"]


def updates(out, status=None):
    return [m for t, m in out if t == "order.update" and (status is None or m.status == status)]


def buy(ex, clk, px, qty=1.0, tif="ALO", cid="I-1:E:1:JOIN", reduce=False, role="ENTRY"):
    ex.submit(OrderRequest("NEW", cid, "X", 1, qty, px, tif, reduce, clk.t, "I-1", role))


def activate(ex, clk, ms=401):
    clk.t += ms
    ex.tick()


def test_queue_join_back_then_fill(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00, 2.0)
    activate(ex, clk)
    assert updates(out, "ACK")
    o = next(iter(ex.orders.values()))
    assert o.queue_ahead == 10
    trade(ex, clk.t + 1, 100.00, 4, -1)
    trade(ex, clk.t + 2, 100.00, 4, -1)
    assert not fills(out)
    trade(ex, clk.t + 3, 100.00, 5, -1)            # 13 > 10 ahead -> 3 excess, we need 2
    f = fills(out)
    assert len(f) == 1 and f[0].qty == 2.0 and f[0].reason == "QUEUE" and f[0].liquidity == "MAKER"


def test_buy_aggressor_print_never_fills_bid(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00)
    activate(ex, clk)
    trade(ex, clk.t + 1, 100.00, 50, +1)
    assert not fills(out)


def test_print_at_or_before_live_is_not_evidence(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00)
    live = clk.t + 400
    activate(ex, clk)
    trade(ex, live, 99.90, 5, -1)                  # ts == live_ms
    assert not fills(out)
    trade(ex, live + 1, 99.90, 5, -1)
    assert fills(out)[0].reason == "TRADE_THROUGH" and fills(out)[0].price == 100.00


def test_post_only_rejected_when_ask_drops_during_latency(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.005 if False else 100.00)     # valid tick for price 100 is 0.01
    book(st, clk.t + 200, bids=[(99.99, 10)], asks=[(100.00, 3)])
    activate(ex, clk)
    rej = updates(out, "REJECTED")
    assert rej and rej[0].reject_reason == "BadAloPx"


def test_size_decrease_bounds_queue_and_lock_never_fills(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00)
    activate(ex, clk)
    book(st, clk.t + 50, bids=[(100.00, 3)], asks=[(100.01, 8)])
    ex.on_book(BookSnapshot("X", clk.t + 50, clk.t + 50, st.bids, st.asks, "fast"))
    assert next(iter(ex.orders.values())).queue_ahead == 3
    ex.on_bbo(Bbo("X", clk.t + 60, clk.t + 60, 99.99, 1, 100.00, 2))   # lock: ask == our bid
    assert not fills(out)


def test_book_cross_fills_displayed_size(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00, 5.0)
    activate(ex, clk)
    ex.on_bbo(Bbo("X", clk.t + 60, clk.t + 60, 99.98, 1, 99.99, 2))
    f = fills(out)
    assert f and f[0].reason == "BOOK_CROSS" and f[0].qty == 2 and f[0].pess_confirmed is False


def test_cancel_race_fill_inside_cancel_window(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00)
    activate(ex, clk)
    ex.submit(OrderRequest("CANCEL", "c", "X", 0, 0, None, "ALO", False, clk.t, "", "CANCEL", None, "I-1:E:1:JOIN"))
    trade(ex, clk.t + 100, 99.90, 5, -1)           # before cancel takes effect (+400)
    assert fills(out)
    buy(ex, clk, 100.00, cid="I-2:E:1:JOIN")
    activate(ex, clk)
    ex.submit(OrderRequest("CANCEL", "c2", "X", 0, 0, None, "ALO", False, clk.t, "", "CANCEL", None, "I-2:E:1:JOIN"))
    n = len(fills(out))
    trade(ex, clk.t + 401, 99.90, 5, -1)           # after cancel effective
    assert len(fills(out)) == n


def test_taker_walk_vwap_plus_tick(env):
    cfg, store, st, clk, ex, out = env
    book(st, clk.t, bids=[(100.00, 10)], asks=[(100.01, 2), (100.02, 2), (100.03, 10)])
    ex.submit(OrderRequest("NEW", "T:E:1:TAKER", "X", 1, 3.0, None, "IOC", False, clk.t, "T", "ENTRY", 50))
    activate(ex, clk)
    f = fills(out)[0]
    # haircut 0.5: 1 @100.01 + 1 @100.02 + 1 @100.03 -> vwap 100.02, + 1 tick
    assert f.liquidity == "TAKER" and abs(f.price - (100.02 + 0.01)) < 1e-9 and f.qty == 3.0
    assert abs(f.fee_usd - 3.0 * f.price * 4.5e-4) < 1e-9


def test_reduce_only_resting_never_flips(env):
    cfg, store, st, clk, ex, out = env
    ex.ledger.apply_fill("X", -1, 1.0, 100.0, 0.0, 0.01)       # short 1
    buy(ex, clk, 100.00, 1.0, cid="P:TP:1", reduce=True, role="TP")
    activate(ex, clk)
    ex.ledger.apply_fill("X", 1, 1.0, 100.0, 0.0, 0.01)        # flat by another path
    trade(ex, clk.t + 1, 99.90, 5, -1)
    assert ex.ledger.pos("X").szi == 0


def test_round_trip_cash_identity_and_invariants(env):
    cfg, store, st, clk, ex, out = env
    buy(ex, clk, 100.00, 1.0)
    activate(ex, clk)
    trade(ex, clk.t + 1, 99.90, 5, -1)
    ex.submit(OrderRequest("NEW", "I-1:X:1", "X", -1, 1.0, None, "IOC", True, clk.t, "I-1", "EXIT", 50))
    activate(ex, clk)
    L = ex.ledger
    assert L.pos("X").szi == 0
    assert abs(L.cash - (10000 + L.realized - L.fees)) < 1e-9
    assert ex.check_invariants() == []


def test_funding_sign():
    cfg, _ = load_config(None)
    store = MarketStore()
    store.specs["X"] = AssetSpec("X", 2, 20)
    st = store.get("X")
    st.spec = store.specs["X"]
    clk = Clock(3_600_000 * 10 - 1000)
    ex = PaperExchange(cfg, store, lambda t, m: None, clk)
    st.ctx = AssetCtx("X", clk.t, "ws", 100.0, 100.0, 100.0, 0.0001, 0.0, 1000, 1e7, 100)
    ex.ledger.apply_fill("X", 1, 2.0, 100.0, 0.0, 0.01)
    ex._funding(clk.t)
    clk.t += 2000
    ex._funding(clk.t)
    assert abs(ex.ledger.funding - (-2.0 * 100.0 * 0.0001)) < 1e-12   # long pays positive funding


def test_deterministic_replay():
    def run():
        cfg, _ = load_config(None, ["broker.funding_enabled=false"])
        store = MarketStore()
        store.specs["X"] = AssetSpec("X", 2, 20)
        store.universe = ["X"]
        st = store.get("X")
        st.spec, st.status = store.specs["X"], "OK"
        clk = Clock()
        out = []
        ex = PaperExchange(cfg, store, lambda t, m: out.append((t, m)), clk)
        book(st, clk.t, bids=[(100.00, 10)], asks=[(100.01, 8)])
        st.last_recv_ms = clk.t
        import random
        rng = random.Random(3)
        for i in range(200):
            if i % 5 == 0:
                ex.submit(OrderRequest("NEW", f"I-{i}:E:1:JOIN", "X", 1, 0.2, 100.00, "ALO", False, clk.t, f"I-{i}"))
            clk.t += 100
            ex.tick()
            trade(ex, clk.t, rng.choice([99.99, 100.00, 100.01]), rng.random() * 5, rng.choice([-1, 1]))
        return [(f.qty, f.price, f.reason) for f in fills(out)]
    assert run() == run()
