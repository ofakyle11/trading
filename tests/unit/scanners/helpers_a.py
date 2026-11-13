"""Synthetic MarketState builders for the group-A scanner tests.

Everything is fed through the real MarketState writer methods
(apply_book / apply_bbo / apply_trade / on_second / apply_candle).
"""
from __future__ import annotations

from bot.core.config import load_config
from bot.core.models import Bbo, BookSnapshot, Candle, Level, Trade
from bot.data.market_state import MarketState, MarketStore
from bot.scanners.base import MarkoutTracker

COIN = "ETH"
# half past an hour (keeps the breakout funding guard out of the way)
T0 = 1_699_999_200_000 + 1_800_000

_CFG = None
_tid = [0]


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config(None)[0]
    return _CFG


def make_scanner(cls, st: MarketState):
    store = MarketStore()
    store.states[st.coin] = st
    store.universe.append(st.coin)
    return cls(cfg(), store, MarkoutTracker(50, 40, -1.5, 1800), T0 - 10**9)


def levels(best: float, step_bps: float, sizes, side: int, n=None):
    out = []
    for i, s in enumerate(sizes):
        px = best * (1 - side * i * step_bps / 1e4)
        out.append(Level(px, s, 0 if n is None else n[i]))
    return tuple(out)


def apply_quote(st: MarketState, ts: int, mid: float, spread_bps: float = 1.0,
                bid_sizes=None, ask_sizes=None, bid_sz=None, ask_sz=None, n=None) -> None:
    half = mid * spread_bps / 2e4
    bid, ask = mid - half, mid + half
    if bid_sizes is not None and ask_sizes is not None:
        st.apply_book(BookSnapshot(st.coin, ts, ts, levels(bid, 1.0, bid_sizes, 1, n),
                                   levels(ask, 1.0, ask_sizes, -1), "fast"))
    bs = bid_sz if bid_sz is not None else (bid_sizes[0] if bid_sizes else 5.0)
    as_ = ask_sz if ask_sz is not None else (ask_sizes[0] if ask_sizes else 5.0)
    st.apply_bbo(Bbo(st.coin, ts, ts, bid, bs, ask, as_))


def trade(st: MarketState, ts: int, px: float, notional: float, side: int) -> None:
    _tid[0] += 1
    st.apply_trade(Trade(st.coin, ts, ts, px, notional / px, side, _tid[0]))


def build(secs: int, path, *, t0: int = T0, spread_bps: float = 1.0, book=None, trades=None,
          on_tick=None, st: MarketState | None = None) -> MarketState:
    """path(i) -> mid; book(i) -> (bid_sizes, ask_sizes) or None; trades(i, ts, mid) ->
    [(notional, side)]; on_tick(i, ts) after on_second."""
    st = st or MarketState(COIN)
    for i in range(secs):
        ts = t0 + i * 1000
        m = path(i)
        bk = book(i) if book else None
        if bk:
            apply_quote(st, ts, m, spread_bps, bk[0], bk[1])
        else:
            apply_quote(st, ts, m, spread_bps)
        if trades:
            for k, (notional, side) in enumerate(trades(i, ts, m)):
                trade(st, ts + 1 + k, m, notional, side)
        st.on_second(ts + 900)
        if on_tick:
            on_tick(i, ts)
    st.status = "OK"
    return st


def candle(t_open: int, o: float, h: float, l: float, c: float, v: float = 100.0) -> Candle:
    return Candle(COIN, "1m", t_open, t_open + 59_999, o, h, l, c, v, 10)


def set_sig1(st: MarketState, s: float) -> None:
    """Pin the 1 s volatility (bps) used by sig(h)."""
    st.vol_fast.ms = s * s
    st.vol_long.ms = s * s


def run(sc, st: MarketState, now_ms: int):
    sc.update(st.coin, st, now_ms)
    return sc.evaluate(st.coin, now_ms, st)
