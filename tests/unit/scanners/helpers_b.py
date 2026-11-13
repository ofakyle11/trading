"""Synthetic MarketState builders for group-B scanner tests (real writer methods)."""
from __future__ import annotations

from bot.core.config import load_config
from bot.core.models import AssetCtx, Bbo, Candle, Trade
from bot.data.market_state import MarketStore
from bot.scanners.base import MarkoutTracker

T0 = 1_700_000_000_000          # 800 s past an hour boundary


def cfg():
    return load_config(None)[0]


def tracker(c=None):
    sc = (c or cfg()).scan
    return MarkoutTracker(int(sc.edge_prior_n), int(sc.demote_min_n), float(sc.demote_t), int(sc.demote_s))


def make(klass, store=None, c=None):
    c = c or cfg()
    store = store or MarketStore()
    sc = klass(c, store, tracker(c), T0 - 10**8)   # warm-up long done
    return sc, store


def quote(st, ts, mid, half_bps=1.0, sz=50.0):
    h = mid * half_bps / 1e4
    st.apply_bbo(Bbo(st.coin, ts, ts, round(mid - h, 6), sz, round(mid + h, 6), sz))


def trade(st, ts, px, sz, side, tid=[0]):
    tid[0] += 1
    st.apply_trade(Trade(st.coin, ts, ts, px, sz, side, tid[0]))


def second(st, ts, mid, half_bps=1.0):
    quote(st, ts, mid, half_bps)
    st.on_second(ts)
    st.status = "OK"


def feed_flat(st, t_start, n_sec, mid=100.0, wiggle=None):
    """n_sec one-second steps; wiggle(i) -> mid offset in bps."""
    ts = t_start
    for i in range(n_sec):
        m = mid * (1 + (wiggle(i) if wiggle else 0.0) / 1e4)
        second(st, ts, m)
        ts += 1000
    return ts


def candle(st, t_open, o, h, l, c, v=1000.0):
    st.apply_candle(Candle(st.coin, "1m", t_open, t_open + 60_000, o, h, l, c, v, 10))


def ctx(st, ts, mark, oracle, funding=0.0001, oi=1_000_000.0):
    st.apply_ctx(AssetCtx(st.coin, ts, "ws", mark, oracle, None, funding, None, oi, 1e7, mark))
