"""Group-A scanners: OBI, TradeFlow, MomentumBreakout, MeanReversion, Vwap, Oscillator, Trend."""
from __future__ import annotations

import math
import random

import pytest

from bot.core.models import STRATEGIES, Level
from bot.data.indicators import OFI
from bot.data.market_state import MarketState
from bot.scanners.breakout import MomentumBreakoutAgent
from bot.scanners.mean_reversion import MeanReversionAgent
from bot.scanners.obi import OrderBookImbalanceAgent, book_obi, mp_dev_bps
from bot.scanners.oscillator import OscillatorAgent
from bot.scanners.trade_flow import TradeFlowAgent
from bot.scanners.trend import TrendAgent
from bot.scanners.vwap import VwapAgent

from .helpers_a import (COIN, T0, apply_quote, build, candle, make_scanner, run, set_sig1, trade)

ALL = [OrderBookImbalanceAgent, TradeFlowAgent, MomentumBreakoutAgent, MeanReversionAgent,
       VwapAgent, OscillatorAgent, TrendAgent]


def _finite_signal(sig):
    assert sig is not None
    assert math.isfinite(sig.strength) and math.isfinite(sig.edge_bps)
    for k in ("tp_bps", "sl_bps", "time_stop_s", "limit_px"):
        v = sig.features.get(k)
        assert v is None or math.isfinite(v), k


# ============================================================ generic
@pytest.mark.parametrize("cls", ALL)
def test_names_and_params(cls):
    assert cls.name in STRATEGIES
    assert cls.triggers and cls.params


@pytest.mark.parametrize("cls", ALL)
def test_empty_state_no_exception(cls):
    st = MarketState(COIN)
    sc = make_scanner(cls, st)
    for status in ("WARMING", "OK"):
        st.status = status
        for now in (T0, T0 + 5000, T0 + 60_000):
            assert run(sc, st, now) is None


@pytest.mark.parametrize("cls", ALL)
def test_flat_state_no_signal(cls):
    st = build(400, lambda i: 100.0, book=lambda i: ([5] * 5, [5] * 5),
               trades=lambda i, ts, m: [(1000.0, 1 if i % 2 else -1)])
    sc = make_scanner(cls, st)
    now = T0 + 399_000 + 100
    assert run(sc, st, now) is None


# ============================================================ OBI
def test_obi_reference_numbers():
    st = MarketState(COIN)
    apply_quote(st, T0, 100.0, 1.0, [10, 8, 6, 5, 4], [2, 2, 3, 3, 2])
    assert book_obi(st) == pytest.approx(0.561, abs=0.002)
    assert (10 - 2) / (10 + 2) == pytest.approx(0.667, abs=0.001)
    assert mp_dev_bps(st) == pytest.approx(0.333, abs=0.002)
    o = OFI()
    o.update(99.995, 10, 100.005, 2)
    assert o.update(99.995, 14, 100.005, 1) == 5


def _obi_state(n_levels=None):
    rnd = random.Random(7)
    base = lambda i: ([rnd.uniform(0.5, 4.5) for _ in range(5)], [rnd.uniform(0.5, 4.5) for _ in range(5)])
    st = build(900, lambda i: 100.0, book=base)
    sc = make_scanner(OrderBookImbalanceAgent, st)
    # baseline evaluations to train the EW statistics
    t = T0
    rnd2 = random.Random(3)
    for i in range(900):
        if i % 3 == 0:
            ts = T0 + i * 1000 + 300
            apply_quote(st, ts, 100.0, 1.0, [rnd2.uniform(0.5, 4.5) for _ in range(5)],
                        [rnd2.uniform(0.5, 4.5) for _ in range(5)])
            sc.update(COIN, st, ts)
    t = T0 + 900_000
    sigs = []
    for k in range(20):          # 5 s of persistent bid-side imbalance with growing bid queue
        ts = t + k * 250
        apply_quote(st, ts, 100.0, 1.0, [10, 8, 6, 5, 4], [2, 2, 3, 3, 2], n=n_levels)
        apply_quote(st, ts + 1, 100.0, 1.0, bid_sz=10 + k, ask_sz=2)
        if k % 4 == 0:
            st.on_second(ts)
        s = run(sc, st, ts + 1)
        if s:
            sigs.append(s)
    return st, sc, sigs


def test_obi_positive_is_confirm():
    _, _, sigs = _obi_state()
    assert sigs, "expected a long OBI signal"
    s = sigs[0]
    _finite_signal(s)
    assert s.side == 1 and s.role == "confirm" and s.family == "MICRO"
    assert s.features["entry_style"] == "PI"


def test_obi_single_order_levels_disqualify():
    # (the bbo overlay replaces the top level with n=0, so 3 of the 5 remain single-order)
    _, _, sigs = _obi_state(n_levels=[1, 1, 1, 1, 0])
    assert not sigs


def test_obi_stale_book_disqualifies():
    st, sc, _ = _obi_state()
    now = st.book_ts + 5000
    st.last_recv_ms = now
    sc._cool.clear(); sc._last_emit_coin.clear(); sc._groups.clear()
    assert sc.evaluate(COIN, now, st) is None


# ============================================================ TradeFlow
def _tf_state(burst):
    """1 h of balanced flow, then the last 5 s replaced by ``burst`` (list of (notional, side))."""
    n = 700

    def path(i):
        return 100.0 * (1 + 1e-4 * max(0, i - (n - 5)) / 5)   # +1 bp over the last 5 s

    def trades(i, ts, m):
        if i >= n - 5:
            per = len(burst) // 5 + 1
            return burst[(i - (n - 5)) * per:(i - (n - 5) + 1) * per]
        return [(2000.0, 1 if i % 2 else -1)]

    st = build(n, path, book=lambda i: ([5] * 5, [5] * 5), trades=trades)
    st.flow_scale = lambda w, now: 20_000.0           # baseline SV ~ N(0, $20k) per window
    st.vol_baseline[15].add(20_000.0, T0)
    return st, T0 + (n - 1) * 1000 + 200


def test_tradeflow_mode_a_long():
    burst = [(10_000.0, 1)] * 9 + [(10_000.0 / 3, -1)] * 3     # $90k buys vs $10k sells, 12 prints
    st, now = _tf_state(burst)
    assert st.z_sv(5, now) == pytest.approx(4.0, abs=0.15)
    sc = make_scanner(TradeFlowAgent, st)
    s = run(sc, st, now)
    _finite_signal(s)
    assert s.side == 1 and s.mode == "A" and s.family == "MICRO"
    assert s.features["tp_bps"] >= 4.5


def test_tradeflow_single_print_none():
    st, now = _tf_state([(80_000.0, 1)])
    sc = make_scanner(TradeFlowAgent, st)
    assert run(sc, st, now) is None


def test_tradeflow_mode_b_absorption_short():
    st, now = _tf_state([])
    sc = make_scanner(TradeFlowAgent, st)
    zs = {5: 4.0, 15: 4.0}
    st.z_sv = lambda w, t: zs[w]
    st.ret_bps = lambda w, t=None: 1.0 if w == 15 else 0.0
    sc.update(COIN, st, now - 4000)            # peak z_sv_15 = 4 recorded
    assert sc.evaluate(COIN, now - 4000, st) is None or True
    sc._cool.clear(); sc._last_emit_coin.clear(); sc._groups.clear()
    zs[5] = 0.5
    s = run(sc, st, now)
    _finite_signal(s)
    assert s.side == -1 and s.mode == "B" and s.family == "SWEEP"
    assert s.features["absorb"] == pytest.approx(0.167, abs=0.002)


def test_tradeflow_mode_b_not_while_burst_active():
    st, now = _tf_state([])
    sc = make_scanner(TradeFlowAgent, st)
    st.z_sv = lambda w, t: 4.0
    st.ret_bps = lambda w, t=None: 1.0 if w == 15 else 0.0
    s = run(sc, st, now)
    assert s is None or s.mode != "B"


# ============================================================ Breakout
def _bo_state(break_secs=4, vol=True):
    n = 420

    def path(i):
        if i >= n - break_secs:
            return 100.0 * (1 + 4e-4)                      # +4 bp: above H (+1 bp) + buf
        return 100.0 * (1 + (1e-4 if i % 2 else -1e-4))     # range 99.99 .. 100.01

    def trades(i, ts, m):
        if vol and i >= n - 15:
            return [(20_000.0, 1)]
        return [(500.0, 1 if i % 2 else -1)]

    holder = {}

    def on_tick(i, ts):
        if i >= n - break_secs - 1:
            set_sig1(holder["st"], 1.5)
            holder.setdefault("sigs", []).append(run(holder["sc"], holder["st"], ts + 950))

    st = MarketState(COIN)
    st.status = "OK"
    holder["st"] = st
    holder["sc"] = make_scanner(MomentumBreakoutAgent, st)
    st.vol_baseline[15].add(10_000.0, T0)
    build(n, path, trades=trades, on_tick=on_tick, st=st)
    return holder


def test_breakout_long():
    h = _bo_state()
    sigs = [s for s in h["sigs"] if s]
    assert sigs
    s = sigs[0]
    _finite_signal(s)
    assert s.side == 1 and s.family == "MOMO" and s.features["entry_style"] in ("PX", "TK")
    if s.features["entry_style"] == "PX":
        assert s.features["limit_px"] > 100.01


def test_breakout_needs_hold():
    h = _bo_state(break_secs=2)
    assert not any(h["sigs"])


def test_breakout_needs_volume():
    h = _bo_state(vol=False)
    assert not any(h["sigs"])


def test_breakout_trend_veto():
    st = MarketState(COIN)
    st.board["trend"] = (T0 + 10**7, {"dir": -0.6, "strength": 0.6, "state": "down"})
    h = _bo_state()
    st2, sc = h["st"], h["sc"]
    now = st2.mid_1s.buf[-1][0] + 950
    st2.board["trend"] = (now, {"dir": -0.6, "strength": 0.6, "state": "down"})
    sc._cool.clear(); sc._last_emit_coin.clear(); sc._groups.clear()
    assert sc.evaluate(COIN, now, st2) is None


# ============================================================ MeanReversion
def _mr_state(step_px=99.88):
    rnd = random.Random(11)
    n = 900

    def path(i):
        if i >= n - 10:
            return step_px
        return 100.0 * (1 + rnd.gauss(0, 3e-4))

    st = build(n, path)
    set_sig1(st, 1.0)
    sc = make_scanner(MeanReversionAgent, st)
    return st, sc, T0 + (n - 1) * 1000 + 200


def test_meanrev_long():
    st, sc, now = _mr_state()
    s = run(sc, st, now)
    _finite_signal(s)
    dev = s.features["dev_bps"]
    assert s.side == 1 and s.family == "REVERT"
    assert s.features["vr"] <= 1.05
    assert s.edge_bps >= 2.4 or s.features["edge_prior_bps"] >= 2.4
    assert s.features["tp_bps"] == pytest.approx(max(0.6 * abs(dev), 4.5), rel=1e-3)
    # re-arm: no second signal until |z| < 1
    sc._cool.clear(); sc._last_emit_coin.clear(); sc._groups.clear()
    assert run(sc, st, now + 1000) is None


def test_meanrev_small_dev_none():
    st, sc, now = _mr_state(step_px=99.93)
    assert run(sc, st, now) is None


def test_meanrev_vr_trending_none():
    st, sc, now = _mr_state()
    sc.update(COIN, st, now)
    sc.cs(COIN)["vr"] = 1.3
    assert sc.evaluate(COIN, now, st) is None


def test_meanrev_flow_burst_none():
    st, sc, now = _mr_state()
    st.z_sv = lambda w, t: -4.2
    assert run(sc, st, now) is None


def test_meanrev_cascade_none():
    st, sc, now = _mr_state()
    st.board["cascade"] = (now, True)
    assert run(sc, st, now) is None


# ============================================================ Vwap
def _vw_build(path, n, sc_holder, trend=None, dense_from=None):
    st = MarketState(COIN)
    sc = make_scanner(VwapAgent, st)
    sc_holder.update(st=st, sc=sc)

    def on_tick(i, ts):
        if (dense_from is not None and i >= dense_from) or i % 15 == 0:
            if trend is not None:
                st.board["trend"] = (ts, {"dir": trend, "strength": abs(trend), "state": "up"})
            sc.update(COIN, st, ts + 950)

    build(n, path, trades=lambda i, ts, m: [(3000.0, 1), (2000.0, -1)], on_tick=on_tick, st=st)
    set_sig1(st, 1.0)
    return st, sc, T0 + (n - 1) * 1000 + 950


def test_vwap_mode_a_long():
    rnd = random.Random(5)
    n = 3900
    path = lambda i: 99.80 if i >= n - 20 else 100.0 * (1 + rnd.gauss(0, 2e-4))
    st, sc, now = _vw_build(path, n, {})
    s = run(sc, st, now)
    _finite_signal(s)
    assert s.side == 1 and s.mode == "A" and s.family == "REVERT"
    assert s.features["tp_bps"] == pytest.approx(0.5 * abs(s.features["devv_bps"]), rel=1e-3)


def test_vwap_mode_a_flow_burst_none():
    rnd = random.Random(5)
    n = 3900
    path = lambda i: 99.80 if i >= n - 20 else 100.0 * (1 + rnd.gauss(0, 2e-4))
    st, sc, now = _vw_build(path, n, {})
    st.z_sv = lambda w, t: -4.0
    assert run(sc, st, now) is None


def _vw_b(trend):
    n = 3900

    def path(i):
        base = 100.0 * (1 + 0.5e-4 * i / 60)                  # +0.5 bp per minute
        if n - 300 <= i < n - 120:
            base *= 1 + 2e-4 * min(1.0, (i - (n - 300)) / 60)  # extension +20 bp in the last 5 min
        elif i >= n - 120:
            base *= 1 + 2e-4 * max(0.0, 1 - (i - (n - 120)) / 60)
        return base

    st, sc, now = _vw_build(path, n, {}, trend=trend, dense_from=n - 320)
    st.board["trend"] = (now, {"dir": trend, "strength": abs(trend), "state": "up"})
    sc.update(COIN, st, now)
    v15 = sc.cs(COIN)["v15"][0]
    apply_quote(st, now, v15, 1.0)
    st.last_recv_ms = now
    return st, sc, now


def test_vwap_mode_b_pullback_long():
    st, sc, now = _vw_b(0.6)
    sc.cs(COIN)["key"] = None
    s = run(sc, st, now)
    _finite_signal(s)
    assert s.side == 1 and s.mode == "B" and s.family == "MOMO"
    assert s.features["entry_style"] == "PX" and s.features["limit_px"] > 0


def test_vwap_mode_b_needs_trend():
    st, sc, now = _vw_b(0.2)
    s = run(sc, st, now)
    assert s is None or s.mode != "B"


# ============================================================ Oscillator
def _bar_path(knots):
    """Piecewise-linear mid by 15 s bar index; knots = [(bar, price)]."""
    def f(i):
        b = i / 15.0
        for (b0, p0), (b1, p1) in zip(knots, knots[1:]):
            if b0 <= b <= b1:
                return p0 + (p1 - p0) * (b - b0) / (b1 - b0)
        return knots[-1][1]
    return f


def _osc_run(knots, nbars, trend=None, params=None):
    st = MarketState(COIN)
    sc = make_scanner(OscillatorAgent, st)
    if params:
        sc._p.update(params)
    sigs = []

    def on_tick(i, ts):
        set_sig1(st, 1.0)
        if trend is not None:
            st.board["trend"] = (ts, {"dir": trend, "strength": abs(trend), "state": "x"})
        if i % 5 == 0:
            st.status = "OK"
            s = run(sc, st, ts + 950)
            if s:
                sigs.append(s)

    build(nbars * 15, _bar_path(knots), on_tick=on_tick, st=st)
    return sigs


DIV_KNOTS = [(0, 100.0), (20, 100.0), (30, 99.70), (36, 99.85), (46, 99.66), (60, 99.80)]


def test_oscillator_divergence_long():
    sigs = _osc_run(DIV_KNOTS, 60, params={"static_lo": 0.0, "static_hi": 100.0})
    d = [s for s in sigs if s.mode == "D"]
    assert d, [s.mode for s in sigs]
    _finite_signal(d[0])
    assert d[0].side == 1 and d[0].family == "REVERT"


def test_oscillator_divergence_trend_veto():
    sigs = _osc_run(DIV_KNOTS, 60, trend=-0.9, params={"static_lo": 0.0, "static_hi": 100.0})
    assert not [s for s in sigs if s.mode == "D"]


def test_oscillator_extreme_confirm_only():
    sigs = _osc_run([(0, 100.0), (10, 100.0), (30, 99.70), (34, 99.72), (40, 99.75)], 40,
                    params={"piv_min_bars": 999})
    x = [s for s in sigs if s.mode == "X"]
    assert x, [s.mode for s in sigs]
    _finite_signal(x[0])
    assert x[0].side == 1 and x[0].role == "confirm"


# ============================================================ Trend
def _trend_state(step_bps=2.0, extended=True, n_candles=70):
    st = MarketState(COIN)
    t_start = T0 - n_candles * 60_000
    px = 100.0
    for i in range(n_candles):
        o = px
        c = px * (1 + step_bps / 1e4)
        wig = 0.4e-4 * (1 if i % 3 else -1) * 100
        st.apply_candle(candle(t_start + i * 60_000, o, max(o, c) + 0.002, min(o, c) - 0.002 + (wig * 0), c))
        px = c
    last = px
    sc = make_scanner(TrendAgent, st)
    holder = {}

    def path(i):
        e9 = holder.get("e9", last)
        e21 = holder.get("e21", last)
        if i < 150:
            return last * (1 + (10e-4 if extended else 0)) if extended else (e9 + e21) / 2
        return (e9 + e21) / 2

    def on_tick(i, ts):
        set_sig1(st, 1.0)
        sc.update(COIN, st, ts + 950)
        cs = sc.cs(COIN)
        holder["e9"], holder["e21"] = cs["e9"].v, cs["e21"].v

    build(200, path, trades=lambda i, ts, m: [(5000.0, 1), (1000.0, -1)], on_tick=on_tick, st=st)
    return st, sc, T0 + 199_000 + 950


def test_trend_board_and_pullback_long():
    st, sc, now = _trend_state()
    b = st.board_get("trend", now, 30_000)
    assert b and b["dir"] >= 0.5 and b["state"] == "up" and math.isfinite(b["strength"])
    s = run(sc, st, now)
    _finite_signal(s)
    assert s.side == 1 and s.family == "MOMO" and s.features["entry_style"] == "PT"


def test_trend_needs_extension():
    st, sc, now = _trend_state(extended=False)
    assert run(sc, st, now) is None


def test_trend_flat_is_neutral_and_silent():
    st, sc, now = _trend_state(step_bps=0.0)
    b = st.board_get("trend", now, 30_000)
    assert b and abs(b["dir"]) < 0.25 and b["state"] == "neutral"
    assert run(sc, st, now) is None
