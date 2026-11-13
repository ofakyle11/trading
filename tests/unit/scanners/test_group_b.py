"""Group-B scanners: Squeeze, LiquiditySweep, FundingSkew, LeadLag, Liquidation, ResidualReversion."""
from __future__ import annotations

import math
import random

import pytest

from bot.core.models import RefLiquidation, STRATEGIES
from bot.data.market_state import MarketState, MarketStore
from bot.scanners.funding_skew import FundingSkewAgent, crowding_score
from bot.scanners.lead_lag import LeadLagAgent
from bot.scanners.liquidation import CASCADE, COOLDOWN, EXHAUSTED, LiquidationAgent, cascade_score
from bot.scanners.residual_reversion import ResidualReversionAgent
from bot.scanners.squeeze import SqueezeAgent
from bot.scanners.sweep import LiquiditySweepAgent

from .helpers_b import T0, candle, ctx, feed_flat, make, quote, second, trade

ALL = [SqueezeAgent, LiquiditySweepAgent, FundingSkewAgent, LeadLagAgent, LiquidationAgent, ResidualReversionAgent]


# ------------------------------------------------------------------ generic
@pytest.mark.parametrize("klass", ALL)
def test_names_and_params(klass):
    assert klass.name in STRATEGIES
    sc, _ = make(klass)
    for k in klass.params:
        sc.p(k)


@pytest.mark.parametrize("klass", ALL)
def test_empty_state_no_exception(klass):
    sc, store = make(klass)
    for coin in ("BTC", "ETH", "SOL"):
        store.get(coin)
    store.universe = ["BTC", "ETH", "SOL"]
    for coin in store.universe:
        st = store.states[coin]
        sc.update(coin, st, T0)
        assert sc.evaluate(coin, T0, st) is None
    # a little data, still nothing to say and no NaN on the board
    for coin in store.universe:
        st = store.states[coin]
        feed_flat(st, T0, 20)
        sc.update(coin, st, T0 + 20_000)
        assert sc.evaluate(coin, T0 + 20_000, st) is None
        for k, (ts, v) in st.board.items():
            if isinstance(v, float):
                assert math.isfinite(v)


# ------------------------------------------------------------------ Squeeze
def _squeeze_series():
    """(close offsets in bps per 15 s bar, intrabar range bps)."""
    rnd = random.Random(7)
    bars = [(rnd.gauss(0, 6.0), 0.2) for _ in range(70)]          # normal regime: wide bands, small ATR
    bars += [(rnd.gauss(0, 0.15), 3.0) for _ in range(30)]        # squeeze: tight closes, wide ranges
    return bars


def _feed_bars(st, bars, t, base=100.0, level=0.0):
    for off, rng in bars:
        lvl = level + off
        for k in range(15):
            if k == 3:
                m = lvl + rng
            elif k == 7:
                m = lvl - rng
            else:
                m = lvl
            second(st, t, base * (1 + m / 1e4))
            t += 1000
    return t


def test_squeeze_release_long_and_board():
    sc, store = make(SqueezeAgent)
    st = store.get("SOL")
    t = _feed_bars(st, _squeeze_series(), T0)
    sc.update("SOL", st, t)
    assert sc.cs("SOL")["on"]
    assert "squeeze" in st.board
    # drift up for 2 bars then a release bar
    t = _feed_bars(st, [(0.6, 0.5), (1.4, 0.5), (12.0, 0.5)], t)
    second(st, t, 100.0 * (1 + 12.0 / 1e4))   # closes the release bar
    st.vol_ratio = lambda w: 2.5
    st.tfi = lambda w: 0.6
    sc.update("SOL", st, t)
    sig = sc.evaluate("SOL", t, st)
    assert sig is not None and sig.side == 1 and sig.family == "MOMO"
    assert sig.features["tp_bps"] > 0 and sig.features["sl_bps"] > 0
    assert sig.features["sq_bars"] >= 8 and sig.features["bbw_pct"] <= 0.20


def test_squeeze_needs_flow():
    sc, store = make(SqueezeAgent)
    st = store.get("SOL")
    t = _feed_bars(st, _squeeze_series(), T0)
    t = _feed_bars(st, [(0.6, 0.5), (1.4, 0.5), (12.0, 0.5)], t)
    second(st, t, 100.0 * (1 + 12.0 / 1e4))   # closes the release bar
    st.vol_ratio = lambda w: 2.5
    st.tfi = lambda w: -0.4            # flow against the break
    sc.update("SOL", st, t)
    assert sc.evaluate("SOL", t, st) is None


# ------------------------------------------------------------------ LiquiditySweep
def _sweep_setup():
    sc, store = make(LiquiditySweepAgent)
    st = store.get("SOL")
    t_c = T0 - 120 * 60_000
    for i in range(120):
        h = 100.20 if i == 60 else 100.05
        candle(st, t_c + i * 60_000, 100.0, h, 99.95, 100.0)
    t = feed_flat(st, T0 - 30_000, 30)
    flow = {"tfi": 0.6}
    st.vol_ratio = lambda w: 3.0
    st.tfi = lambda w: flow["tfi"]
    return sc, st, t, flow


def test_sweep_level_store_merge():
    sc, st, t, _ = _sweep_setup()
    lv = sc.build_levels("SOL", st, t)
    highs = [L for L in lv if L["side"] == 1 and abs(L["px"] - 100.20) < 1e-9]
    assert len(highs) == 1 and {"pivot", "day"} <= highs[0]["kinds"]
    assert len(lv) <= 40


def test_sweep_fires_short_after_sweep_of_highs():
    sc, st, t, flow = _sweep_setup()
    assert sc.evaluate("SOL", t, st) is None           # builds levels
    quote(st, t, 100.225)
    for k in range(4):
        trade(st, t, 100.23, 5.0, 1)
    assert sc.evaluate("SOL", t, st) is None
    assert sc.cs("SOL")["armed"]
    t += 3000
    second(st, t, 100.185)
    flow["tfi"] = -0.2
    sig = sc.evaluate("SOL", t, st)
    assert sig is not None and sig.side == -1 and sig.family == "SWEEP"
    assert sig.features["limit_px"] == pytest.approx(100.20)
    assert not any(abs(L["px"] - 100.20) < 1e-9 for L in sc.cs("SOL")["levels"])   # retired


def test_sweep_too_deep_is_a_breakout():
    sc, st, t, flow = _sweep_setup()
    sc.evaluate("SOL", t, st)
    quote(st, t, 100.45)               # ~25 bps through: beyond max penetration
    for k in range(4):
        trade(st, t, 100.45, 5.0, 1)
    assert sc.evaluate("SOL", t, st) is None
    t += 3000
    second(st, t, 100.185)
    flow["tfi"] = -0.2
    assert sc.evaluate("SOL", t, st) is None


# ------------------------------------------------------------------ FundingSkew
def test_crowding_formula():
    assert crowding_score(3.0, 2.0, 10.0, 5.0) == pytest.approx(0.833, abs=0.002)
    assert crowding_score(-3.0, 2.0, -10.0, -5.0) == pytest.approx(-0.833, abs=0.002)


def _fs_feats(**kw):
    f = {"f_z": 0.0, "z_doi_1h": 0.0, "ret_1h": 0.0, "prem_dev": 0.0, "prem_z": 0.0, "gap_z": 0.0,
         "ok_ctx": True, "crowding": 0.0}
    f.update(kw)
    return f


def test_funding_publishes_crowding():
    sc, store = make(FundingSkewAgent)
    st = store.get("SOL")
    t = feed_flat(st, T0, 30)
    ctx(st, t, 100.0, 100.0)
    sc.evaluate("SOL", t, st)
    ts, v = st.board["crowding"]
    assert ts == t and math.isfinite(v)


def test_funding_s2_crowded_unwind_short():
    sc, store = make(FundingSkewAgent)
    st = store.get("SOL")
    t = feed_flat(st, T0, 900, wiggle=lambda i: 5.0 * math.sin(i / 30))
    second(st, t, 99.90)
    sc.features = lambda coin, now, st_: _fs_feats(crowding=0.8)
    st.oi_change = lambda w, now: -0.003
    st.z_sv = lambda w, now: -3.0
    sig = sc.evaluate("SOL", t, st)
    assert sig is not None and sig.side == -1 and sig.mode == "S2" and sig.family == "CARRY"
    # OI not falling -> none
    sc2, store2 = make(FundingSkewAgent)
    st2 = store2.get("SOL")
    t2 = feed_flat(st2, T0, 900, wiggle=lambda i: 5.0 * math.sin(i / 30))
    second(st2, t2, 99.90)
    sc2.features = lambda coin, now, st_: _fs_feats(crowding=0.8)
    st2.z_sv = lambda w, now: -3.0
    assert sc2.evaluate("SOL", t2, st2) is None


def test_funding_s1_premium_snapback():
    sc, store = make(FundingSkewAgent)
    st = store.get("SOL")
    t = feed_flat(st, T0, 30)
    sc.features = lambda coin, now, st_: _fs_feats(prem_dev=6.0, prem_z=3.0, gap_z=-2.5)
    sig = sc.evaluate("SOL", t, st)
    assert sig is not None and sig.side == -1 and sig.mode == "S1"
    assert sig.features["edge_prior_bps"] == pytest.approx(3.0)
    sc.features = lambda coin, now, st_: _fs_feats(prem_dev=6.0, prem_z=3.0, gap_z=0.5)   # Binance agrees
    sc._groups.clear(); sc._cool.clear(); sc._last_emit_coin.clear()
    assert sc.evaluate("SOL", t + 5000, st) is None


# ------------------------------------------------------------------ LeadLag
def _ll_setup(alt_move_bps):
    sc, store = make(LeadLagAgent)
    btc, alt = store.get("BTC"), store.get("SOL")
    store.universe = ["BTC", "ETH", "SOL"]
    t = feed_flat(btc, T0, 60)
    feed_flat(alt, T0, 60)
    quote(btc, t, 100.0 * math.exp(8.0 / 1e4))
    quote(alt, t, 100.0 * math.exp(alt_move_bps / 1e4))
    sc.pair_stats = lambda coin, L: (1.3, 0.5, 2, 1000) if L == "BTC" else (0.0, 0.0, 0, 0)
    return sc, alt, t


def test_leadlag_leader_impulse_long_primary():
    sc, alt, t = _ll_setup(2.0)
    sig = sc.evaluate("SOL", t, alt)
    assert sig is not None and sig.side == 1 and sig.mode == "L"
    assert sig.features["resid_bps"] == pytest.approx(8.4, abs=0.05)
    assert sig.edge_bps == pytest.approx(5.0, abs=0.1)
    assert sig.role == "primary"
    assert sig.horizon_s == 9


def test_leadlag_alt_already_moved():
    sc, alt, t = _ll_setup(9.0)
    assert sc.evaluate("SOL", t, alt) is None


def test_leadlag_impulse_cap():
    sc, alt, t = _ll_setup(2.0)
    sc._impulses[("BTC", 1, (t - 1000) // 1000)] = 5
    assert sc.evaluate("SOL", t, alt) is None


def test_leadlag_estimates_lag_and_beta():
    sc, store = make(LeadLagAgent)
    btc, alt = store.get("BTC"), store.get("SOL")
    store.universe = ["BTC", "SOL"]
    rnd = random.Random(3)
    lb, la = 0.0, 0.0
    rets = []
    t = T0
    for i in range(900):
        r = rnd.gauss(0, 2.0)
        rets.append(r)
        lb += r
        la += 1.2 * rets[-3] if len(rets) >= 3 else 0.0
        second(btc, t, 100.0 * math.exp(lb / 1e4))
        second(alt, t, 100.0 * math.exp(la / 1e4))
        sc._step(t)
        t += 1000
    beta, rho, lag, n = sc.pair_stats("SOL", "BTC")
    assert lag == 2
    assert beta == pytest.approx(1.2, abs=0.1)
    assert rho > 0.9
    b = alt.board["beta_btc"][1]
    assert b["lag"] == 2


def test_leadlag_cross_venue_and_stale_ref():
    sc, store = make(LeadLagAgent)
    st = store.get("SOL")
    store.universe = ["SOL"]
    t = T0
    for i in range(120):
        second(st, t, 100.0)
        for k in range(4):
            st.apply_ref_bbo(t + k * 250, 99.995, 100.005)
            sc.update("SOL", st, t + k * 250)
        t += 1000
    second(st, t, 100.0)
    up = 100.0 * math.exp(6.0 / 1e4)
    st.apply_ref_bbo(t, up - 0.005, up + 0.005)
    for k in range(3):
        st.ref_trades.append((t, up, 5000.0, 1))      # no writer method for ref trades in MarketState
    sc.update("SOL", st, t)
    sig = sc.evaluate("SOL", t, st)
    assert sig is not None and sig.side == 1 and sig.mode == "X"
    # stale reference (> 500 ms) disables X
    sc2, store2 = make(LeadLagAgent)
    st2 = store2.get("SOL")
    second(st2, T0, 100.0)
    st2.apply_ref_bbo(T0 - 2000, up - 0.005, up + 0.005)
    sc2.update("SOL", st2, T0)
    assert sc2.evaluate("SOL", T0, st2) is None


# ------------------------------------------------------------------ Liquidation
def test_liquidation_score_094():
    score, comps = cascade_score(-6.0, 4.0, -0.003, 1.0, 0.4, 4)
    assert score == pytest.approx(0.94, abs=1e-9)
    # renormalised without Binance / OI
    s2, _ = cascade_score(-6.0, 4.0, None, None, 0.4, 4)
    assert s2 == pytest.approx((0.25 + 0.2 + 0.06 + 0.08) / 0.65)


def _liq_setup():
    sc, store = make(LiquidationAgent)
    st = store.get("SOL")
    t = feed_flat(st, T0, 120)
    feats = {"score": 0.0}

    def fake(coin, now, st_):
        return {"score": feats["score"], "comps": (0.0,) * 6, "dir": -1, "z10": -6.0, "r10": -20.0,
                "depth_frac": 0.4, "liq10": 0.0, "doi": None}
    sc.features = fake
    zs = {"z": 4.0}
    st.z_sv = lambda w, now: zs["z"]
    return sc, st, t, feats, zs


def test_liquidation_cascade_then_reversal():
    sc, st, t, feats, zs = _liq_setup()
    for k in range(10):                                   # 30 bps leg down over 10 s
        second(st, t, 100.0 * (1 - 0.003 * (k + 1) / 10))
        t += 1000
    feats["score"] = 0.8
    sig = sc.evaluate("SOL", t, st)
    assert sc.cs("SOL")["state"] == CASCADE
    assert st.board["cascade"][1]["dir"] == -1
    assert sig is not None and sig.role == "confirm" and sig.side == -1
    feats["score"] = 0.1
    zs["z"] = 0.5
    out = None
    for k in range(8):
        second(st, t, 99.72)
        out = sc.evaluate("SOL", t, st) or out
        t += 1000
    assert sc.cs("SOL")["state"] == EXHAUSTED
    assert "cascade" not in st.board
    assert out is not None and out.side == 1 and out.mode == "rev" and out.role == "primary"
    assert out.features["leg_bps"] >= 15


def test_liquidation_timeout_no_signal():
    sc, st, t, feats, zs = _liq_setup()
    for k in range(10):
        second(st, t, 100.0 * (1 - 0.003 * (k + 1) / 10))
        t += 1000
    feats["score"] = 0.8
    sc.evaluate("SOL", t, st)
    feats["score"] = 0.1
    out = []
    for k in range(95):
        second(st, t, 99.70 - 0.0001 * k)       # keeps making marginal new lows, flow never calms
        r = sc.evaluate("SOL", t, st)
        if r is not None:
            out.append(r)
        t += 1000
    assert sc.cs("SOL")["state"] == COOLDOWN
    assert "cascade" not in st.board
    assert not out


def test_liquidation_real_features_quiet():
    sc, store = make(LiquidationAgent)
    st = store.get("SOL")
    t = feed_flat(st, T0, 60)
    st.ref_liqs.append(RefLiquidation("SOL", t, -1, 100.0, 1.0, 100.0))
    f = sc.features("SOL", t, st)
    assert 0.0 <= f["score"] < 0.6 and math.isfinite(f["score"])


# ------------------------------------------------------------------ ResidualReversion
def _rr_setup(target_ret=-20.0, rho=0.6):
    sc, store = make(ResidualReversionAgent)
    coins = ["BTC", "ETH", "SOL", "AVAX", "DOGE"]
    store.universe = coins
    t = T0
    for c in coins:
        st = store.get(c)
        feed_flat(st, T0, 10)
        r = target_ret if c == "SOL" else 0.0
        st.ret_bps = (lambda rr: (lambda w, now_ms=None: rr if w >= 300 else 0.0))(r)
    t = T0 + 9000
    sol = store.states["SOL"]
    sol.board["beta_btc"] = (t, {"beta": 1.0, "rho": rho, "lag": 1})
    from bot.data.indicators import EWVar
    rv = EWVar(7200)
    for i in range(400):
        rv.add(5.0 if i % 2 else -5.0, t - 400_000 + i * 1000)
    s = sc.cs("SOL")
    s["rv"], s["last"] = rv, -1
    return sc, sol, t


def test_residual_reversion_long():
    sc, sol, t = _rr_setup()
    sig = sc.evaluate("SOL", t, sol)
    assert sig is not None and sig.side == 1 and sig.family == "REVERT"
    assert sig.features["z_res"] <= -2.5
    assert sig.features["tp_bps"] == pytest.approx(10.0, abs=0.01)


def test_residual_reversion_disqualifiers():
    sc, sol, t = _rr_setup(rho=0.1)
    assert sc.evaluate("SOL", t, sol) is None
    sc, sol, t = _rr_setup()
    sol.board["cascade"] = (t, {"dir": -1, "leg_bps": 30.0})
    assert sc.evaluate("SOL", t, sol) is None
    sc, sol, t = _rr_setup(target_ret=-3.0)                 # residual too small
    assert sc.evaluate("SOL", t, sol) is None


# ------------------------------------------------------------------ registry
def test_registry_disabled_and_shared_tracker(monkeypatch):
    from bot.scanners import registry
    from bot.core.config import load_config
    monkeypatch.setattr(registry, "scanner_classes", lambda: list(ALL))
    c = load_config(None, ["scan.disabled=[Squeeze]"])[0]
    out = registry.build_scanners(c, MarketStore(), T0)
    names = {s.name for s in out}
    assert "Squeeze" not in names and len(out) == 5
    assert len({id(s.tracker) for s in out}) == 1
