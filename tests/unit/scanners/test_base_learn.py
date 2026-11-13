"""BaseScanner / MarkoutTracker additions for the self-learning layer."""
from __future__ import annotations

import pytest

from bot.data.market_state import MarketState, MarketStore
from bot.scanners.base import BaseScanner, MarkoutTracker, is_shadow_signal, tracker_key

from .helpers_a import T0, apply_quote, cfg, trade

OUTCOME_KEYS = {"signal_id", "ts", "strategy", "mode", "family", "variant", "shadow", "coin", "side", "claimed_bps",
                "horizon_s", "realised_half_bps", "realised_bps", "realised_double_bps", "touch_fill", "regime",
                "trend"}


class Dummy(BaseScanner):
    name = "MeanReversion"
    family = "REVERT"
    warmup_s = 0

    def update(self, coin, st, now_ms):
        st.board["dummy"] = (now_ms, self.variant_id)

    def evaluate(self, coin, now_ms, st):
        return self.emit(st, now_ms, 1, 0.8, 5.0, 20, 2000, mode="A", entry_style="PT", cooldown_s=60)


def setup(half_life_s=None, shadow=False):
    st = MarketState("ETH")
    apply_quote(st, T0, 100.0)
    st.status = "OK"
    store = MarketStore()
    store.states["ETH"] = st
    tr = MarkoutTracker(50, 40, -1.5, 1800, half_life_s=half_life_s)
    sc = Dummy(cfg(), store, tr, T0)
    if shadow:
        sc.shadow, sc.variant_id = True, "MeanReversion#v1"
    return st, store, tr, sc


def test_defaults_and_cooldown_scale():
    assert BaseScanner.param_bounds == {} and BaseScanner.shadow is False
    assert BaseScanner.variant_id == "live" and BaseScanner.cooldown_scale == 1.0
    st, _, _, sc = setup()
    assert sc.cooldown_scale == 1.0           # defaults.yaml scan.cooldown_scale
    sc.cooldown_scale = 0.25
    sc.set_cooldown("ETH", 1, T0, 60)
    assert sc._cool[("ETH", 1)] == T0 + 15_000
    sc._last_emit_coin["ETH"] = T0
    gap = sc.coin_min_gap_ms * 0.25
    assert sc.in_cooldown("ETH", -1, T0 + int(gap) - 1)
    assert not sc.in_cooldown("ETH", -1, T0 + int(gap) + 1)


def test_live_outcome_lifecycle_and_adaptive_cooldown():
    st, store, tr, sc = setup()
    got = []
    tr.listeners.append(lambda o: (_ for _ in ()).throw(RuntimeError("boom")))   # must not break the others
    tr.listeners.append(got.append)
    sig = sc.evaluate("ETH", T0, st)
    assert sig is not None and not is_shadow_signal(sig) and "variant_id" not in sig.features
    bid = st.bid
    trade(st, T0 + 500, bid, 1000.0, -1)       # prints at our passive bid -> touch fill
    tr.resolve(store, T0 + 2000)
    apply_quote(st, T0 + 10_000, 100.1)
    tr.resolve(store, T0 + 10_000)
    apply_quote(st, T0 + 20_000, 99.9)
    tr.resolve(store, T0 + 20_000)
    assert got == []                           # outcome only after 2*horizon
    assert tr.realised("MeanReversion:A") == (1, pytest.approx(-10.0))
    assert sc._cool_mult["ETH"] == 2.0         # negative outcome doubled the cooldown multiplier
    apply_quote(st, T0 + 40_000, 100.2)
    tr.resolve(store, T0 + 40_000)
    assert len(got) == 1 and tr.listener_errors == 1 and not tr.pending
    o = got[0]
    assert set(o) == OUTCOME_KEYS
    assert o["signal_id"] == sig.id and o["strategy"] == "MeanReversion" and o["mode"] == "A"
    assert o["variant"] == "live" and o["shadow"] is False and o["family"] == "REVERT"
    assert o["realised_half_bps"] == pytest.approx(10.0)
    assert o["realised_bps"] == pytest.approx(-10.0)
    assert o["realised_double_bps"] == pytest.approx(20.0)
    assert o["touch_fill"] is True and o["claimed_bps"] == 5.0 and o["horizon_s"] == 20.0
    assert o["regime"] == "" and o["trend"] == "flat"


def test_no_touch_and_trend_label():
    st, store, tr, sc = setup()
    st.board["trend"] = (T0, {"dir": -0.6, "strength": 0.6, "state": "DOWN"})
    got = []
    tr.listeners.append(got.append)
    sc.evaluate("ETH", T0, st)
    trade(st, T0 + 500, st.ask, 1000.0, 1)     # nothing at or below our bid
    tr.resolve(store, T0 + 40_000)
    assert got[0]["touch_fill"] is False and got[0]["trend"] == "against"


def test_shadow_signal_marked_and_isolated():
    st, store, tr, sc = setup(shadow=True)
    st.board["dummy"] = (1, "live")
    sc.update("ETH", st, T0)
    assert st.board["dummy"] == (1, "live")    # shadow board writes are discarded
    sig = sc.evaluate("ETH", T0, st)
    assert is_shadow_signal(sig) and sig.features["variant_id"] == "MeanReversion#v1"
    key = tracker_key("MeanReversion", "A", "MeanReversion#v1", True)
    assert key == "MeanReversion:A#MeanReversion#v1"
    got = []
    tr.listeners.append(got.append)
    apply_quote(st, T0 + 20_000, 99.9)
    tr.resolve(store, T0 + 40_000)
    assert tr.realised(key)[0] == 1 and tr.realised("MeanReversion:A") == (0, 0.0)
    assert sc._cool_mult == {}                 # shadows never drive adaptive cooldown
    assert got[0]["shadow"] is True and got[0]["variant"] == "MeanReversion#v1"
    live = Dummy(cfg(), store, tr, T0)
    live.update("ETH", st, T0)
    assert st.board["dummy"] == (T0, "live")   # live writes still land


def test_half_life_decay():
    st, store, tr, sc = setup(half_life_s=100)
    tr._update("k", 4.0, T0)
    tr._update("k", 4.0, T0)
    n, m = tr._n_mean("k", T0 + 100_000)
    assert n == pytest.approx(1.0) and m == pytest.approx(4.0)
    tr._update("k", 1.0, T0 + 100_000)
    assert tr.stats["k"][0] == pytest.approx(2.0)
    assert tr.shrink("k", 0.0, T0 + 100_000) == pytest.approx(2.0 * 2.5 / 52)
    plain = MarkoutTracker(50, 40, -1.5, 1800)
    plain._update("k", 4.0, T0)
    assert plain._n_mean("k", T0 + 10**9)[0] == 1.0


def test_unresolved_signal_gives_no_outcome():
    st, store, tr, sc = setup()
    got = []
    tr.listeners.append(got.append)
    sc.evaluate("ETH", T0, st)
    del store.states["ETH"]
    tr.resolve(store, T0 + 40_000)
    assert got == [] and not tr.pending
