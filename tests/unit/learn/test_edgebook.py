from __future__ import annotations

import json
import math

import pytest

from bot.core.config import load_config
from bot.learn.edgebook import EdgeBook, cell_key, trend_rel

HL_MS = 21600 * 1000
T0 = 1_700_000_000_000
ARGS = ("Trend", "PT", "momentum", "BTC", "trend_up", "with")


@pytest.fixture(scope="module")
def cfg():
    return load_config(None)[0]


def test_trend_rel_and_cell_key():
    assert trend_rel(1, 0.5) == "with"
    assert trend_rel(-1, 0.5) == "against"
    assert trend_rel(1, 0.1) == "flat"
    assert trend_rel(-1, -0.3) == "with"
    assert cell_key("Trend", "PT", "BTC", "trend_up", "with") == "Trend:PT|BTC|trend_up|with"


def test_empty_book_returns_prior(cfg):
    eb = EdgeBook(cfg)
    mean, sd, n = eb.predict(*ARGS, 10.0, T0)
    assert mean == pytest.approx(6.0)             # 0.6 * 10
    assert n == 0.0
    assert sd == pytest.approx(6.0)   # max(10 / sqrt(prior_n), contract floor min_sd / sqrt(0 + 1))
    assert eb.predict(*ARGS, 50.0, T0)[0] == pytest.approx(12.0)   # claimed clamped to cap 20
    assert eb.predict(*ARGS, -50.0, T0)[0] == pytest.approx(-12.0)


def _fill(eb, n=200, x=5.0):
    for _ in range(n):
        eb.observe_signal(*ARGS[:6], 0.0, x, T0)


def test_many_observations_move_cell_mean(cfg):
    eb = EdgeBook(cfg)
    _fill(eb)
    # hand-computed chain with W=200, n0=30, root mean 0
    m = 0.0
    for _ in range(4):
        m = (200 * 5.0 + 30 * m) / 230
    mean, sd, n = eb.predict(*ARGS, 0.0, T0)
    assert mean == pytest.approx(m)
    assert abs(mean - 5.0) < 0.01
    e = 0.0
    for _ in range(4):
        e = 200 + 30 * e / (e + 30)
    assert n == pytest.approx(e)
    assert sd == pytest.approx(6.0 / math.sqrt(e + 1))    # zero variance -> contract floor min_sd/sqrt(n_eff+1)


def test_sd_floor_and_single_scan_extremes(cfg):
    eb = EdgeBook(cfg)
    for _ in range(20):
        eb.observe_signal(*ARGS[:6], 0.0, 1.0, T0)
    _, sd, n = eb.predict(*ARGS, 0.0, T0)
    assert sd >= 6.0 / math.sqrt(n + 1) - 1e-12      # never below the documented floor
    for i, coin in enumerate(("ETH", "SOL", "XRP")):
        for _ in range(5):
            eb.observe_signal("Trend", "PT", "TREND", coin, "trend_up", "with", 0.0, float(i - 1), T0)
    top, bottom = eb.extremes(T0, n=2)
    assert top == eb.top_cells(T0, n=2) and bottom == eb.bottom_cells(T0, n=2)
    assert top[0]["mean_bps"] >= top[1]["mean_bps"] and bottom[0]["mean_bps"] <= bottom[1]["mean_bps"]


def test_sibling_borrows_from_parent(cfg):
    eb = EdgeBook(cfg)
    _fill(eb)
    m_fam = 1000 / 230
    m_sm = (1000 + 30 * m_fam) / 230
    m_smr = (1000 + 30 * m_sm) / 230
    sib = eb.predict("Trend", "PT", "momentum", "ETH", "trend_up", "with", 0.0, T0)
    assert sib[0] == pytest.approx(m_smr)
    assert sib[0] > 4.9
    # other regime: borrows from strategy:mode only
    other = eb.predict("Trend", "PT", "momentum", "ETH", "chop", "flat", 0.0, T0)
    assert other[0] == pytest.approx(m_sm)
    # unrelated family with claimed 0 stays at the prior
    assert eb.predict("OBI", "PI", "microstructure", "BTC", "", "", 0.0, T0)[0] == pytest.approx(0.0)
    # sibling is more certain than the empty prior
    assert sib[1] < eb.predict("OBI", "PI", "microstructure", "BTC", "", "", 0.0, T0)[1]


def test_decay_halves_weight(cfg):
    eb = EdgeBook(cfg)
    eb.observe_signal(*ARGS[:6], 0.0, 3.0, T0)
    cell = cell_key("Trend", "PT", "BTC", "trend_up", "with")
    assert eb.cell_weight(cell, T0) == pytest.approx(1.0)
    assert eb.cell_weight(cell, T0 + HL_MS) == pytest.approx(0.5)
    eb.observe_signal(*ARGS[:6], 0.0, 3.0, T0 + HL_MS)
    assert eb.cell_weight(cell, T0 + HL_MS) == pytest.approx(1.5)
    eb.observe_trade(cell, 4.0, T0)
    assert eb.trade_stats(cell, T0 + HL_MS)[2] == pytest.approx(0.5)


def test_trade_stats_hand_computed(cfg):
    eb = EdgeBook(cfg)
    assert eb.trade_stats("x", T0) == (0.0, 6.0, 0.0, 0.5)
    for v in (20.0, 0.0, 20.0, 0.0):
        eb.observe_trade("x", v, T0)
    mean, sd, n, p = eb.trade_stats("x", T0)
    assert (mean, sd, n) == (pytest.approx(10.0), pytest.approx(10.0), pytest.approx(4.0))
    assert p == pytest.approx(0.5 * (1 + math.erf(2.0 / math.sqrt(2))))   # Phi(10 / (10/2))
    for v in (1.0, 1.0):
        eb.observe_trade("y", v, T0)
    assert eb.trade_stats("y", T0)[1] == pytest.approx(6.0)   # sd floored at min_sd_bps


def test_export_import_round_trip(cfg):
    eb = EdgeBook(cfg)
    _fill(eb, 50, 4.0)
    eb.observe_signal("Sweep", "PI", "liquidity", "SOL", "chop", "against", 3.0, -2.0, T0 + 1000)
    eb.observe_trade("Trend:PT|BTC|trend_up|with", 3.0, T0)
    blob = json.loads(json.dumps(eb.export_state()))
    eb2 = EdgeBook(cfg)
    eb2.import_state(blob)
    later = T0 + HL_MS // 3
    for args in (ARGS, ("Sweep", "PI", "liquidity", "SOL", "chop", "against"), ("X", "PT", "momentum", "BTC", "", "")):
        assert eb2.predict(*args, 2.0, later) == pytest.approx(eb.predict(*args, 2.0, later))
    assert eb2.trade_stats("Trend:PT|BTC|trend_up|with", later) == eb.trade_stats("Trend:PT|BTC|trend_up|with", later)
    assert eb2.top_cells(later) == eb.top_cells(later)


def test_top_bottom_and_sample(cfg):
    eb = EdgeBook(cfg)
    _fill(eb, 40, 6.0)
    for _ in range(40):
        eb.observe_signal("Sweep", "PI", "liquidity", "SOL", "chop", "against", 3.0, -4.0, T0)
    top, bot = eb.top_cells(T0, 5), eb.bottom_cells(T0, 5)
    assert top[0]["cell"] == "Trend:PT|BTC|trend_up|with" and top[0]["mean_bps"] > 0
    assert bot[0]["cell"] == "Sweep:PI|SOL|chop|against" and bot[0]["mean_bps"] < 0
    draws = [eb.sample(*ARGS, 0.0, T0) for _ in range(2000)]
    mean, sd, _ = eb.predict(*ARGS, 0.0, T0)
    assert sum(draws) / len(draws) == pytest.approx(mean, abs=0.2)


def test_memory_bounded_and_outliers_winsorised(cfg):
    eb = EdgeBook(cfg, max_cells=50)
    for i in range(200):
        eb.observe_signal("S", "PT", "fam", f"C{i}", "r", "flat", 0.0, 1.0, T0 + i)
    assert len(eb._stats) <= 50
    eb2 = EdgeBook(cfg)
    eb2.observe_signal(*ARGS[:6], 0.0, 1e6, T0)
    assert eb2.predict(*ARGS, 0.0, T0)[0] <= 20.0
    eb2.observe_signal(*ARGS[:6], 0.0, float("nan"), T0)
    assert eb2.cell_weight("Trend:PT|BTC|trend_up|with", T0) == pytest.approx(1.0)
