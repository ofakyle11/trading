from __future__ import annotations

import random
from types import SimpleNamespace

from bot.learn.exits import PROFILES, ExitProfiles

T0 = 1_700_000_000_000


def _cfg(min_n: int = 50, enabled: bool = True):
    return SimpleNamespace(learn=SimpleNamespace(exits=SimpleNamespace(enabled=enabled, min_n=min_n)))


def _train(ex: ExitProfiles, n: int, best: str = "wide", seed: int = 3) -> int:
    rng = random.Random(seed)
    t = T0
    for _ in range(n):
        t += 1000
        p = ex.choose("momentum", True, t)
        mu = 8.0 if p == best else -4.0
        ex.observe("momentum", p, rng.gauss(mu, 10.0), t)
    return t


def test_profiles_contract():
    assert PROFILES["base"] == (1.0, 1.0, 1.0)
    assert set(PROFILES) == {"base", "tight", "wide", "quick"}


def test_planted_profile_wins_explore():
    ex = ExitProfiles(_cfg())
    t = _train(ex, 300)
    wins = sum(ex.choose("momentum", True, t) == "wide" for _ in range(500))
    assert wins >= 400
    assert ex.choose("momentum", False, t) == "wide"


def test_non_explore_base_before_min_n():
    ex = ExitProfiles(_cfg(min_n=50))
    t = T0
    for i in range(49):
        t += 1000
        ex.observe("meanrev", "tight", 15.0, t)
    assert ex.choose("meanrev", False, t) == "base"
    ex.observe("meanrev", "tight", 15.0, t + 1000)
    assert ex.choose("meanrev", False, t + 1000) == "tight"
    assert ex.choose("unknown", False, t) == "base"


def test_disabled_returns_base():
    ex = ExitProfiles(_cfg(enabled=False))
    assert all(ex.choose("x", True, T0) == "base" for _ in range(20))


def test_decay_reduces_n_eff():
    ex = ExitProfiles(_cfg())
    ex.observe("f", "quick", 5.0, T0)
    n0 = ex.stats(T0)["f"]["quick"]["n_eff"]
    n1 = ex.stats(T0 + 6 * 3600 * 1000)["f"]["quick"]["n_eff"]
    assert abs(n1 - n0 / 2) < 1e-6
    assert ex.stats()["f"]["_n"] == 1


def test_export_import_round_trip():
    ex = ExitProfiles(_cfg())
    t = _train(ex, 120)
    state = ex.export_state()
    ex2 = ExitProfiles(_cfg())
    ex2.import_state(state)
    assert ex2.export_state() == state
    assert ex2.stats(t) == ex.stats(t)
    assert ex2.choose("momentum", False, t) == ex.choose("momentum", False, t)
    ex2.import_state({"stats": {"f": {"bogus": [1, 2, 3, 4, 5], "base": "bad"}}})
    assert ex2.stats(t)["f"]["_n"] == 0
