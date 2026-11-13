from __future__ import annotations

import math

import pytest

from bot.core.config import load_config
from bot.learn.allocator import Allocator


@pytest.fixture(scope="module")
def cfg():
    return load_config(None)[0]


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@pytest.mark.parametrize("mean,sd,theta", [(2.0, 4.0, 0.0), (-1.0, 3.0, 0.0), (0.0, 5.0, 0.0), (1.0, 2.0, 3.0)])
def test_explore_admit_frequency_matches_phi(cfg, mean, sd, theta):
    al = Allocator(cfg, seed=5)
    hits = sum(al.explore_admit(mean, sd, theta) for _ in range(5000))
    assert abs(hits / 5000 - phi((mean - theta) / sd)) < 0.03


def test_explore_admit_zero_sd_is_deterministic(cfg):
    al = Allocator(cfg)
    assert al.explore_admit(1.0, 0.0, 0.5) and not al.explore_admit(0.4, 0.0, 0.5)


def test_explore_admit_seeded_reproducible(cfg):
    a, b = Allocator(cfg, seed=3), Allocator(cfg, seed=3)
    assert [a.explore_admit(0, 3, 0) for _ in range(50)] == [b.explore_admit(0, 3, 0) for _ in range(50)]


def test_ladder_steps(cfg):
    al = Allocator(cfg)
    assert al.size_usd(50, 0.85, 150, None) == 100
    assert al.size_usd(50, 0.95, 400, None) == 200
    assert al.size_usd(50, 0.95, 400, 1.5) == 200
    assert al.size_usd(50, 0.95, 200, None) == 100      # p high but n only reaches step 1
    assert al.size_usd(50, 0.7, 1000, None) == 50       # p too low
    assert al.size_usd(50, 0.85, 50, None) == 50        # n too low


def test_recent_negative_mean_drops_one_step(cfg):
    al = Allocator(cfg)
    assert al.size_usd(50, 0.95, 400, -0.5) == 100
    assert al.size_usd(50, 0.85, 150, -0.5) == 50
    assert al.size_usd(50, 0.5, 10, -3.0) == 50


def test_never_below_base(cfg):
    al = Allocator(cfg)
    assert al.size_usd(150, 0.85, 150, None) == 150
    assert al.size_usd(300, 0.95, 400, None) == 300
    assert al.size_usd(150, 0.95, 400, -1.0) == 150


def test_state_roundtrip(cfg):
    al = Allocator(cfg)
    st = al.export_state()
    al.import_state(st)
    assert isinstance(st, dict)
