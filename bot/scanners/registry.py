"""Builds the scanner set. Imports are lazy so a missing/broken module only
fails the build call, not package import.

``scanner_classes()`` is also what the VariantLab and the Strategist use to find
tunable scanners (classes with ``param_bounds``); ``enabled_scanner_classes(cfg)``
drops the ones switched off in ``scan.disabled``.
"""
from __future__ import annotations

import importlib
import inspect

from .base import BaseScanner, MarkoutTracker

__all__ = ["SCANNERS", "scanner_classes", "enabled_scanner_classes", "build_tracker", "build_scanners"]

SCANNERS: tuple[tuple[str, str], ...] = (
    ("obi", "OrderBookImbalanceAgent"),
    ("trade_flow", "TradeFlowAgent"),
    ("breakout", "MomentumBreakoutAgent"),
    ("mean_reversion", "MeanReversionAgent"),
    ("vwap", "VwapAgent"),
    ("oscillator", "OscillatorAgent"),
    ("trend", "TrendAgent"),
    ("squeeze", "SqueezeAgent"),
    ("sweep", "LiquiditySweepAgent"),
    ("funding_skew", "FundingSkewAgent"),
    ("lead_lag", "LeadLagAgent"),
    ("liquidation", "LiquidationAgent"),
    ("residual_reversion", "ResidualReversionAgent"),
)


def scanner_classes() -> list[type[BaseScanner]]:
    out = []
    for mod, cls in SCANNERS:
        m = importlib.import_module(f"{__package__}.{mod}")
        out.append(getattr(m, cls))
    return out


def _disabled(cfg) -> set[str]:
    return set(getattr(cfg.scan, "disabled", None) or [])


def enabled_scanner_classes(cfg) -> list[type[BaseScanner]]:
    off = _disabled(cfg)
    return [k for k in scanner_classes() if k.name not in off and k.__name__ not in off]


def build_tracker(cfg) -> MarkoutTracker:
    """MarkoutTracker from cfg.scan; passes the learn half-life when the tracker accepts it."""
    sc = cfg.scan
    args = (int(sc.edge_prior_n), int(sc.demote_min_n), float(sc.demote_t), int(sc.demote_s))
    try:
        takes_hl = "half_life_s" in inspect.signature(MarkoutTracker).parameters
    except (TypeError, ValueError):
        takes_hl = False
    learn = getattr(cfg, "learn", None)
    if takes_hl and learn is not None:
        return MarkoutTracker(*args, half_life_s=float(learn.edge.half_life_s))
    return MarkoutTracker(*args)


def build_scanners(cfg, store, now_ms: int) -> list[BaseScanner]:
    sc = cfg.scan
    tracker = build_tracker(cfg)
    warm = float(getattr(sc, "warmup_scale", 1.0))
    cool = float(getattr(sc, "cooldown_scale", 1.0))
    out: list[BaseScanner] = []
    for klass in enabled_scanner_classes(cfg):
        s = klass(cfg, store, tracker, now_ms)
        s.warmup_scale = warm
        s.cooldown_scale = cool
        out.append(s)
    return out
