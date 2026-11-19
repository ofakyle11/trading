"""Configuration: bot/config/defaults.yaml <- config.yaml <- --set overrides.

Unknown keys are errors (a typo must not silently fall back to a default).
The resolved config is hashed so every run and report records exactly what ran.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

PKG_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = PKG_DIR.parent
DEFAULTS_PATH = PKG_DIR / "config" / "defaults.yaml"


class ConfigError(Exception):
    pass


class Cfg:
    """Read-only attribute view over a nested dict: cfg.risk.max_gross_usd."""

    __slots__ = ("_d", "_path")

    def __init__(self, d: dict, path: str = ""):
        object.__setattr__(self, "_d", d)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, k: str) -> Any:
        try:
            v = self._d[k]
        except KeyError:
            raise AttributeError(f"config key not found: {self._path}{k}") from None
        return Cfg(v, f"{self._path}{k}.") if isinstance(v, dict) else v

    def __getitem__(self, k: str) -> Any:
        return self.__getattr__(k)

    def __setattr__(self, k, v):
        raise AttributeError("config is read-only")

    def get(self, k: str, default: Any = None) -> Any:
        try:
            return self.__getattr__(k)
        except AttributeError:
            return default

    def __contains__(self, k: str) -> bool:
        return k in self._d

    def keys(self):
        return self._d.keys()

    def to_dict(self) -> dict:
        return copy.deepcopy(self._d)


def _merge(base: dict, over: dict, path: str = "", strict: bool = True) -> dict:
    """Maps whose keys are data (per-coin overrides, symbol maps) carry
    ``__open__: true`` in defaults.yaml and accept any key."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        p = f"{path}{k}"
        if k not in out:
            if strict:
                raise ConfigError(f"unknown config key: {p}")
            out[k] = copy.deepcopy(v)
        elif isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v, p + ".", strict=not out[k].get("__open__", False))
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def apply_set(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            raise ConfigError(f"unknown config key: {dotted}")
        cur = cur[k]
    if keys[-1] not in cur:
        raise ConfigError(f"unknown config key: {dotted}")
    cur[keys[-1]] = value


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def config_hash(d: dict) -> str:
    blob = json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def load_config(path: str | os.PathLike | None = None, sets: list[str] | None = None) -> tuple[Cfg, str]:
    with open(DEFAULTS_PATH, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if path:
        p = Path(path)
        if p.exists():
            with open(p, encoding="utf-8") as f:
                d = _merge(d, yaml.safe_load(f) or {})
        else:
            raise ConfigError(f"config file not found: {p}")
    for s in sets or []:
        if "=" not in s:
            raise ConfigError(f"--set expects key=value, got {s!r}")
        k, v = s.split("=", 1)
        apply_set(d, k.strip(), _parse_scalar(v.strip()))
    d = _expand(d)
    validate(d)
    return Cfg(d), config_hash(d)


def validate(d: dict) -> None:
    r, a = d["risk"], d["account"]
    if r["max_gross_usd"] > a["max_total_leverage"] * a["initial_capital_usd"]:
        raise ConfigError("risk.max_gross_usd exceeds max_total_leverage x capital")
    for name, b in r["breakers"].items():
        if isinstance(b, dict) and "soft" in b and "hard" in b:
            s, h = b["soft"], b["hard"]
            # losses are negative numbers: hard must be at least as severe as soft
            if (s < 0 and h > s) or (s > 0 and h < s):
                raise ConfigError(f"risk.breakers.{name}: hard threshold looser than soft")
    if d["fees"]["maker_bps"] < 0 or d["fees"]["taker_bps"] < d["fees"]["maker_bps"]:
        raise ConfigError("fees: taker must be >= maker >= 0")


# ------------------------------------------------------------------ .env
def load_dotenv(paths: list[Path]) -> dict[str, str]:
    """Minimal KEY=VALUE parser. Never overrides variables already set."""
    loaded: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            if k and k not in os.environ:
                os.environ[k] = v
                loaded[k] = "***"
        break
    return loaded


def data_dir(cfg: Cfg) -> Path:
    """Runtime data folder. BOT_DATA_DIR overrides config; an unexpanded Windows-style
    default (no USERPROFILE on Linux) falls back to ~/TradingBotData."""
    raw = os.environ.get("BOT_DATA_DIR") or str(cfg.run.data_dir)
    if "${" in raw or "$" in raw or (os.sep == "/" and "\\" in raw):
        raw = str(Path.home() / "TradingBotData")
    p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p
