"""Hyperliquid perp contract rules: tick (5 significant figures and at most
6 - szDecimals decimals; integers always valid), lot (szDecimals), $10 minimum."""
from __future__ import annotations

import math
from dataclasses import dataclass

MAX_DECIMALS_PERP = 6


@dataclass(slots=True, frozen=True)
class AssetSpec:
    coin: str
    sz_decimals: int
    max_leverage: int
    min_notional: float = 10.0

    @property
    def px_decimals(self) -> int:
        return MAX_DECIMALS_PERP - self.sz_decimals

    @property
    def lot(self) -> float:
        return 10.0 ** -self.sz_decimals

    @property
    def mm_frac(self) -> float:
        """Maintenance margin = half of initial margin at max leverage."""
        return 1.0 / (2.0 * self.max_leverage)

    def tick(self, px: float) -> float:
        """Smallest valid price increment at price ``px``."""
        if px <= 0:
            return 10.0 ** -self.px_decimals
        # 5 significant figures, unless the price is an integer >= 100000
        mag = math.floor(math.log10(px))
        sig_tick = 10.0 ** (mag - 4)
        dec_tick = 10.0 ** -self.px_decimals
        return max(1.0 if sig_tick >= 1.0 else sig_tick, dec_tick)

    def tick_bps(self, px: float) -> float:
        return self.tick(px) / px * 1e4 if px > 0 else float("inf")

    def round_px(self, px: float, side: int = 0, passive: bool = True) -> float:
        """Round to a valid price. For a passive buy round down, sell up
        (never cross); for aggressive orders the opposite. side=0 -> nearest."""
        t = self.tick(px)
        q = px / t
        if side == 0:
            n = round(q)
        elif (side > 0) == passive:
            n = math.floor(q + 1e-9)
        else:
            n = math.ceil(q - 1e-9)
        out = n * t
        return round(out, max(0, self.px_decimals))

    def round_sz(self, sz: float) -> float:
        n = math.floor(sz / self.lot + 1e-9)
        return round(n * self.lot, self.sz_decimals)

    def to_pxi(self, px: float) -> int:
        return int(round(px * 10 ** self.px_decimals))

    def valid_px(self, px: float) -> bool:
        if px <= 0:
            return False
        if float(px).is_integer():
            return True
        s = f"{px:.{self.px_decimals + 2}f}".rstrip("0").rstrip(".")
        decimals = len(s.split(".")[1]) if "." in s else 0
        if decimals > self.px_decimals:
            return False
        digits = s.replace(".", "").lstrip("0")
        return len(digits) <= 5

    def valid_sz(self, sz: float) -> bool:
        return sz > 0 and abs(sz / self.lot - round(sz / self.lot)) < 1e-6


def default_spec(coin: str) -> AssetSpec:
    return AssetSpec(coin, 2, 20)
