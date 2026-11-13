"""Paper account ledger: average-cost positions, fees, funding, mark-to-market.

Cash identity (checked as an invariant): cash = initial + realized - fees + funding.
A flip through zero closes the old position at the fill price and opens the
remainder as a new position (two round trips downstream).
"""
from __future__ import annotations

from dataclasses import dataclass, field

EPS = 1e-12


@dataclass
class Pos:
    coin: str
    szi: float = 0.0          # signed base units
    avg_px: float = 0.0
    realized: float = 0.0     # cumulative, this coin, whole session
    fees: float = 0.0
    funding: float = 0.0


@dataclass
class Ledger:
    initial: float
    positions: dict[str, Pos] = field(default_factory=dict)
    realized: float = 0.0
    fees: float = 0.0
    funding: float = 0.0
    n_fills: int = 0
    traded_notional: float = 0.0
    # per-coin signed fill sum, used by the position invariant
    fill_sum: dict[str, float] = field(default_factory=dict)

    @property
    def cash(self) -> float:
        return self.initial + self.realized - self.fees + self.funding

    def pos(self, coin: str) -> Pos:
        p = self.positions.get(coin)
        if p is None:
            p = self.positions[coin] = Pos(coin)
        return p

    def apply_fill(self, coin: str, side: int, qty: float, px: float, fee: float, lot: float = 1e-8) -> float:
        """Apply a trade fill; returns realized PnL (before fees) on the closing part."""
        p = self.pos(coin)
        signed = side * qty
        realized = 0.0
        if p.szi == 0 or (p.szi > 0) == (signed > 0):
            new = p.szi + signed
            p.avg_px = (abs(p.szi) * p.avg_px + qty * px) / abs(new) if abs(new) > EPS else 0.0
            p.szi = new
        else:
            close = min(qty, abs(p.szi))
            realized = close * (px - p.avg_px) * (1 if p.szi > 0 else -1)
            p.szi += signed
            if abs(p.szi) < lot / 2:
                p.szi = 0.0
                p.avg_px = 0.0
            elif (p.szi > 0) == (signed > 0):     # flipped: remainder opens at px
                p.avg_px = px
        p.realized += realized
        p.fees += fee
        self.realized += realized
        self.fees += fee
        self.n_fills += 1
        self.traded_notional += qty * px
        self.fill_sum[coin] = self.fill_sum.get(coin, 0.0) + signed
        return realized

    def apply_funding(self, coin: str, payment: float) -> None:
        p = self.pos(coin)
        p.funding += payment
        self.funding += payment

    def unrealized(self, marks: dict[str, float]) -> float:
        return sum(p.szi * (marks.get(c, p.avg_px) - p.avg_px) for c, p in self.positions.items() if p.szi)

    def equity(self, marks: dict[str, float]) -> float:
        return self.cash + self.unrealized(marks)

    def gross(self, marks: dict[str, float]) -> float:
        return sum(abs(p.szi) * marks.get(c, p.avg_px) for c, p in self.positions.items() if p.szi)

    def net(self, marks: dict[str, float]) -> float:
        return sum(p.szi * marks.get(c, p.avg_px) for c, p in self.positions.items() if p.szi)

    def open_coins(self) -> list[str]:
        return [c for c, p in self.positions.items() if p.szi]
