"""Parse Hyperliquid websocket frames into model objects (pure functions)."""
from __future__ import annotations

from ..core.models import AssetCtx, Bbo, BookSnapshot, Candle, Level, Trade, TradeBatch


class BadFrame(Exception):
    pass


def parse_levels(raw: list) -> tuple[Level, ...]:
    return tuple(Level(float(l["px"]), float(l["sz"]), int(l.get("n", 0))) for l in raw)


def parse_book(d: dict, recv_ms: int, depth: str) -> BookSnapshot:
    lv = d["levels"]
    bids, asks = parse_levels(lv[0]), parse_levels(lv[1])
    if not bids or not asks:
        raise BadFrame("empty side")
    if bids[0].px >= asks[0].px:
        raise BadFrame("crossed book (levels order assumption violated?)")
    for i in range(1, len(bids)):
        if bids[i].px >= bids[i - 1].px:
            raise BadFrame("bids not descending")
    for i in range(1, len(asks)):
        if asks[i].px <= asks[i - 1].px:
            raise BadFrame("asks not ascending")
    if any(l.sz <= 0 for l in bids) or any(l.sz <= 0 for l in asks):
        raise BadFrame("non-positive size")
    return BookSnapshot(d["coin"], int(d["time"]), recv_ms, bids, asks, depth)


def parse_bbo(d: dict, recv_ms: int) -> Bbo:
    b, a = d["bbo"]
    return Bbo(d["coin"], int(d["time"]), recv_ms,
               float(b["px"]) if b else 0.0, float(b["sz"]) if b else 0.0,
               float(a["px"]) if a else 0.0, float(a["sz"]) if a else 0.0)


def parse_trades(arr: list, recv_ms: int, buy_code: str = "B", backfill: bool = False) -> TradeBatch | None:
    if not arr:
        return None
    coin = arr[0]["coin"]
    out = []
    for t in arr:
        users = t.get("users") or [None, None]
        out.append(Trade(coin, int(t["time"]), recv_ms, float(t["px"]), float(t["sz"]),
                         1 if t["side"] == buy_code else -1, int(t.get("tid", 0)), backfill,
                         users[0] if len(users) > 0 else None, users[1] if len(users) > 1 else None))
    return TradeBatch(coin, recv_ms, tuple(out))


def parse_candle(d: dict) -> Candle:
    return Candle(d["s"], d["i"], int(d["t"]), int(d["T"]), float(d["o"]), float(d["h"]), float(d["l"]),
                  float(d["c"]), float(d["v"]), int(d.get("n", 0)), False, "ws")


def _f(x, default=None):
    if x is None:
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def parse_ctx(coin: str, c: dict, ts: int, source: str) -> AssetCtx:
    return AssetCtx(coin, ts, source, _f(c.get("markPx"), 0.0), _f(c.get("oraclePx"), 0.0), _f(c.get("midPx")),
                    _f(c.get("funding"), 0.0), _f(c.get("premium")), _f(c.get("openInterest"), 0.0),
                    _f(c.get("dayNtlVlm"), 0.0), _f(c.get("prevDayPx"), 0.0))
