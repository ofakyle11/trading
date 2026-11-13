"""ListingsAgent: exchange listing/delisting announcements -> IntelItem(source="listings")."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx

from bot.core.agent import BaseAgent
from bot.core.models import IntelItem
from bot.intel.headline import UA, Backoff, SeenLRU, SourceTracker, item_id, tickers_from_title

Parsed = list[tuple[str, IntelItem]]


def _mk(src: str, key: str, title: str, url: str, pub: int, now_ms: int,
        coins: tuple[str, ...] | None = None, body: str = "") -> tuple[str, IntelItem]:
    return (f"{src}:{key}", IntelItem(
        id=item_id("listings", src, key), ts=now_ms, source="listings", title=title[:500], body=body,
        url=url, coins_hint=coins if coins is not None else tickers_from_title(title),
        domain=src, published_ms=pub))


def _int(x: Any) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def parse_binance(data: Any, now_ms: int) -> Parsed:
    d = (data or {}).get("data") or {}
    arts: list[dict] = []
    if isinstance(d, dict):
        for c in d.get("catalogs") or []:
            arts.extend(c.get("articles") or [])
        arts.extend(d.get("articles") or [])
    out: Parsed = []
    for a in arts:
        t = str(a.get("title") or "")
        if not t:
            continue
        code = str(a.get("code") or a.get("id") or t)
        url = f"https://www.binance.com/en/support/announcement/{code}"
        out.append(_mk("binance", code, t, url, _int(a.get("releaseDate")), now_ms))
    return out


def parse_okx(data: Any, now_ms: int) -> Parsed:
    out: Parsed = []
    for blk in (data or {}).get("data") or []:
        rows = blk.get("details") if isinstance(blk, dict) and "details" in blk else [blk]
        for a in rows or []:
            t = str(a.get("title") or "")
            if t:
                out.append(_mk("okx", str(a.get("url") or t), t, str(a.get("url") or ""),
                               _int(a.get("pTime")), now_ms))
    return out


def parse_bybit(data: Any, now_ms: int) -> Parsed:
    out: Parsed = []
    for a in ((data or {}).get("result") or {}).get("list") or []:
        t = str(a.get("title") or "")
        if t:
            pub = _int(a.get("publishTime") or a.get("dateTimestamp"))
            out.append(_mk("bybit", str(a.get("url") or t), t, str(a.get("url") or ""), pub, now_ms))
    return out


UPBIT_LISTING = "신규 거래지원"
UPBIT_DELISTING = "거래지원 종료"


def upbit_prefix(title: str) -> str:
    if UPBIT_DELISTING in title:
        return "[UPBIT DELISTING] "
    if UPBIT_LISTING in title:
        return "[UPBIT LISTING] "
    return "[UPBIT NOTICE] "


def parse_upbit(data: Any, now_ms: int) -> Parsed:
    d = (data or {}).get("data") or {}
    rows = (d.get("notices") or d.get("list") or []) if isinstance(d, dict) else d
    out: Parsed = []
    for a in rows or []:
        t = str(a.get("title") or "")
        if not t:
            continue
        pub = 0
        try:
            pub = int(datetime.fromisoformat(str(a.get("listed_at"))).timestamp() * 1000)
        except (TypeError, ValueError):
            pass
        nid = str(a.get("id") or a.get("uuid") or t)
        out.append(_mk("upbit", nid, upbit_prefix(t) + t,
                       f"https://upbit.com/service_center/notice?id={nid}", pub, now_ms))
    return out


def coinbase_snapshot(data: Any) -> dict[str, tuple[str, bool]]:
    snap: dict[str, tuple[str, bool]] = {}
    for p in data or []:
        if isinstance(p, dict) and p.get("id"):
            snap[str(p["id"])] = (str(p.get("status") or ""), bool(p.get("trading_disabled")))
    return snap


def diff_coinbase(prev: dict | None, cur: dict, now_ms: int) -> Parsed:
    if prev is None:
        return []
    out: Parsed = []
    for pid, (st, dis) in cur.items():
        base = pid.split("-")[0]
        if pid not in prev:
            out.append(_mk("coinbase", f"new:{pid}:{st}", f"[COINBASE LISTING] New product {pid} ({base}) status={st}",
                           "https://api.exchange.coinbase.com/products", now_ms, now_ms, (base,)))
        elif prev[pid] != (st, dis):
            out.append(_mk("coinbase", f"chg:{pid}:{st}:{dis}:{now_ms}",
                           f"[COINBASE STATUS] {pid} ({base}) status {prev[pid][0]}->{st} trading_disabled={dis}",
                           "https://api.exchange.coinbase.com/products", now_ms, now_ms, (base,)))
    return out


def hl_snapshot(data: Any) -> dict[str, bool]:
    uni = (data or {}).get("universe") if isinstance(data, dict) else None
    if uni is None and isinstance(data, list) and data and isinstance(data[0], dict):
        uni = data[0].get("universe")
    return {str(u["name"]): bool(u.get("isDelisted")) for u in uni or [] if isinstance(u, dict) and u.get("name")}


def diff_hl(prev: dict | None, cur: dict, now_ms: int) -> Parsed:
    if prev is None:
        return []
    out: Parsed = []
    url = "https://app.hyperliquid.xyz/trade"
    for coin, dl in cur.items():
        if coin not in prev:
            out.append(_mk("hyperliquid", f"new:{coin}", f"[HYPERLIQUID LISTING] New perp {coin} ({coin})",
                           url, now_ms, now_ms, (coin,)))
        elif prev[coin] != dl:
            what = "DELISTED" if dl else "RELISTED"
            out.append(_mk("hyperliquid", f"{what}:{coin}:{now_ms}", f"[HYPERLIQUID {what}] {coin} ({coin})",
                           url, now_ms, now_ms, (coin,)))
    return out


class ListingsAgent(BaseAgent):
    name = "Listings"

    async def on_start(self) -> None:
        c = self.cfg.intel.listings
        self.lc = c
        self.lru = SeenLRU(5000)
        self.trackers: dict[str, SourceTracker] = {}
        self.backoff: dict[str, Backoff] = {}
        self.cb_prev: dict | None = None
        self.hl_prev: dict | None = None
        self.client = httpx.AsyncClient(timeout=10, follow_redirects=True,
                                        headers={"User-Agent": UA, "Accept": "application/json"})
        self.gauges["published"] = 0
        srcs = set(c.get("sources") or [])
        poll = float(c.poll_s)
        jobs: list[tuple[str, float, Any]] = []
        if "binance" in srcs:
            for cat in c.binance_catalogs:
                jobs.append((f"binance{cat}", poll, self._json_job(f"binance{cat}", "GET",
                             c.binance_url.format(cat=cat), parse_binance)))
        if "okx" in srcs:
            jobs.append(("okx", poll, self._json_job("okx", "GET", c.okx_url, parse_okx)))
        if "bybit" in srcs:
            for t in c.bybit_types:
                jobs.append((f"bybit_{t}", poll, self._json_job(f"bybit_{t}", "GET",
                             c.bybit_url.format(t=t), parse_bybit)))
        if "upbit" in srcs:
            jobs.append(("upbit", poll, self._json_job("upbit", "GET", c.upbit_url, parse_upbit)))
        if "coinbase" in srcs:
            jobs.append(("coinbase", float(c.coinbase_poll_s), self._coinbase))
        if "hyperliquid" in srcs:
            jobs.append(("hyperliquid", float(c.hl_meta_poll_s), self._hl))
        for i, (k, iv, fn) in enumerate(jobs):
            self.trackers[k] = SourceTracker(self.lru)
            self.backoff[k] = Backoff(iv)
            self.every(iv, self._guard(k, fn), k, initial_delay_s=1.0 + i * 0.7)

    async def on_stop(self) -> None:
        await self.client.aclose()

    def _emit(self, k: str, parsed: Parsed, seed_rule: bool = True) -> None:
        items = self.trackers[k].filter_new(parsed) if seed_rule else [it for key, it in parsed if self.lru.add(key)]
        for it in items:
            self.publish("intel.item", it)
            self.gauges["published"] += 1

    def _guard(self, k: str, fn):
        async def run() -> None:
            b = self.backoff[k]
            if not b.ready(self.clock.now_ms()):
                return
            try:
                await fn()
                b.ok()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                b.fail(self.clock.now_ms())
                self.gauges[f"err_{k}"] = self.gauges.get(f"err_{k}", 0) + 1
                self.log.warning("%s poll failed (%s); backoff %.0fs", k, e, b.delay)
        return run

    def _json_job(self, k: str, method: str, url: str, parser):
        async def go() -> None:
            r = await self.client.request(method, url)
            r.raise_for_status()
            self._emit(k, parser(r.json(), self.clock.now_ms()))
        return go

    async def _coinbase(self) -> None:
        r = await self.client.get(self.lc.coinbase_products_url)
        r.raise_for_status()
        cur = coinbase_snapshot(r.json())
        if cur:
            self._emit("coinbase", diff_coinbase(self.cb_prev, cur, self.clock.now_ms()), seed_rule=False)
            self.cb_prev = cur

    async def _hl(self) -> None:
        r = await self.client.post(self.cfg.md.rest_url, json={"type": "meta"})
        r.raise_for_status()
        cur = hl_snapshot(r.json())
        if cur:
            self._emit("hyperliquid", diff_hl(self.hl_prev, cur, self.clock.now_ms()), seed_rule=False)
            self.hl_prev = cur
