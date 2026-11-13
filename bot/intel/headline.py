"""HeadlineAgent: Tree News + RSS polling -> IntelItem(source="news") on "intel.item".

Also hosts small shared helpers (SeenLRU, Backoff, UA, ticker extraction) used by
the other feed agents.
"""
from __future__ import annotations

import asyncio
import calendar as _cal
import hashlib
import re
from collections import OrderedDict
from typing import Any, Iterable

import httpx

from bot.core.agent import BaseAgent
from bot.core.models import IntelItem

UA = "Mozilla/5.0 (compatible; paper-trading-research-bot)"
_TICKER_RE = re.compile(r"\(([A-Z0-9]{2,12})\)")


def tickers_from_title(title: str) -> tuple[str, ...]:
    out: list[str] = []
    for m in _TICKER_RE.findall(title or ""):
        if m not in out and not m.isdigit():
            out.append(m)
    return tuple(out)


def item_id(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


class SeenLRU:
    """Bounded set of seen keys (oldest evicted)."""

    def __init__(self, maxsize: int = 5000):
        self.maxsize = maxsize
        self._d: OrderedDict[str, None] = OrderedDict()

    def add(self, k: str) -> bool:
        """Return True if k was new."""
        if k in self._d:
            self._d.move_to_end(k)
            return False
        self._d[k] = None
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return True

    def __contains__(self, k: str) -> bool:
        return k in self._d

    def __len__(self) -> int:
        return len(self._d)


class Backoff:
    """Per-source error backoff: doubles from base up to cap (s)."""

    def __init__(self, base_s: float, cap_s: float = 300.0):
        self.base, self.cap = base_s, cap_s
        self.delay = base_s
        self.next_ok_ms = 0

    def ok(self) -> None:
        self.delay = self.base

    def fail(self, now_ms: int) -> None:
        self.delay = min(self.cap, max(self.base, self.delay * 2))
        self.next_ok_ms = now_ms + int(self.delay * 1000)

    def ready(self, now_ms: int) -> bool:
        return now_ms >= self.next_ok_ms


class SourceTracker:
    """Dedupe + first-poll seeding for one source."""

    def __init__(self, lru: SeenLRU):
        self.lru = lru
        self.seeded = False

    def filter_new(self, keyed: Iterable[tuple[str, Any]]) -> list[Any]:
        new = [obj for k, obj in keyed if k and self.lru.add(k)]
        if not self.seeded:
            self.seeded = True
            return []
        return new


# ------------------------------------------------------------- pure parsers
def parse_treenews(data: Any, now_ms: int) -> list[tuple[str, IntelItem]]:
    """Tree News JSON (list of dicts) -> [(dedupe_key, IntelItem)]."""
    if isinstance(data, dict):
        data = data.get("data") or data.get("news") or data.get("items") or []
    out: list[tuple[str, IntelItem]] = []
    if not isinstance(data, list):
        return out
    for d in data:
        if not isinstance(d, dict):
            continue
        title = str(d.get("title") or d.get("en") or "").strip()
        if not title:
            continue
        key = str(d.get("_id") or d.get("id") or d.get("url") or title)
        coins: list[str] = []
        for s in d.get("suggestions") or []:
            if isinstance(s, dict) and s.get("coin"):
                c = str(s["coin"]).upper()
                if c not in coins:
                    coins.append(c)
        for s in d.get("symbols") or []:
            c = s if isinstance(s, str) else (s.get("symbol") if isinstance(s, dict) else None)
            if c:
                c = re.sub(r"(USDT|USDC|USD|BUSD|PERP)$", "", str(c).upper()) or str(c).upper()
                if c not in coins:
                    coins.append(c)
        for c in tickers_from_title(title):
            if c not in coins:
                coins.append(c)
        try:
            pub = int(d.get("time") or 0)
        except (TypeError, ValueError):
            pub = 0
        src = str(d.get("source") or "treenews")
        body = str(d.get("body") or "")[:600]
        out.append((key, IntelItem(id=item_id("tree", key), ts=now_ms, source="news", title=title[:500],
                                   body=body, url=str(d.get("url") or d.get("link") or ""),
                                   coins_hint=tuple(coins), domain=src, published_ms=pub)))
    return out


def parse_rss(content: bytes, feed_key: str, now_ms: int) -> list[tuple[str, IntelItem]]:
    import feedparser
    f = feedparser.parse(content)
    out: list[tuple[str, IntelItem]] = []
    for e in f.entries or []:
        title = str(e.get("title") or "").strip()
        if not title:
            continue
        key = str(e.get("id") or e.get("guid") or e.get("link") or title)
        tp = e.get("published_parsed") or e.get("updated_parsed")
        pub = int(_cal.timegm(tp) * 1000) if tp else 0
        summ = re.sub(r"<[^>]+>", " ", str(e.get("summary") or ""))
        summ = re.sub(r"\s+", " ", summ).strip()[:600]
        out.append((key, IntelItem(id=item_id("rss", feed_key, key), ts=now_ms, source="news",
                                   title=title[:500], body=summ, url=str(e.get("link") or ""),
                                   coins_hint=tickers_from_title(title), domain=feed_key,
                                   published_ms=pub)))
    return out


# ------------------------------------------------------------- agent
class HeadlineAgent(BaseAgent):
    name = "Headline"

    async def on_start(self) -> None:
        c = self.cfg.intel.headline
        self.hcfg = c
        self.lru = SeenLRU(5000)
        self.trackers: dict[str, SourceTracker] = {}
        self.backoff: dict[str, Backoff] = {}
        self.cond: dict[str, dict[str, str]] = {}
        self.client = httpx.AsyncClient(timeout=10, follow_redirects=True, headers={"User-Agent": UA})
        self.gauges["published"] = 0
        if c.get("treenews_enabled", True):
            self._reg("treenews", c.treenews_poll_s)
            self.every(float(c.treenews_poll_s), self._poll_tree, "treenews", initial_delay_s=0.5)
        feeds = dict(c.get("rss_feeds") or {})
        n = max(1, len(feeds))
        for i, (k, url) in enumerate(feeds.items()):
            self._reg(k, c.rss_poll_s)
            self.every(float(c.rss_poll_s), self._mk_rss(k, url), f"rss:{k}",
                       initial_delay_s=1.0 + i * float(c.rss_poll_s) / n)

    def _reg(self, k: str, base: float) -> None:
        self.trackers[k] = SourceTracker(self.lru)
        self.backoff[k] = Backoff(float(base))

    async def on_stop(self) -> None:
        await self.client.aclose()

    def status(self) -> dict[str, Any]:
        return {"sources": len(self.trackers), "seen": len(self.lru)} if hasattr(self, "lru") else {}

    def _emit(self, k: str, parsed: list[tuple[str, IntelItem]]) -> None:
        for it in self.trackers[k].filter_new(parsed):
            self.publish("intel.item", it)
            self.gauges["published"] += 1

    async def _guarded(self, k: str, coro_fn) -> None:
        now = self.clock.now_ms()
        b = self.backoff[k]
        if not b.ready(now):
            return
        try:
            await coro_fn()
            b.ok()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never crash: log rate-limited, back off
            b.fail(self.clock.now_ms())
            self.gauges[f"err_{k}"] = self.gauges.get(f"err_{k}", 0) + 1
            self.log.warning("%s poll failed (%s); backoff %.0fs", k, e, b.delay)

    async def _poll_tree(self) -> None:
        async def go() -> None:
            r = await self.client.get(self.hcfg.treenews_url)
            r.raise_for_status()
            self._emit("treenews", parse_treenews(r.json(), self.clock.now_ms()))
        await self._guarded("treenews", go)

    def _mk_rss(self, k: str, url: str):
        async def poll() -> None:
            async def go() -> None:
                h: dict[str, str] = {}
                cc = self.cond.get(k, {})
                if cc.get("etag"):
                    h["If-None-Match"] = cc["etag"]
                if cc.get("lm"):
                    h["If-Modified-Since"] = cc["lm"]
                r = await self.client.get(url, headers=h)
                if r.status_code == 304:
                    return
                r.raise_for_status()
                self.cond[k] = {"etag": r.headers.get("etag", ""), "lm": r.headers.get("last-modified", "")}
                self._emit(k, parse_rss(r.content, k, self.clock.now_ms()))
            await self._guarded(k, go)
        return poll
