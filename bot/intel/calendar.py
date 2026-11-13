"""CalendarAgent: scheduled macro events -> GLOBAL HALT_NEW windows on retained "intel.calendar".

Timezone: uses zoneinfo America/New_York; if tzdata is unavailable (common on
Windows without the tzdata package) falls back to a fixed UTC-5 in Nov-Mar and
UTC-4 otherwise (approximate: ignores the exact 2nd-Sunday-March / 1st-Sunday-Nov
switch days).
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

import httpx

from bot.core.agent import BaseAgent
from bot.core.models import IntelItem, NewsHalt
from bot.intel.headline import UA, item_id

try:
    from zoneinfo import ZoneInfo
    _NY: Any = ZoneInfo("America/New_York")
except Exception:  # tzdata missing
    _NY = None


def _cget(cfg: Any, k: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(k, default)
    g = getattr(cfg, "get", None)
    return g(k, default) if g else getattr(cfg, k, default)


def et_to_utc_ms(d: date, hhmm: str) -> int:
    h, m = (int(x) for x in hhmm.split(":"))
    if _NY is not None:
        dt = datetime(d.year, d.month, d.day, h, m, tzinfo=_NY)
    else:
        off = -5 if d.month in (11, 12, 1, 2, 3) else -4
        dt = datetime(d.year, d.month, d.day, h, m, tzinfo=timezone(timedelta(hours=off)))
    return int(dt.timestamp() * 1000)


def parse_ff(data: Any) -> list[dict]:
    """ForexFactory week JSON -> [{title,country,impact,ts}] (ts epoch ms)."""
    out: list[dict] = []
    for e in data or []:
        if not isinstance(e, dict):
            continue
        try:
            ts = int(datetime.fromisoformat(str(e.get("date"))).timestamp() * 1000)
        except (TypeError, ValueError):
            continue
        out.append({"title": str(e.get("title") or ""), "country": str(e.get("country") or ""),
                    "impact": str(e.get("impact") or ""), "ts": ts})
    return out


def fomc_events(dates: Iterable[str], time_et: str) -> list[dict]:
    out = []
    for s in dates or []:
        try:
            d = date.fromisoformat(str(s))
        except ValueError:
            continue
        out.append({"title": "FOMC Statement", "country": "USD", "impact": "High",
                    "ts": et_to_utc_ms(d, time_et), "fomc": True})
    return out


def windows_from_events(events: Iterable[dict], now_ms: int, cfg: Any) -> tuple[dict, ...]:
    """Events -> upcoming/active halt windows, sorted by start.

    cfg needs pre_s, post_s, countries, impact (a Cfg or dict).
    """
    pre = int(float(_cget(cfg, "pre_s", 60)) * 1000)
    post = int(float(_cget(cfg, "post_s", 120)) * 1000)
    countries = set(_cget(cfg, "countries", ["USD"]) or [])
    impacts = set(_cget(cfg, "impact", ["High"]) or [])
    seen: set[tuple[str, int]] = set()
    out: list[dict] = []
    for e in events:
        if not e.get("fomc") and (e.get("country") not in countries or e.get("impact") not in impacts):
            continue
        ts = int(e["ts"])
        until = ts + post
        if until <= now_ms:
            continue
        key = (e["title"], ts)
        if key in seen:
            continue
        seen.add(key)
        iid = item_id("calendar", e["title"], ts)
        out.append({"start_ts": ts - pre, "event_ts": ts, "halt": NewsHalt(
            scope="GLOBAL", coin=None, mode="HALT_NEW", until_ts=until, reason=f"calendar:{e['title']}",
            item_id=iid, scheduled=True)})
    out.sort(key=lambda w: w["start_ts"])
    return tuple(out)


class CalendarAgent(BaseAgent):
    name = "Calendar"

    async def on_start(self) -> None:
        self.cc = self.cfg.intel.calendar
        self.ff_events: list[dict] = []
        self.windows: tuple[dict, ...] = ()
        self.announced: set[str] = set()
        self.client = httpx.AsyncClient(timeout=15, follow_redirects=True, headers={"User-Agent": UA})
        self.gauges["tz"] = "zoneinfo" if _NY is not None else "fixed_offset_fallback"
        self.every(float(self.cc.poll_s), self._poll, "ff", initial_delay_s=1.0)
        self.every(5.0, self._tick, "tick", initial_delay_s=2.0)

    async def on_stop(self) -> None:
        await self.client.aclose()

    def status(self) -> dict[str, Any]:
        return {"windows": len(getattr(self, "windows", ()))}

    async def _poll(self) -> None:
        try:
            r = await self.client.get(self.cc.ff_url)
            r.raise_for_status()
            self.ff_events = parse_ff(r.json())
            self.gauges["ff_events"] = len(self.ff_events)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep last good events; FOMC dates still apply
            self.gauges["ff_errors"] = self.gauges.get("ff_errors", 0) + 1
            self.log.warning("ForexFactory fetch failed: %s", e)
        self._recompute()

    def _recompute(self) -> None:
        now = self.clock.now_ms()
        ev = self.ff_events + fomc_events(self.cc.get("fomc_dates") or [], self.cc.get("fomc_time_et", "14:00"))
        self.windows = windows_from_events(ev, now, self.cc)
        self.publish("intel.calendar", self.windows)

    def _tick(self) -> None:
        now = self.clock.now_ms()
        changed = False
        for w in self.windows:
            h: NewsHalt = w["halt"]
            if w["start_ts"] <= now < h.until_ts and h.item_id not in self.announced:
                self.announced.add(h.item_id)
                title = h.reason.split(":", 1)[1]
                self.publish("intel.item", IntelItem(
                    id=h.item_id, ts=now, source="calendar", title=f"Scheduled macro event window: {title}",
                    body=f"halt=HALT_NEW scope=GLOBAL event_ts={w['event_ts']} until_ts={h.until_ts}",
                    domain="calendar", published_ms=w["event_ts"]))
            if h.until_ts <= now:
                changed = True
        if changed:
            self._recompute()
