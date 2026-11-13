"""XFeedAgent: selected X accounts -> IntelItem(source="x").

Backends (cfg.intel.xfeed.backend):
* official      - X API v2 filtered stream; env X_BEARER_TOKEN; rules "from:a OR from:b ...".
* twitterapi_io - wss://ws.twitterapi.io/twitter/tweet/stream; env TWITTERAPI_IO_KEY
                  (filter rules for this backend are managed in the twitterapi.io account;
                  tweets from handles outside our list are ignored client-side).
No key -> gauges["state"]="disabled_no_key" and no network at all.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bot.core.agent import BaseAgent
from bot.core.models import IntelItem
from bot.intel.headline import SeenLRU, item_id, tickers_from_title

ENV_KEYS = {"official": "X_BEARER_TOKEN", "twitterapi_io": "TWITTERAPI_IO_KEY"}
# Rough per-tweet cost assumptions (USD); override with cfg.intel.xfeed.cost_per_tweet_usd.
DEFAULT_COST = {"official": 0.005, "twitterapi_io": 0.00015}
STREAM_URL = "https://api.x.com/2/tweets/search/stream"
RULES_URL = "https://api.x.com/2/tweets/search/stream/rules"
USERS_BY_URL = "https://api.x.com/2/users/by"
TWAPI_WS = "wss://ws.twitterapi.io/twitter/tweet/stream"
TWAPI_USER = "https://api.twitterapi.io/twitter/user/info"


def load_handles(path: str | Path) -> dict[str, list[str]]:
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    with open(p, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    return {g: [str(h).lstrip("@") for h in (v or [])] for g, v in d.items()}


def build_rules(handles: list[str], max_len: int = 512) -> list[str]:
    rules, cur = [], ""
    for h in handles:
        term = f"from:{h}"
        cand = f"{cur} OR {term}" if cur else term
        if len(cand) > max_len:
            rules.append(cur)
            cur = term
        else:
            cur = cand
    if cur:
        rules.append(cur)
    return rules


def _ms(s: Any) -> int:
    try:
        return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() * 1000)
    except (TypeError, ValueError):
        try:
            return int(datetime.strptime(str(s), "%a %b %d %H:%M:%S %z %Y").timestamp() * 1000)
        except (TypeError, ValueError):
            return 0


def parse_official(msg: dict, now_ms: int) -> IntelItem | None:
    d = msg.get("data") or {}
    text = str(d.get("text") or "")
    if not text:
        return None
    users = {u.get("id"): u.get("username") for u in (msg.get("includes") or {}).get("users") or []}
    handle = users.get(d.get("author_id")) or str(d.get("author_id") or "unknown")
    tid = str(d.get("id") or "")
    return IntelItem(id=item_id("x", tid or text), ts=now_ms, source="x", title=text[:500],
                     url=f"https://x.com/{handle}/status/{tid}", coins_hint=tickers_from_title(text),
                     domain=f"x.com/{handle}", published_ms=_ms(d.get("created_at")))


def parse_twapi(msg: dict, now_ms: int) -> list[IntelItem]:
    out = []
    if msg.get("event_type") not in (None, "tweet"):
        return out
    for t in msg.get("tweets") or []:
        text = str(t.get("text") or "")
        a = t.get("author") or {}
        handle = str(a.get("userName") or a.get("username") or "unknown")
        if not text:
            continue
        tid = str(t.get("id") or "")
        out.append(IntelItem(id=item_id("x", tid or text), ts=now_ms, source="x", title=text[:500],
                             url=str(t.get("url") or f"https://x.com/{handle}/status/{tid}"),
                             coins_hint=tickers_from_title(text), domain=f"x.com/{handle}",
                             published_ms=_ms(t.get("createdAt"))))
    return out


class SpendTracker:
    def __init__(self, cap_usd: float, cost_per_tweet: float):
        self.cap, self.cpt = float(cap_usd), float(cost_per_tweet)
        self.month = ""
        self.spent = 0.0

    def add(self, n_tweets: int = 1, extra_usd: float = 0.0, now_ms: int | None = None) -> bool:
        m = datetime.fromtimestamp((now_ms or time.time() * 1000) / 1000, timezone.utc).strftime("%Y-%m")
        if m != self.month:
            self.month, self.spent = m, 0.0
        self.spent += n_tweets * self.cpt + extra_usd
        return self.spent < self.cap

    @property
    def exceeded(self) -> bool:
        return self.spent >= self.cap


class XFeedAgent(BaseAgent):
    name = "XFeed"

    async def on_start(self) -> None:
        c = self.cfg.intel.xfeed
        self.backend = str(c.get("backend", "official"))
        self.key = os.environ.get(ENV_KEYS.get(self.backend, ""), "")
        self.groups = load_handles(c.get("accounts_file", "bot/intel/x_accounts.yaml"))
        self.handles = sorted({h for v in self.groups.values() for h in v}, key=str.lower)
        self.allowed = {h.lower() for h in self.handles}
        self.spend = SpendTracker(c.get("monthly_cap_usd", 250),
                                  c.get("cost_per_tweet_usd", DEFAULT_COST.get(self.backend, 0.005)))
        self.lru = SeenLRU(5000)
        self.invalid: list[str] = []
        self.gauges["handles"] = len(self.handles)
        if self.backend not in ENV_KEYS:
            self.gauges["state"] = "disabled_bad_backend"
            return
        if not self.key:
            self.gauges["state"] = "disabled_no_key"
            return
        self.gauges["state"] = "starting"
        self.spawn(self._main(), "stream")

    def status(self) -> dict[str, Any]:
        sp = getattr(self, "spend", None)
        return {"backend": getattr(self, "backend", ""), "spend_usd": round(sp.spent, 3) if sp else 0.0,
                "invalid_handles": len(getattr(self, "invalid", []))}

    def _accept(self, it: IntelItem) -> bool:
        if not self.lru.add(it.id):
            return False
        if self.backend == "twitterapi_io" and it.domain.split("/", 1)[-1].lower() not in self.allowed:
            return False
        return True

    def _emit(self, items: list[IntelItem]) -> None:
        for it in items:
            if not self.spend.add(1, now_ms=self.clock.now_ms()):
                self.gauges["state"] = "stopped_cap"
                raise asyncio.CancelledError  # stop the stream task
            if self._accept(it):
                self.publish("intel.item", it)

    async def validate_handles(self, client) -> list[str]:
        """User lookup; returns handles that did not resolve."""
        bad: list[str] = []
        if self.backend == "official":
            for i in range(0, len(self.handles), 100):
                chunk = self.handles[i:i + 100]
                r = await client.get(USERS_BY_URL, params={"usernames": ",".join(chunk)},
                                     headers={"Authorization": f"Bearer {self.key}"})
                r.raise_for_status()
                found = {u["username"].lower() for u in r.json().get("data") or []}
                bad += [h for h in chunk if h.lower() not in found]
                self.spend.add(0, extra_usd=0.01 * len(chunk), now_ms=self.clock.now_ms())
        else:
            for h in self.handles:
                r = await client.get(TWAPI_USER, params={"userName": h}, headers={"x-api-key": self.key})
                ok = r.status_code == 200 and (r.json().get("data") or {}).get("userName")
                if not ok:
                    bad.append(h)
                self.spend.add(0, extra_usd=0.00018, now_ms=self.clock.now_ms())
        self.invalid = bad
        return bad

    async def _main(self) -> None:
        import httpx
        delay = 5.0
        async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=90)) as client:
            try:
                bad = await self.validate_handles(client)
                if bad:
                    self.log.warning("XFeed: %d handles failed lookup: %s", len(bad), bad)
                    self.handles = [h for h in self.handles if h not in bad]
                    self.allowed = {h.lower() for h in self.handles}
            except Exception as e:
                self.record_error(e, "validate")
            while not self.spend.exceeded:
                try:
                    self.gauges["state"] = "streaming"
                    if self.backend == "official":
                        await self._official(client)
                    else:
                        await self._twapi()
                    delay = 5.0
                except asyncio.CancelledError:
                    if self.spend.exceeded:
                        break
                    raise
                except Exception as e:
                    self.gauges["state"] = "reconnecting"
                    self.log.warning("XFeed stream error: %s; retry in %.0fs", e, delay)
                    await self.clock.sleep(delay)
                    delay = min(300.0, delay * 2)
        if self.spend.exceeded:
            self.gauges["state"] = "stopped_cap"

    async def _official(self, client) -> None:
        h = {"Authorization": f"Bearer {self.key}"}
        r = await client.get(RULES_URL, headers=h)
        r.raise_for_status()
        old = [x["id"] for x in r.json().get("data") or []]
        if old:
            (await client.post(RULES_URL, headers=h, json={"delete": {"ids": old}})).raise_for_status()
        rules = [{"value": v, "tag": f"bot{i}"} for i, v in enumerate(build_rules(self.handles))]
        (await client.post(RULES_URL, headers=h, json={"add": rules})).raise_for_status()
        params = {"tweet.fields": "created_at,author_id", "expansions": "author_id", "user.fields": "username"}
        async with client.stream("GET", STREAM_URL, headers=h, params=params) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                self.beat()
                if not line.strip():
                    continue
                it = parse_official(json.loads(line), self.clock.now_ms())
                if it:
                    self._emit([it])

    async def _twapi(self) -> None:
        import websockets
        async with websockets.connect(TWAPI_WS, additional_headers={"x-api-key": self.key},
                                      ping_interval=30) as ws:
            async for raw in ws:
                self.beat()
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    self._emit(parse_twapi(msg, self.clock.now_ms()))
