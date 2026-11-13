"""Resilient websocket connection: paced subscribe, app-level ping, silence
detection, full-jitter reconnect, global new-connection limiter."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time

from ..core.clock import wall_ns
from collections import deque
from typing import Callable

import websockets

log = logging.getLogger("bot.ws")


class ConnLimiter:
    def __init__(self, per_min: int):
        self.per_min = per_min
        self.stamps: deque[float] = deque()

    async def acquire(self) -> None:
        while True:
            now = time.monotonic()
            while self.stamps and now - self.stamps[0] > 60:
                self.stamps.popleft()
            if len(self.stamps) < self.per_min:
                self.stamps.append(now)
                return
            await asyncio.sleep(60 - (now - self.stamps[0]) + 0.1)


class WsConn:
    def __init__(self, name: str, url: str, on_message: Callable[[str, int], None], *,
                 subscriptions: list[dict] | None = None, app_ping_s: float | None = 20.0,
                 pong_timeout_s: float = 10.0, sub_rate_per_s: float = 20.0,
                 reconnect_base_s: float = 0.5, reconnect_max_s: float = 15.0,
                 limiter: ConnLimiter | None = None, on_state: Callable[[str, str], None] | None = None,
                 lib_ping: bool = False, max_life_s: float | None = None):
        self.name = name
        self.url = url
        self.on_message = on_message
        self.subscriptions = list(subscriptions or [])
        self.app_ping_s = app_ping_s
        self.pong_timeout_s = pong_timeout_s
        self.sub_rate = sub_rate_per_s
        self.base = reconnect_base_s
        self.maxb = reconnect_max_s
        self.limiter = limiter
        self.on_state = on_state
        self.lib_ping = lib_ping
        self.max_life_s = max_life_s
        self.state = "DISCONNECTED"
        self.ws = None
        self.last_rx = 0.0
        self.reconnects = 0
        self.msgs = 0
        self.connected_at = 0.0
        self._stop = False

    def _set(self, s: str) -> None:
        self.state = s
        if self.on_state:
            self.on_state(self.name, s)

    async def send(self, obj: dict) -> None:
        if self.ws is not None:
            await self.ws.send(json.dumps(obj))

    async def run(self) -> None:
        n = 0
        while not self._stop:
            try:
                if self.limiter:
                    await self.limiter.acquire()
                self._set("CONNECTING")
                async with websockets.connect(self.url, ping_interval=20 if self.lib_ping else None,
                                              max_size=8 * 2**20, open_timeout=10, compression=None,
                                              close_timeout=2) as ws:
                    self.ws = ws
                    self.connected_at = time.monotonic()
                    self.last_rx = time.monotonic()
                    self._set("SUBSCRIBING")
                    for sub in self.subscriptions:
                        await ws.send(json.dumps(sub))
                        await asyncio.sleep(1.0 / self.sub_rate)
                    self._set("LIVE")
                    tasks = [asyncio.create_task(self._reader(ws))]
                    if self.app_ping_s:
                        tasks.append(asyncio.create_task(self._pinger(ws)))
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for t in tasks:
                            t.cancel()
                        res = await asyncio.gather(*tasks, return_exceptions=True)
                    errs = [r for r in res if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError)]
                    if errs and not self._stop:
                        raise errs[0]
                    if time.monotonic() - self.connected_at > 60:
                        n = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("%s disconnected: %s", self.name, e)
            finally:
                self.ws = None
            if self._stop:
                break
            self.reconnects += 1
            self._set("BACKOFF")
            delay = random.uniform(0, min(self.maxb, self.base * 2 ** n))
            n += 1
            await asyncio.sleep(delay)
        self._set("CLOSED")

    async def _reader(self, ws) -> None:
        count = 0
        async for raw in ws:
            recv_ns = wall_ns()
            self.last_rx = time.monotonic()
            self.msgs += 1
            try:
                self.on_message(raw if isinstance(raw, str) else raw.decode(), recv_ns)
            except Exception as e:  # parser bugs must not kill the socket
                log.error("%s handler error: %s", self.name, e, exc_info=True)
            count += 1
            if count % 50 == 0:
                await asyncio.sleep(0)
            if self.max_life_s and time.monotonic() - self.connected_at > self.max_life_s:
                await ws.close()
                return

    async def _pinger(self, ws) -> None:
        while True:
            await asyncio.sleep(self.app_ping_s)
            sent = time.monotonic()
            await ws.send(json.dumps({"method": "ping"}))
            await asyncio.sleep(self.pong_timeout_s)
            if self.last_rx < sent:
                raise ConnectionError(f"{self.name}: no frame within {self.pong_timeout_s}s of ping")

    async def stop(self) -> None:
        self._stop = True
        if self.ws is not None:
            await self.ws.close()
