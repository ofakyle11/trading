"""Preflight checks before a run. Exit code 2 on any failure."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import sys
import time

import httpx
import websockets

from ..core.config import data_dir, load_dotenv, PROJECT_DIR


async def _ws_check(url: str) -> str:
    async with websockets.connect(url, open_timeout=10) as ws:
        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "bbo", "coin": "BTC"}}))
        t0 = time.time()
        got = 0
        while time.time() - t0 < 8:
            msg = await asyncio.wait_for(ws.recv(), 8)
            if '"bbo"' in msg:
                got += 1
                if got >= 3:
                    break
        await ws.send(json.dumps({"method": "ping"}))
        return f"{got} bbo frames"


def preflight(cfg) -> int:
    root = data_dir(cfg)
    load_dotenv([root / ".env", PROJECT_DIR / ".env"])
    checks: list[tuple[str, bool, str]] = []
    checks.append(("python >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0]))
    free = shutil.disk_usage(root).free / 2**30
    checks.append(("free disk >= 15 GB", free >= 15, f"{free:.0f} GB at {root}"))
    try:
        p = root / "write_test.tmp"
        p.write_text("x")
        p.unlink()
        checks.append(("data dir writable", True, str(root)))
    except OSError as e:
        checks.append(("data dir writable", False, str(e)))
    try:
        r = httpx.post(cfg.md.rest_url, json={"type": "meta"}, timeout=10)
        checks.append(("Hyperliquid REST", r.status_code == 200, f"{len(r.json()['universe'])} perps"))
    except Exception as e:
        checks.append(("Hyperliquid REST", False, str(e)))
    try:
        checks.append(("Hyperliquid websocket", True, asyncio.run(_ws_check(cfg.md.ws_url))))
    except Exception as e:
        checks.append(("Hyperliquid websocket", False, str(e)))
    if cfg.reference.enabled:
        try:
            r = httpx.get(cfg.reference.rest_base + "/fapi/v1/ping", timeout=10)
            checks.append(("Binance futures reachable", r.status_code == 200, f"HTTP {r.status_code}"))
        except Exception as e:
            checks.append(("Binance futures reachable", False, str(e)))
    key = os.environ.get("ANTHROPIC_API_KEY")
    if cfg.llm.enabled:
        checks.append(("ANTHROPIC_API_KEY", True, "set" if key else "NOT set: Claude agents will run in rule mode"))
    s = socket.socket()
    try:
        s.bind((cfg.dashboard.host, cfg.dashboard.port))
        checks.append(("dashboard port free", True, f"{cfg.dashboard.host}:{cfg.dashboard.port}"))
    except OSError:
        checks.append(("dashboard port free", False, f"{cfg.dashboard.port} in use"))
    finally:
        s.close()
    ok = all(c[1] for c in checks)
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("preflight", "OK" if ok else "FAILED")
    return 0 if ok else 2
