"""Structured logging: JSON lines on a background thread, secrets redacted."""
from __future__ import annotations

import json
import logging
import logging.handlers
import queue
import re
import sys
from pathlib import Path

_SECRET = re.compile(r"(?i)(api[_-]?key|token|secret|authorization|bearer)([\"'=:\s]+)([A-Za-z0-9_\-\.]{8,})")


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if _SECRET.search(msg):
            record.msg = _SECRET.sub(r"\1\2***", msg)
            record.args = ()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S") + f".{int(r.msecs):03d}",
             "lvl": r.levelname, "logger": r.name, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)[-3000:]
        return json.dumps(d, ensure_ascii=False)


_listener: logging.handlers.QueueListener | None = None


def setup_logging(log_dir: Path | None, level: str = "INFO", console: bool = True,
                  max_mb: int = 50, backups: int = 10) -> None:
    global _listener
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    handlers: list[logging.Handler] = []
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(log_dir / "bot.jsonl", maxBytes=max_mb * 2**20,
                                                  backupCount=backups, encoding="utf-8")
        fh.setFormatter(JsonFormatter())
        handlers.append(fh)
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S"))
        handlers.append(ch)
    q: queue.Queue = queue.Queue(-1)
    qh = logging.handlers.QueueHandler(q)
    qh.addFilter(RedactFilter())
    root.addHandler(qh)
    if _listener:
        _listener.stop()
    _listener = logging.handlers.QueueListener(q, *handlers, respect_handler_level=False)
    _listener.start()
    for noisy in ("httpx", "httpcore", "websockets", "uvicorn", "aiosqlite", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def stop_logging() -> None:
    global _listener
    if _listener:
        _listener.stop()
        _listener = None
