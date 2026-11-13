"""Brain: small sqlite key/value store for learner state plus an audit log of changes.

Sync sqlite3 in WAL mode; writes are infrequent (every learn.save_s). Values are
JSON: tuples/sets become lists, dataclasses become dicts, inf/nan become null.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("bot.learn")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, updated_ms INT);
CREATE TABLE IF NOT EXISTS changes (id INTEGER PRIMARY KEY, ts INT, source TEXT, kind TEXT,
    subject TEXT, before TEXT, after TEXT, evidence TEXT);
"""


def _clean(obj: Any) -> Any:
    """Recursively convert obj into plain JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        try:
            items = sorted(obj)
        except TypeError:
            items = list(obj)
        return [_clean(v) for v in items]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _clean(dataclasses.asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):  # numpy-like scalars, just in case
        try:
            return _clean(obj.item())
        except Exception:
            pass
    return str(obj)


def dumps(obj: Any) -> str:
    return json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False)


def _loads(s: str | None) -> Any:
    return None if s is None else json.loads(s)


class Brain:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._learners: dict[str, tuple[Callable[[], Any], Callable[[Any], None]]] = {}

    # ---- key/value ----
    def load(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return _loads(row[0])
        except (ValueError, TypeError):
            log.warning("brain: undecodable value for %s", key)
            return default

    def save(self, key: str, obj: Any, now_ms: int) -> None:
        val = dumps(obj)
        with self._lock:
            self._db.execute(
                "INSERT INTO kv(key, value, updated_ms) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ms=excluded.updated_ms",
                (key, val, int(now_ms)))

    def _has(self, key: str) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM kv WHERE key=?", (key,)).fetchone() is not None

    # ---- learners ----
    def register(self, name: str, export_fn: Callable[[], Any], import_fn: Callable[[Any], None]) -> None:
        self._learners[name] = (export_fn, import_fn)

    def load_all(self) -> list[str]:
        restored: list[str] = []
        for name, (_, import_fn) in self._learners.items():
            try:
                if not self._has(name):
                    continue
                import_fn(self.load(name))
                restored.append(name)
            except Exception:
                log.exception("brain: restoring %s failed", name)
        return restored

    def save_all(self, now_ms: int) -> None:
        rows: list[tuple[str, str, int]] = []
        for name, (export_fn, _) in self._learners.items():
            try:
                rows.append((name, dumps(export_fn()), int(now_ms)))
            except Exception:
                log.exception("brain: exporting %s failed", name)
        if not rows:
            return
        with self._lock:
            try:
                self._db.execute("BEGIN")
                self._db.executemany(
                    "INSERT INTO kv(key, value, updated_ms) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ms=excluded.updated_ms",
                    rows)
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                log.exception("brain: save_all transaction failed")

    # ---- change log ----
    def log_change(self, ts: int, source: str, kind: str, subject: str,
                   before: Any, after: Any, evidence: Any) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO changes(ts, source, kind, subject, before, after, evidence) VALUES(?,?,?,?,?,?,?)",
                (int(ts), source, kind, subject, dumps(before), dumps(after), dumps(evidence)))

    def recent_changes(self, n: int = 50) -> list[dict]:
        """Newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, ts, source, kind, subject, before, after, evidence FROM changes "
                "ORDER BY ts DESC, id DESC LIMIT ?", (int(n),)).fetchall()
        out = []
        for r in rows:
            out.append({"id": r[0], "ts": r[1], "source": r[2], "kind": r[3], "subject": r[4],
                        "before": _loads(r[5]), "after": _loads(r[6]), "evidence": _loads(r[7])})
        return out

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except Exception:
                log.exception("brain: close failed")


def open_brain(cfg) -> Brain:
    from bot.core.config import data_dir
    return Brain(data_dir(cfg) / cfg.learn.brain_file)
