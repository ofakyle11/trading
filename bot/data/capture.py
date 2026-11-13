"""Raw frame capture: gzip JSONL written by a background thread, hourly
rotation, size cap. Lets fills be audited and the broker be re-run offline."""
from __future__ import annotations

import gzip
import json
import logging
import queue
import threading
import time
from pathlib import Path

log = logging.getLogger("bot.capture")


class RawCapture:
    def __init__(self, directory: Path, rotate_min: int = 60, max_gb: float = 5.0):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rotate_s = rotate_min * 60
        self.max_bytes = int(max_gb * 2**30)
        self.q: queue.Queue = queue.Queue(maxsize=200_000)
        self.enabled = True
        self.dropped = 0
        self.written = 0
        self._t = threading.Thread(target=self._run, name="capture", daemon=True)
        self._stop = threading.Event()
        self._t.start()

    def put(self, src: str, recv_ns: int, raw: str) -> None:
        if not self.enabled:
            return
        try:
            self.q.put_nowait((src, recv_ns, raw))
        except queue.Full:
            self.dropped += 1

    def _total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.glob("*.jsonl.gz"))

    def _run(self) -> None:
        f = None
        opened = 0.0
        while not self._stop.is_set() or not self.q.empty():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            now = time.time()
            if f is None or now - opened > self.rotate_s:
                if f:
                    f.close()
                if self._total_bytes() > self.max_bytes:
                    self.enabled = False
                    log.warning("raw capture stopped: %.1f GB cap reached", self.max_bytes / 2**30)
                    f = None
                    break
                name = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
                f = gzip.open(self.dir / f"md-{name}.jsonl.gz", "at", compresslevel=3, encoding="utf-8")
                opened = now
            src, recv_ns, raw = item
            f.write(json.dumps({"s": src, "r": recv_ns, "m": raw}, separators=(",", ":")) + "\n")
            self.written += 1
        if f:
            f.close()

    def close(self) -> None:
        self._stop.set()
        self._t.join(timeout=5)


def read_capture(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            yield d["s"], d["r"], d["m"]
