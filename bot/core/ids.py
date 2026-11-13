"""Sortable ids unique across restarts: <prefix>-<session>-<counter>."""
from __future__ import annotations

import itertools


class IdGen:
    def __init__(self, session: int = 1):
        self.session = session
        self._ctr: dict[str, itertools.count] = {}

    def __call__(self, prefix: str) -> str:
        c = self._ctr.get(prefix)
        if c is None:
            c = self._ctr[prefix] = itertools.count(1)
        return f"{prefix}-{self.session}-{next(c)}"


ids = IdGen()


def set_session(session: int) -> None:
    ids.session = session
    ids._ctr.clear()
