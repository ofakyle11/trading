from __future__ import annotations

import logging
from dataclasses import dataclass

from bot.learn.brain import Brain


@dataclass
class _Pt:
    x: float
    y: tuple


def test_round_trip_across_instances(tmp_path):
    p = tmp_path / "brain.sqlite"
    b = Brain(p)
    b.save("a", {"t": (1, 2), "s": {3}, "inf": float("inf"), "nan": float("nan"), "dc": _Pt(1.5, (2, 3))}, 1000)
    b.save("a", {"t": (1, 2), "s": {3}, "inf": float("inf"), "nan": float("nan"), "dc": _Pt(1.5, (2, 3))}, 2000)
    b.close()
    b2 = Brain(p)
    assert b2.load("a") == {"t": [1, 2], "s": [3], "inf": None, "nan": None, "dc": {"x": 1.5, "y": [2, 3]}}
    assert b2.load("missing", default=7) == 7
    b2.close()


class _Learner:
    def __init__(self, v=0):
        self.v = v

    def export(self):
        return {"v": self.v}

    def imp(self, d):
        self.v = d["v"]


def test_register_save_all_load_all(tmp_path):
    p = tmp_path / "brain.sqlite"
    b = Brain(p)
    a, c = _Learner(5), _Learner(9)
    b.register("a", a.export, a.imp)
    b.register("c", c.export, c.imp)
    b.save_all(123)
    b.close()

    b2 = Brain(p)
    a2, c2, new = _Learner(), _Learner(), _Learner(42)
    b2.register("a", a2.export, a2.imp)
    b2.register("c", c2.export, c2.imp)
    b2.register("new", new.export, new.imp)
    assert sorted(b2.load_all()) == ["a", "c"]
    assert (a2.v, c2.v, new.v) == (5, 9, 42)
    b2.close()


def test_failing_learner_isolated(tmp_path, caplog):
    p = tmp_path / "brain.sqlite"
    b = Brain(p)
    good = _Learner(3)

    def bad_export():
        raise RuntimeError("boom")

    b.register("bad", bad_export, lambda d: None)
    b.register("good", good.export, good.imp)
    with caplog.at_level(logging.ERROR, logger="bot.learn"):
        b.save_all(1)  # bad export must not stop good
    assert b.load("good") == {"v": 3}
    b.save("bad", {"v": 1}, 1)

    def bad_import(d):
        raise ValueError("nope")

    b2_good = _Learner()
    b.register("bad", lambda: {}, bad_import)
    b.register("good", b2_good.export, b2_good.imp)
    with caplog.at_level(logging.ERROR, logger="bot.learn"):
        restored = b.load_all()
    assert restored == ["good"]
    assert b2_good.v == 3
    assert any("bad" in r.getMessage() for r in caplog.records)
    b.close()


def test_log_change_and_recent_order(tmp_path):
    b = Brain(tmp_path / "brain.sqlite")
    b.log_change(100, "lab", "promote", "Momentum", {"k": 1}, {"k": 2}, {"t": 3.1, "n": (150, 160)})
    b.log_change(300, "strategist", "rule", "Rule:x", None, {"id": "x"}, "because")
    b.log_change(200, "lab", "rollback", "Momentum", {"k": 2}, {"k": 1}, {"t": float("-inf")})
    ch = b.recent_changes()
    assert [c["ts"] for c in ch] == [300, 200, 100]
    assert ch[2]["evidence"] == {"t": 3.1, "n": [150, 160]}
    assert ch[1]["evidence"] == {"t": None}
    assert ch[0]["before"] is None and ch[0]["evidence"] == "because"
    assert len(b.recent_changes(2)) == 2
    b.close()
