"""CLI: python -m bot run | preflight | report

  run        --config config.yaml [--duration 24] [--run-id ID] [--resume] [--set key=value ...]
  preflight  --config config.yaml
  report     --run-id ID [--final]
"""
from __future__ import annotations

import argparse
import sys

from .core.config import ConfigError, data_dir, load_config, PROJECT_DIR


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bot")
    ap.add_argument("command", choices=["run", "preflight", "report"])
    ap.add_argument("--config", default=str(PROJECT_DIR / "config.yaml"))
    ap.add_argument("--duration", type=float, default=None, help="hours (overrides run.duration_h)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    try:
        cfg, h = load_config(a.config if a.config and __import__("os").path.exists(a.config) else None, a.set)
    except ConfigError as e:
        print(f"config error: {e}")
        return 2
    if a.command == "run":
        from .app import main_run
        dur = a.duration if a.duration is not None else cfg.run.duration_h
        return main_run(cfg, h, a.run_id, a.resume or bool(cfg.run.resume and a.resume), dur)
    if a.command == "preflight":
        from .services.preflight import preflight
        return preflight(cfg)
    if a.command == "report":
        from .services.reports import write_report
        if not a.run_id:
            print("--run-id required")
            return 2
        p = write_report(data_dir(cfg) / "runs" / a.run_id / "bot.sqlite", cfg, h, a.run_id, final=a.final)
        print(p)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
