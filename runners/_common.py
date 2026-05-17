#!/usr/bin/env python3
"""runners/_common.py — shared utilities for all runners.

Provides:
- `setup_logging` — dual file + console logging
- `atomic_write_json` / `atomic_read_json` — crash-safe per-seed result writes
- `RunLock` — atomic `RUNNING.lock/` directory per `feedback_manual_dispatch_pattern.md`
- `seed_done` / `seed_failed` / `seed_running` — file-based status flags
"""
from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(output_dir: Path, name: str) -> logging.Logger:
    """Dual logging: console + file in `output_dir/<name>_<ts>.log`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"{name}_{ts}.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    logging.info(f"[LOG] {log_file}")
    return logging.getLogger(name)


def atomic_write_json(path: Path, data: dict) -> None:
    """Atomic write via temp file + os.replace. Safe under concurrent SIGKILL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=str(path.parent), suffix=".tmp"
    ) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp_name = tmp.name
    os.replace(tmp_name, str(path))


def atomic_read_json(path: Path) -> Optional[dict]:
    """Read JSON or return None if missing/corrupt."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


class RunLock:
    """Atomic lock via mkdir per `feedback_manual_dispatch_pattern.md`.

    Usage:
        with RunLock(seed_dir, info={"seed": 42, "phase": "baseline"}):
            ... run experiment ...
            # atomic write of metrics.json happens INSIDE this context

    On crash: lock dir remains → status = FAILED. Restart logic looks for
    `metrics.json` (DONE), `RUNNING.lock/` (in progress), `FAILED.flag` (failed),
    or none (PENDING).
    """

    def __init__(self, seed_dir: Path, info: Optional[dict] = None):
        self.seed_dir = Path(seed_dir)
        self.lock_dir = self.seed_dir / "RUNNING.lock"
        self.info = info or {}

    def __enter__(self):
        self.seed_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.lock_dir.mkdir(exist_ok=False)  # atomic
        except FileExistsError:
            raise RuntimeError(
                f"[LOCK] {self.lock_dir} already exists — another run in progress? "
                f"Delete manually if stale."
            )
        info_full = {
            **self.info,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "start_ts": datetime.now().isoformat(),
        }
        atomic_write_json(self.lock_dir / "info.txt", info_full)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            # Success — leave lock for caller to remove AFTER metrics.json written
            return False
        # Failure — flag it
        flag = self.seed_dir / "FAILED.flag"
        atomic_write_json(
            flag,
            {
                "error_type": str(exc_type.__name__) if exc_type else "Unknown",
                "error_msg": str(exc_val) if exc_val else "",
                "end_ts": datetime.now().isoformat(),
            },
        )
        return False  # propagate exception

    def release(self) -> None:
        """Remove RUNNING.lock/ after metrics.json successfully written."""
        if self.lock_dir.exists():
            for f in self.lock_dir.iterdir():
                f.unlink()
            self.lock_dir.rmdir()


def seed_status(seed_dir: Path) -> str:
    """Return one of: DONE / RUNNING / FAILED / PENDING."""
    p = Path(seed_dir)
    if (p / "metrics.json").exists():
        return "DONE"
    if (p / "RUNNING.lock").exists():
        return "RUNNING"
    if (p / "FAILED.flag").exists():
        return "FAILED"
    return "PENDING"
