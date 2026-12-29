"""Simple logging setup: rotating file in logs/app.log plus in-memory lines for the UI."""

from __future__ import annotations

import logging
import logging.handlers
import threading
from collections import deque

from app.storage.paths import logs_dir

_lines: deque[str] = deque(maxlen=500)
_lock = threading.Lock()
_configured = False


class _MemoryHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            return
        with _lock:
            _lines.append(message)


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    _configured = True
    root = logging.getLogger("persian_asr")
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.handlers.RotatingFileHandler(
        logs_dir() / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    mem = _MemoryHandler()
    mem.setFormatter(fmt)
    root.addHandler(mem)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"persian_asr.{name}")


def recent_lines() -> list[str]:
    with _lock:
        return list(_lines)
