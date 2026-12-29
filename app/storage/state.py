"""Model status persistence and status constants."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from app.storage.paths import user_config_dir

NOT_INSTALLED = "Not Installed"
DOWNLOADING = "Downloading"
INSTALLING = "Installing"
READY = "Ready"
ERROR = "Error"
UNSUPPORTED = "Unsupported on Current System"

ALL_STATUSES = (NOT_INSTALLED, DOWNLOADING, INSTALLING, READY, ERROR, UNSUPPORTED)


class StateStore:
    """Thread-safe JSON store for per-model install state."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (user_config_dir() / "state.json")
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw
        except (OSError, ValueError):
            self._data = {}

    def _flush(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def get(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            entry = dict(self._data.get(model_id, {}))
        entry.setdefault("status", NOT_INSTALLED)
        entry.setdefault("downloaded", False)
        entry.setdefault("error", "")
        return entry

    def set(self, model_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            # Merge the latest on-disk entries for other models first, so two
            # running instances do not overwrite each other's status updates.
            try:
                disk = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(disk, dict):
                    for key, value in disk.items():
                        if key != model_id and isinstance(value, dict):
                            self._data[key] = value
            except (OSError, ValueError):
                pass
            entry = self._data.setdefault(model_id, {})
            entry.update(fields)
            entry["updated_at"] = time.time()
            if fields.get("status"):
                entry["status_changed_at"] = time.time()
            self._flush()
            return dict(entry)

    def status(self, model_id: str) -> str:
        return self.get(model_id)["status"]

    def clear_error(self, model_id: str) -> None:
        self.set(model_id, error="")

    def all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._data.items()}

    def remove(self, model_id: str) -> None:
        with self._lock:
            self._data.pop(model_id, None)
            self._flush()
