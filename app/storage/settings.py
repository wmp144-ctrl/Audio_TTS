"""Persistent user settings (settings.json in the user config directory)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from app.storage.paths import default_models_dir, default_outputs_dir, user_config_dir


def _default_threads() -> int:
    return max(1, (os.cpu_count() or 4) // 2)


DEFAULTS: dict[str, Any] = {
    "models_dir": str(default_models_dir()),
    "outputs_dir": str(default_outputs_dir()),
    "device": "auto",          # auto | cpu | gpu
    "threads": _default_threads(),
    "precision": "auto",       # auto | float16 | int8 | float32
    "wsl_enabled": False,
    "wsl_distro": "",
    "max_ram_mb": 0,           # 0 = no explicit limit
    "hf_token": "",            # only needed for gated repos (C1Tech)
    "normalize_text": False,   # display-time Persian letter normalization only
    "last_model": "",
    "last_audio": "",
}


class Settings:
    def __init__(self) -> None:
        self._path = user_config_dir() / "settings.json"
        self._lock = threading.Lock()
        self._data: dict[str, Any] = dict(DEFAULTS)
        self.load()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                if key in DEFAULTS:
                    self._data[key] = value

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def update(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if key in DEFAULTS:
                self._data[key] = value
        self.save()

    def as_dict(self) -> dict[str, Any]:
        return dict(self._data)

    # Convenience accessors -------------------------------------------------
    @property
    def models_dir(self) -> Path:
        return Path(str(self.get("models_dir"))).expanduser()

    @property
    def outputs_dir(self) -> Path:
        path = Path(str(self.get("outputs_dir"))).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def device(self) -> str:
        return str(self.get("device") or "auto")

    @property
    def threads(self) -> int:
        try:
            return max(1, int(self.get("threads") or 1))
        except (TypeError, ValueError):
            return max(1, (os.cpu_count() or 4) // 2)

    @property
    def precision(self) -> str:
        return str(self.get("precision") or "auto")

    @property
    def hf_token(self) -> str:
        return str(self.get("hf_token") or os.environ.get("HF_TOKEN", "") or "").strip()

    @property
    def wsl_enabled(self) -> bool:
        return bool(self.get("wsl_enabled")) and bool(self.get("wsl_distro"))

    @property
    def wsl_distro(self) -> str:
        return str(self.get("wsl_distro") or "").strip()


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
