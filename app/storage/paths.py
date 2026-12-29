"""Filesystem locations used by the application."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    # Packaged (PyInstaller) build: data dirs live next to the executable.
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    _BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
else:
    # Project root = directory that contains main.py and the app/ package.
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    _BUNDLE_ROOT = PROJECT_ROOT


def user_config_dir() -> Path:
    """Per-user directory for settings and model state."""
    override = os.environ.get("PERSIAN_ASR_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    if platform.system() == "Windows":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "PersianASR"
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "PersianASR"


def default_models_dir() -> Path:
    return PROJECT_ROOT / "models"


def default_outputs_dir() -> Path:
    return PROJECT_ROOT / "outputs"


def logs_dir() -> Path:
    path = PROJECT_ROOT / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def environments_dir() -> Path:
    path = PROJECT_ROOT / "environments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def runtime_build_dir() -> Path:
    path = PROJECT_ROOT / "runtimes" / "build"
    path.mkdir(parents=True, exist_ok=True)
    return path


def runtime_src_dir() -> Path:
    path = PROJECT_ROOT / "runtimes" / "src"
    path.mkdir(parents=True, exist_ok=True)
    return path


def assets_dir() -> Path:
    return _BUNDLE_ROOT / "app" / "assets"


def test_audio_path() -> Path:
    """Short Persian speech clip (Apache-2.0, from ramin-mahmoodi/persian-zipformer-asr)."""
    return assets_dir() / "test_fa.wav"


def is_windows() -> bool:
    return platform.system() == "Windows"
