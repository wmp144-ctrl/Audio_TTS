"""Supported audio/video input formats."""

from __future__ import annotations

SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mkv")

FILE_DIALOG_FILTER = (
    "فایل‌های صوتی و تصویری ("
    + " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
    + ");;همه فایل‌ها (*)"
)


def is_supported(path: str) -> bool:
    return path.lower().endswith(SUPPORTED_EXTENSIONS)
