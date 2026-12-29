"""Audio file metadata (duration, stream info) using ffprobe with a pure-Python fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AudioInfo:
    path: str
    duration_sec: float
    sample_rate: int = 0
    channels: int = 0
    codec: str = ""
    file_size: int = 0

    @property
    def duration_text(self) -> str:
        total = int(round(self.duration_sec))
        hours, rem = divmod(total, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    @property
    def size_text(self) -> str:
        size = float(self.file_size)
        for unit in ("بایت", "کیلوبایت", "مگابایت", "گیگابایت"):
            if size < 1024 or unit == "گیگابایت":
                return f"{size:.1f} {unit}" if unit != "بایت" else f"{int(size)} بایت"
            size /= 1024
        return f"{size:.1f} گیگابایت"


def ffprobe_path() -> str | None:
    return shutil.which("ffprobe")


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def probe_audio(path: str) -> AudioInfo:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"فایل پیدا نشد: {path}")
    size = p.stat().st_size
    ffprobe = ffprobe_path()
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries",
                 "format=duration:stream=codec_name,sample_rate,channels,codec_type",
                 "-of", "json", str(p)],
                capture_output=True, text=True, check=True, timeout=30,
            ).stdout
            data = json.loads(out)
            duration = float(data.get("format", {}).get("duration") or 0.0)
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "audio":
                    return AudioInfo(
                        path=str(p),
                        duration_sec=duration,
                        sample_rate=int(stream.get("sample_rate") or 0),
                        channels=int(stream.get("channels") or 0),
                        codec=str(stream.get("codec_name") or ""),
                        file_size=size,
                    )
            if duration:
                return AudioInfo(path=str(p), duration_sec=duration, file_size=size)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wav:
                frames = wav.getnframes()
                rate = wav.getframerate()
                return AudioInfo(
                    path=str(p),
                    duration_sec=frames / float(rate or 1),
                    sample_rate=rate,
                    channels=wav.getnchannels(),
                    codec="pcm",
                    file_size=size,
                )
        except (OSError, wave.Error):
            pass
    return AudioInfo(path=str(p), duration_sec=0.0, file_size=size)
