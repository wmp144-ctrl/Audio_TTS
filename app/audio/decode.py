"""Decode any supported input to 16 kHz mono PCM WAV without touching the source file."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from app.audio.info import ffmpeg_path

TARGET_SR = 16000


def decode_to_wav16k(src: str, dst: str | None = None) -> str:
    """Convert ``src`` to a temporary 16 kHz mono 16-bit PCM WAV and return its path.

    The source file is only read, never modified.
    """
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg پیدا نشد. ffmpeg را نصب کنید و در PATH قرار دهید (یا با اسکریپت scripts/install_ffmpeg_windows.ps1 نصب کنید)."
        )
    if dst is None:
        fd, dst = tempfile.mkstemp(prefix="persian_asr_", suffix=".wav")
        Path(dst).unlink(missing_ok=True)
    else:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not Path(dst).exists() or Path(dst).stat().st_size <= 44:
        raise RuntimeError(f"خواندن فایل صوت با ffmpeg ممکن نشد: {result.stderr.strip()[:400]}")
    return str(dst)


def read_wav16k(path: str) -> np.ndarray:
    """Read a 16 kHz mono WAV file as float32 samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != TARGET_SR:
            raise ValueError(f"نرخ نمونه‌برداری باید {TARGET_SR} باشد، دریافت شد {wav.getframerate()}")
        if wav.getsampwidth() != 2:
            raise ValueError("فقط WAV 16-bit پشتیبانی می‌شود")
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


# Alias used by adapters.
wav_samples = read_wav16k


def write_wav16k(path: str, samples: np.ndarray) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(TARGET_SR)
        wav.writeframes(pcm.tobytes())


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None
