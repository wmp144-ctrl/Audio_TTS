"""Splitting long audio for models with limited input length."""

from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np

from app.audio.decode import TARGET_SR, read_wav16k, write_wav16k


@dataclass
class Chunk:
    index: int
    start_sec: float
    end_sec: float
    wav_path: str = ""
    text: str = ""


def split_at_quiet_points(
    samples: np.ndarray,
    sample_rate: int = TARGET_SR,
    max_sec: float = 29.0,
    min_sec: float = 12.0,
    search_window_sec: float = 0.3,
) -> list[tuple[float, float]]:
    """Return (start, end) sample ranges, each at most ``max_sec`` long.

    Cut points fall on the quietest 0.3 s between ``min_sec`` and ``max_sec``
    after the previous cut. Short audio stays a single piece.
    """
    total = len(samples)
    if total <= int(max_sec * sample_rate):
        return [(0, total)] if total else []
    hop = max(1, int(0.02 * sample_rate))
    win = max(1, int(search_window_sec * sample_rate))
    energy = np.convolve(samples.astype(np.float32) ** 2, np.ones(win, dtype=np.float32) / win, mode="same")[::hop]
    pieces: list[tuple[float, float]] = []
    start = 0
    while total - start > int(max_sec * sample_rate):
        lo = (start + int(min_sec * sample_rate)) // hop
        hi = min((start + int(max_sec * sample_rate)) // hop, len(energy))
        if hi <= lo:
            cut = start + int(max_sec * sample_rate)
        else:
            cut = (lo + int(np.argmin(energy[lo:hi]))) * hop
        pieces.append((start, cut))
        start = cut
    if start < total:
        pieces.append((start, total))
    return pieces


def split_wav_file(
    wav_path: str,
    out_dir: str,
    max_sec: float = 29.0,
    min_sec: float = 12.0,
    min_piece_sec: float = 0.1,
) -> list[Chunk]:
    """Split a 16 kHz mono WAV file into smaller WAV files for the worker."""
    from pathlib import Path

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    samples = read_wav16k(wav_path)
    ranges = split_at_quiet_points(samples, TARGET_SR, max_sec=max_sec, min_sec=min(min_sec, max_sec))
    chunks: list[Chunk] = []
    for i, (start, end) in enumerate(ranges):
        if (end - start) < min_piece_sec * TARGET_SR and chunks:
            continue
        path = str(Path(out_dir) / f"chunk_{i:04d}.wav")
        write_wav16k(path, samples[start:end])
        chunks.append(Chunk(index=len(chunks), start_sec=start / TARGET_SR, end_sec=end / TARGET_SR, wav_path=path))
    return chunks


def wav_duration(path: str) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate() or 1)
