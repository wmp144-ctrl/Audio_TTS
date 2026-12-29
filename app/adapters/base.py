"""Base adapter contract. Every adapter runs inside an isolated worker process."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class AdapterError(Exception):
    """Raised with a user-facing (Persian) error message."""


ProgressFn = Callable[[float, str], None]


@dataclass
class WorkerContext:
    model: Any                       # ModelSpec
    model_dir: Path
    work_dir: Path
    device: str = "cpu"              # "cpu" or "cuda"
    threads: int = 4
    precision: str = "auto"
    hf_token: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    progress: ProgressFn = lambda value, message: None


class BaseAdapter:
    name = "base"

    def __init__(self, ctx: WorkerContext) -> None:
        self.ctx = ctx
        self.model = ctx.model
        self.model_dir = Path(ctx.model_dir)
        self.work_dir = Path(ctx.work_dir)
        self.params = ctx.params
        self.cuda = ctx.device == "cuda"

    def file(self, rel: str) -> str:
        return str(self.model_dir / rel)

    def require_file(self, rel: str) -> str:
        path = self.model_dir / rel
        if not path.exists():
            raise AdapterError(f"فایل مدل پیدا نشد: {path}. لطفاً مدل را دوباره نصب کنید.")
        return str(path)

    def progress(self, value: float, message: str = "") -> None:
        self.ctx.progress(max(0.0, min(1.0, float(value))), message)

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        raise NotImplementedError

    # Shared helper for CPU-only engines: split long audio at quiet points.
    def split_audio(self, audio_wav: str, max_sec: float, min_sec: float | None = None) -> list:
        from app.audio.chunking import split_wav_file
        from app.audio.decode import wav_samples

        samples = wav_samples(audio_wav)
        duration = len(samples) / 16000.0
        if duration <= max_sec:
            return [_SimpleChunk(audio_wav, 0.0, duration, 0)]
        out_dir = self.work_dir / "chunks"
        return split_wav_file(
            audio_wav, str(out_dir), max_sec=max_sec,
            min_sec=min(min_sec if min_sec is not None else max(4.0, max_sec * 0.45), max_sec),
        )


@dataclass
class _SimpleChunk:
    wav_path: str
    start_sec: float
    end_sec: float
    index: int
    text: str = ""
