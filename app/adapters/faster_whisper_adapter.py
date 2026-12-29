"""Faster-Whisper (CTranslate2) adapter for Whisper-family models.

Covers:
  * stock Whisper (openai/whisper-*) - normal long-form decoding
  * BuzzASR / C1Tech Persian fine-tunes - greedy decoding, Persian forced
  * Taraneh-WLarge / Taraneh-WMedium / Nava - fine-tunes without timestamp
    tokens: audio is cut at quiet points into <= N second pieces (official
    Taraneh / Nava recipe) and each piece is decoded greedily without
    timestamps.

Hugging Face checkpoints are converted once to CTranslate2 (cached in the
model directory as ``_ct2_cache``). Repos that already ship ``model.bin``
(Nimruz/Nava-ct2) are used directly.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from app.adapters.base import AdapterError, BaseAdapter


def _ensure_ct2(model_dir: Path, cuda: bool, progress) -> Path:
    if (model_dir / "model.bin").exists():
        _ensure_tokenizer_json(model_dir, model_dir) if not (model_dir / "tokenizer.json").exists() else None
        return model_dir
    cache = model_dir / "_ct2_cache"
    if (cache / "model.bin").exists():
        _ensure_tokenizer_json(model_dir, cache)
        return cache
    if cache.exists():
        shutil.rmtree(cache, ignore_errors=True)
    try:
        from ctranslate2.converters import TransformersConverter  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise AdapterError(f"کتابخانه ctranslate2 برای تبدیل وزن‌ها نصب نیست: {exc}") from exc
    copy_files = [
        name for name in (
            "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
            "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
            "normalizer.json", "generation_config.json", "vocabulary.json",
        ) if (model_dir / name).exists()
    ]
    progress(0.1, "تبدیل یک‌باره وزن‌ها به CTranslate2 (ممکن است چند دقیقه طول بکشد) ...")
    try:
        converter = TransformersConverter(str(model_dir), copy_files=copy_files, load_as_float16=cuda)
        converter.convert(str(cache), quantization="float16" if cuda else "float32", force=False)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(cache, ignore_errors=True)
        raise AdapterError(f"تبدیل وزن‌ها به CTranslate2 ناموفق بود: {exc}") from exc
    if not (cache / "model.bin").exists():
        raise AdapterError("تبدیل CTranslate2 فایل model.bin تولید نکرد.")
    _ensure_tokenizer_json(model_dir, cache)
    return cache


def _ensure_tokenizer_json(model_dir: Path, ct2_dir: Path) -> None:
    """Make sure the CT2 directory has tokenizer.json.

    faster-whisper only reads a local tokenizer.json; when it is missing (e.g.
    Taraneh checkpoints ship vocab.json + merges.txt only) faster-whisper tries
    to download the stock Whisper tokenizer from Hugging Face, which fails in
    offline mode. Build tokenizer.json locally from the checkpoint files.
    """
    if (ct2_dir / "tokenizer.json").exists():
        return
    target = ct2_dir / "tokenizer.json"
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        tok.save_pretrained(str(ct2_dir))
    except Exception as exc:  # noqa: BLE001
        if not target.exists():
            raise AdapterError(f"ساخت tokenizer.json از فایل‌های مدل ناموفق بود: {exc}") from exc
    if not target.exists():
        raise AdapterError("فایل tokenizer.json برای Faster-Whisper ساخته نشد.")


class _FasterWhisperBase(BaseAdapter):
    no_timestamps = False

    def _compute_type(self) -> str:
        if self.cuda:
            return "float16"
        precision = (self.ctx.precision or "auto").lower()
        if precision in ("float32", "fp32"):
            return "float32"
        return "int8"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"کتابخانه faster-whisper در محیط اجرا نصب نیست: {exc}") from exc

        ct2_dir = _ensure_ct2(self.model_dir, self.cuda, self.progress)
        compute_type = self._compute_type()
        self.progress(0.2, f"بارگذاری مدل روی {'GPU' if self.cuda else 'CPU'} ({compute_type}) ...")
        try:
            model = WhisperModel(
                str(ct2_dir), device="cuda" if self.cuda else "cpu",
                compute_type=compute_type, cpu_threads=max(1, self.ctx.threads), num_workers=1,
            )
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل Faster-Whisper ناموفق بود: {exc}") from exc

        if self.no_timestamps:
            text, meta = self._transcribe_chunks(model, audio_wav)
        else:
            text, meta = self._transcribe_longform(model, audio_wav)
        return {"text": text, "meta": meta}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _read_audio(audio_wav: str):
        from app.audio.decode import read_wav16k

        return read_wav16k(audio_wav).astype("float32")

    def _transcribe_longform(self, model, audio_wav: str) -> tuple[str, dict]:
        params = self.params
        beam_size = int(params.get("beam_size", 5) or 5)
        vad = bool(params.get("vad_filter", True))
        rep_pen = float(params.get("repetition_penalty", 10) or 10) * 0.1
        kwargs = dict(
            language="fa", task="transcribe", beam_size=beam_size, best_of=beam_size,
            vad_filter=vad, condition_on_previous_text=False,
            repetition_penalty=rep_pen, no_repeat_ngram_size=3,
        )
        # The audio is already decoded to 16 kHz mono PCM by the runner (ffmpeg).
        # Passing float32 samples avoids faster-whisper's own PyAV decode path.
        samples = self._read_audio(audio_wav)
        self.progress(0.3, "تشخیص گفتار ...")
        try:
            segments, info = model.transcribe(samples, **kwargs)
            parts: list[str] = []
            for seg in segments:
                parts.append(seg.text.strip())
                self.progress(0.35, "در حال دریافت متن ...")
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"اجرای Faster-Whisper ناموفق بود: {exc}") from exc
        return " ".join(p for p in parts if p), {"language": getattr(info, "language", "fa"), "beam_size": beam_size}

    def _transcribe_chunks(self, model, audio_wav: str) -> tuple[str, dict]:
        max_chunk = float(self.params.get("max_chunk_sec", 20) or 20)
        chunks = self.split_audio(audio_wav, max_sec=max_chunk, min_sec=min(12.0, max_chunk))
        texts: list[str] = []
        for i, chunk in enumerate(chunks):
            self.progress(0.25 + 0.7 * (i / max(1, len(chunks))), f"تشخیص گفتار قطعه {i + 1} از {len(chunks)} ...")
            try:
                segments, _info = model.transcribe(
                    self._read_audio(chunk.wav_path), language="fa", task="transcribe", beam_size=1, best_of=1,
                    temperature=0.0, without_timestamps=True, condition_on_previous_text=False,
                    vad_filter=False, repetition_penalty=1.0,
                )
                texts.append(" ".join(s.text.strip() for s in segments).strip())
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"اجرای Faster-Whisper روی قطعه {i + 1} ناموفق بود: {exc}") from exc
        return " ".join(t for t in texts if t), {"chunks": len(chunks), "max_chunk_sec": max_chunk}


class FasterWhisperStdAdapter(_FasterWhisperBase):
    """Stock Whisper and standard Whisper fine-tunes (BuzzASR, C1Tech)."""

    name = "faster_whisper_std"
    no_timestamps = False


class FasterWhisperNoTsAdapter(_FasterWhisperBase):
    """Whisper fine-tunes trained without timestamp tokens (Taraneh-W*, Nava)."""

    name = "faster_whisper_nt"
    no_timestamps = True
