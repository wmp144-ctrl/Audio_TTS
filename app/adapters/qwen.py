"""Qwen3-ASR adapter using the official ``qwen-asr`` package (Transformers backend).

Two modes:
  * stock Qwen3-ASR 0.6B / 1.7B -> Qwen3ASRModel.transcribe(audio=..., language="Persian"|None)
  * Taraneh-Q0.6B / Q1.7B -> the model card / official Taraneh code says these
    checkpoints were trained with the prompt prefix ``language fa<asr_text>``.
    We build that exact prompt with qwen-asr's own processor and model.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from app.adapters.base import AdapterError, BaseAdapter
from app.audio.decode import TARGET_SR, read_wav16k

TRAINED_PREFIX = "language fa<asr_text>"
_ECHO_RE = re.compile(r"^\s*language\s+[A-Za-z]+\s*<asr_text>\s*")


class QwenAsrAdapter(BaseAdapter):
    name = "qwen"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        try:
            import torch  # type: ignore
            from qwen_asr import Qwen3ASRModel  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بسته رسمی qwen-asr یا PyTorch در محیط اجرا نصب نیست: {exc}") from exc

        max_new_tokens = int(self.params.get("max_new_tokens", 512) or 512)
        dtype = torch.bfloat16 if (self.cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if self.cuda else torch.float32)
        device = "cuda:0" if self.cuda else "cpu"
        self.progress(0.1, f"بارگذاری مدل Qwen3-ASR روی {device} ...")
        try:
            wrapper = Qwen3ASRModel.from_pretrained(
                str(self.model_dir), dtype=dtype, device_map=device,
                max_inference_batch_size=1, max_new_tokens=max_new_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل Qwen3-ASR ناموفق بود: {exc}") from exc

        if self.model.id.startswith("taraneh-q"):
            text = self._transcribe_taraneh(wrapper, audio_wav, max_new_tokens, torch)
        else:
            language = str(self.params.get("language", "Persian"))
            self.progress(0.3, "تشخیص گفتار ...")
            try:
                results = wrapper.transcribe(
                    audio=[audio_wav], language=None if language == "auto" else language,
                )
                text = results[0].text.strip()
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"اجرای Qwen3-ASR ناموفق بود: {exc}") from exc
        return {"text": text, "meta": {"device": device, "dtype": str(dtype)}}

    # ------------------------------------------------------------------ Taraneh-Q
    def _transcribe_taraneh(self, wrapper, audio_wav: str, max_new_tokens: int, torch) -> str:
        from app.audio.chunking import split_at_quiet_points

        model = wrapper.model
        processor = wrapper.processor
        device = getattr(model, "device", "cpu")
        dtype = getattr(model, "dtype", torch.float32)

        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        try:
            base_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"ساخت Prompt با پردازشگر Qwen ناموفق بود: {exc}") from exc
        prompt = base_prompt + TRAINED_PREFIX

        samples = read_wav16k(audio_wav)
        ranges = split_at_quiet_points(samples, TARGET_SR, max_sec=29.0, min_sec=12.0)
        if not ranges:
            return ""
        texts: list[str] = []
        for i, (start, end) in enumerate(ranges):
            self.progress(0.25 + 0.7 * (i / max(1, len(ranges))), f"تشخیص گفتار قطعه {i + 1} از {len(ranges)} ...")
            wav = samples[start:end].astype(np.float32)
            if len(wav) < TARGET_SR // 2:  # Qwen3-ASR needs at least 0.5 s
                wav = np.pad(wav, (0, TARGET_SR // 2 - len(wav)))
            try:
                inputs = processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
                inputs = inputs.to(device).to(dtype)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
                gen = ids.sequences[:, inputs["input_ids"].shape[1]:] if hasattr(ids, "sequences") else ids[:, inputs["input_ids"].shape[1]:]
                raw = processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"اجرای Taraneh-Q روی قطعه {i + 1} ناموفق بود: {exc}") from exc
            texts.append(_ECHO_RE.sub("", raw).strip())
        return " ".join(t for t in texts if t)
