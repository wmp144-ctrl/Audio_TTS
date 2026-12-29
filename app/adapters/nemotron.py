"""Nemotron ASR Streaming Persian adapter (official Transformers backend).

Follows the official repo script ``scripts/hf_transcribe_file.py``:
  * files up to ``max_offline_sec`` (default 120 s): one whole-file pass
    ``model.generate(**processor(audio, language="fa-IR"))``
  * longer files: the model's streaming mode, chunk by chunk, with two
    trailing silence chunks so the end of speech is flushed.
The language prompt is always Persian (fa-IR).
"""

from __future__ import annotations

import warnings
from typing import Any

from app.adapters.base import AdapterError, BaseAdapter

SR = 16000
LOOKAHEAD = {"1.1": 13, "0.3": 3, "0.6": 6, "0.08": 0}


class NemotronAdapter(BaseAdapter):
    name = "nemotron"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        try:
            import numpy as np  # noqa: F401
            import torch  # type: ignore
            from transformers import AutoModelForRNNT, AutoProcessor  # type: ignore
            from transformers.utils import logging as hf_logging  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(
                f"نسخه Transformers 5.18 یا PyTorch در محیط اجرا نصب نیست: {exc}"
            ) from exc

        warnings.filterwarnings("ignore", message=".*max_length.*")
        hf_logging.set_verbosity_error()

        lookahead = str(self.params.get("lookahead", "1.1"))
        if lookahead not in LOOKAHEAD:
            lookahead = "1.1"
        max_offline = float(self.params.get("max_offline_sec", 120) or 120)
        device = "cuda" if self.cuda else "cpu"
        dtype = torch.float16 if self.cuda else torch.float32

        self.progress(0.1, f"بارگذاری مدل Nemotron روی {device} ...")
        try:
            processor = AutoProcessor.from_pretrained(str(self.model_dir))
            model = AutoModelForRNNT.from_pretrained(str(self.model_dir)).to(device).eval()
            processor.set_num_lookahead_tokens(LOOKAHEAD[lookahead])
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل Nemotron ناموفق بود: {exc}") from exc

        from app.audio.decode import read_wav16k

        audio = read_wav16k(audio_wav).astype("float32")
        duration = len(audio) / SR
        try:
            if duration <= max_offline:
                self.progress(0.3, "تشخیص گفتار (پردازش یک‌جا) ...")
                inputs = processor(audio, sampling_rate=SR, language="fa-IR").to(model.device, dtype=model.dtype)
                with torch.inference_mode():
                    out = model.generate(**inputs, return_dict_in_generate=True)
                text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
                mode = "whole"
            else:
                self.progress(0.3, "تشخیص گفتار (حالت Streaming برای فایل طولانی) ...")
                text = self._streaming(model, processor, audio, torch)
                mode = "streaming"
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"اجرای مدل Nemotron ناموفق بود: {exc}") from exc
        finally:
            del model
            if self.cuda:
                torch.cuda.empty_cache()
        return {"text": text.strip(), "meta": {"lookahead": lookahead, "mode": mode, "duration_sec": round(duration, 2)}}

    @staticmethod
    def _streaming(model, processor, audio, torch) -> str:
        import numpy as np
        from transformers import TextIteratorStreamer  # type: ignore
        from threading import Thread

        audio = np.concatenate([audio, np.zeros(2 * processor.num_samples_per_audio_chunk, dtype=np.float32)])
        first = processor(
            audio[: processor.num_samples_first_audio_chunk], sampling_rate=SR,
            is_streaming=True, is_first_audio_chunk=True, language="fa-IR", return_tensors="pt",
        ).to(model.device, dtype=model.dtype)

        def chunks():
            yield first.input_features[:, : processor.num_mel_frames_first_audio_chunk, :]
            mel = processor.num_mel_frames_first_audio_chunk
            hop, n_fft = processor.feature_extractor.hop_length, processor.feature_extractor.n_fft
            start = mel * hop - n_fft // 2
            while (end := start + processor.num_samples_per_audio_chunk) < audio.shape[0]:
                x = processor(
                    audio[start:end], sampling_rate=SR, is_streaming=True,
                    is_first_audio_chunk=False, language="fa-IR", return_tensors="pt",
                ).to(model.device, dtype=model.dtype)
                yield x.input_features
                mel += processor.num_mel_frames_per_audio_chunk
                start = mel * hop - n_fft // 2

        streamer = TextIteratorStreamer(processor.tokenizer, skip_special_tokens=True, group_tokens=False)
        kwargs = {**first, "input_features": chunks(), "streamer": streamer}
        thread = Thread(target=model.generate, kwargs=kwargs)
        thread.start()
        text = "".join(streamer)
        thread.join()
        return text.strip()
