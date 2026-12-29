"""sherpa-onnx adapters: Zipformer transducer and NeMo FastConformer CTC."""

from __future__ import annotations

from typing import Any

from app.adapters.base import AdapterError, BaseAdapter


def _sherpa():
    try:
        import sherpa_onnx  # type: ignore

        return sherpa_onnx
    except Exception as exc:  # noqa: BLE001
        raise AdapterError(f"کتابخانه sherpa-onnx در محیط اجرا نصب نیست: {exc}") from exc


class SherpaTransducerAdapter(BaseAdapter):
    """sherpa-onnx OfflineRecognizer.from_transducer (Rizeh ONNX, Persian Zipformer)."""

    name = "sherpa_transducer"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        import soundfile as sf

        sherpa_onnx = _sherpa()
        encoder = self.require_file("encoder.int8.onnx") if (self.model_dir / "encoder.int8.onnx").exists() else self.require_file("encoder.onnx")
        suffix = ".int8.onnx" if encoder.endswith(".int8.onnx") else ".onnx"
        decoder = self.require_file("decoder" + suffix)
        joiner = self.require_file("joiner" + suffix)
        tokens = self.require_file("tokens.txt")
        method = str(self.params.get("decoding_method", "modified_beam_search"))
        self.progress(0.1, "بارگذاری مدل sherpa-onnx ...")
        try:
            recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens,
                num_threads=self.ctx.threads, sample_rate=16000, feature_dim=80,
                decoding_method=method,
                max_active_paths=int(self.params.get("max_active_paths", 4) or 4),
            )
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل sherpa-onnx ناموفق بود: {exc}") from exc

        chunks = self.split_audio(audio_wav, max_sec=60.0)
        texts: list[str] = []
        for i, chunk in enumerate(chunks):
            self.progress(0.2 + 0.75 * (i / max(1, len(chunks))), f"تشخیص گفتار قطعه {i + 1} از {len(chunks)} ...")
            audio, sr = sf.read(chunk.wav_path, dtype="float32")
            stream = recognizer.create_stream()
            stream.accept_waveform(sr, audio)
            recognizer.decode_stream(stream)
            texts.append(stream.result.text.strip())
        return {"text": " ".join(t for t in texts if t), "meta": {"chunks": len(chunks), "decoding_method": method}}


class SherpaNemoCtcAdapter(BaseAdapter):
    """sherpa-onnx OfflineRecognizer.from_nemo_ctc (Shenava Koochik v1.0 sherpa-onnx bundle)."""

    name = "sherpa_nemo_ctc"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        import soundfile as sf

        sherpa_onnx = _sherpa()
        model = self.require_file("model.onnx")
        tokens = self.require_file("tokens.txt")
        self.progress(0.1, "بارگذاری مدل sherpa-onnx (NeMo CTC) ...")
        try:
            recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=model, tokens=tokens, num_threads=self.ctx.threads,
            )
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل NeMo CTC ناموفق بود: {exc}") from exc

        chunks = self.split_audio(audio_wav, max_sec=60.0)
        texts: list[str] = []
        for i, chunk in enumerate(chunks):
            self.progress(0.2 + 0.75 * (i / max(1, len(chunks))), f"تشخیص گفتار قطعه {i + 1} از {len(chunks)} ...")
            audio, sr = sf.read(chunk.wav_path, dtype="float32")
            stream = recognizer.create_stream()
            stream.accept_waveform(sr, audio)
            recognizer.decode_stream(stream)
            texts.append(stream.result.text.strip())
        return {"text": " ".join(t for t in texts if t), "meta": {"chunks": len(chunks)}}
