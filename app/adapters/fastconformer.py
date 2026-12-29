"""ONNX adapter for Shenava FastConformer-115M (official fp16 CTC export).

Feature pipeline follows the repo's 115m_preprocessor.json exactly:
16 kHz mono, 80-bin Slaney log-mel, n_fft 512, win 400 (periodic=False),
hop 160, centered STFT with reflect padding 256, power spectrum, natural log
with add guard 5.96e-8, per-mel-bin mean/variance normalization over valid
frames, fixed 2005 frames zero-padded. Greedy CTC decode using 115m_tokens.json.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from app.adapters.base import AdapterError, BaseAdapter
from app.audio.decode import TARGET_SR, read_wav16k

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP = 160
N_MELS = 80
FIXED_FRAMES = 2005
LOG_GUARD = 5.960464477539063e-08
NORM_EPS = 1e-05


def _mel_filters(path: str) -> np.ndarray:
    data = json.loads(open(path, encoding="utf-8").read())
    if isinstance(data, dict):
        for key in ("mel_filters", "filters", "mel_basis", "matrix"):
            if key in data:
                data = data[key]
                break
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        raise AdapterError("ساختار فایل فیلترهای Mel معتبر نیست")
    if arr.shape == (N_MELS, N_FFT // 2 + 1):
        return arr
    if arr.shape == (N_FFT // 2 + 1, N_MELS):
        return arr.T
    raise AdapterError(f"ابعاد فیلترهای Mel نامعتبر است: {arr.shape}")


def _hann_window() -> np.ndarray:
    # window_formula: 0.5 - 0.5*cos(2*pi*i/(win_length-1))  (periodic = False)
    i = np.arange(WIN_LENGTH, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * i / (WIN_LENGTH - 1))).astype(np.float32)


def compute_features(samples: np.ndarray, mel: np.ndarray) -> tuple[np.ndarray, int]:
    """Return (features [80, 2005] float32, valid_frame_count) for one <=20.05 s piece."""
    samples = np.asarray(samples, dtype=np.float32)
    n = len(samples)
    valid_frames = max(1, min(FIXED_FRAMES, n // HOP + 1))
    padded = np.pad(samples, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:valid_frames]
    if frames.shape[0] < valid_frames:  # very short input
        pad_rows = valid_frames - frames.shape[0]
        frames = np.vstack([frames, np.zeros((pad_rows, N_FFT), dtype=frames.dtype)])
    window = np.zeros(N_FFT, dtype=np.float32)
    offset = (N_FFT - WIN_LENGTH) // 2  # 56
    window[offset:offset + WIN_LENGTH] = _hann_window()
    spectrum = np.fft.rfft(frames.astype(np.float32) * window, n=N_FFT, axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)  # [T, 257]
    mel_spec = power @ mel.T  # [T, 80]
    log_mel = np.log(mel_spec + LOG_GUARD).T.astype(np.float32)  # [80, T]
    mean = log_mel.mean(axis=1, keepdims=True)
    var = log_mel.var(axis=1, keepdims=True)
    norm = (log_mel - mean) / np.sqrt(var + NORM_EPS)
    out = np.zeros((N_MELS, FIXED_FRAMES), dtype=np.float32)
    out[:, :valid_frames] = norm.astype(np.float32)
    return out, valid_frames


class FastConformerOnnxAdapter(BaseAdapter):
    name = "fastconformer_onnx"

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        try:
            import onnxruntime as ort
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"onnxruntime در محیط اجرا نصب نیست: {exc}") from exc

        model_path = self.require_file("fastconformer_ctc_fixed2005_fp16.onnx")
        mel = _mel_filters(self.require_file("115m_mel_filters.json"))
        tok_data = json.loads(open(self.require_file("115m_tokens.json"), encoding="utf-8").read())
        tokens = tok_data["tokens"] if isinstance(tok_data, dict) else tok_data
        blank_id = int(tok_data.get("blank_id", 1024)) if isinstance(tok_data, dict) else 1024
        special = {"<pad>", "<unk>", "<blank>", "<sos>", "<eos>"}

        self.progress(0.1, "بارگذاری مدل ONNX ...")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, self.ctx.threads)
        so.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"بارگذاری مدل ONNX ناموفق بود: {exc}") from exc
        in_names = [i.name for i in session.get_inputs()]
        out_names = [o.name for o in session.get_outputs()]

        window_sec = float(self.params.get("window_sec", 20) or 20)
        window_sec = min(window_sec, 20.0)
        samples = read_wav16k(audio_wav)
        from app.audio.chunking import split_at_quiet_points

        ranges = split_at_quiet_points(samples, SAMPLE_RATE, max_sec=window_sec, min_sec=max(2.0, window_sec * 0.5))
        if not ranges:
            return {"text": "", "meta": {"chunks": 0}}

        texts: list[str] = []
        for idx, (start, end) in enumerate(ranges):
            self.progress(0.15 + 0.8 * (idx / max(1, len(ranges))), f"تشخیص گفتار قطعه {idx + 1} از {len(ranges)} ...")
            feats, valid = compute_features(samples[start:end], mel)
            feed = {
                "processed_signal": feats[None, :, :],
                "processed_signal_length": np.asarray([valid], dtype=np.int64),
            }
            feed = {k: v for k, v in feed.items() if k in in_names}
            try:
                outputs = session.run(None, feed)
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"اجرای مدل ONNX ناموفق بود: {exc}") from exc
            result = dict(zip(out_names, outputs))
            logits = np.asarray(result.get("logits", outputs[0]), dtype=np.float32)
            if logits.ndim == 3:
                logits = logits[0]
            encoded_lengths = result.get("encoded_lengths")
            steps = int(np.ceil(valid / 8))
            if encoded_lengths is not None:
                steps = min(steps, int(np.asarray(encoded_lengths).reshape(-1)[0]))
            steps = min(steps, logits.shape[0])
            ids = logits[:steps].argmax(axis=-1).tolist()
            pieces: list[str] = []
            prev = -1
            for tid in ids:
                if tid != prev and tid != blank_id:
                    if 0 <= tid < len(tokens):
                        tok = tokens[tid]
                        if tok not in special and not (tok.startswith("<") and tok.endswith(">")):
                            pieces.append(tok)
                prev = tid
            text = "".join(pieces).replace("\u2581", " ").strip()
            texts.append(text)
        return {"text": " ".join(t for t in texts if t), "meta": {"chunks": len(ranges)}}
