"""Adapter registry: maps model_registry adapter names to adapter classes."""

from __future__ import annotations

from app.adapters.base import AdapterError, BaseAdapter, WorkerContext

_ADAPTERS: dict[str, str] = {
    "sherpa_transducer": "app.adapters.sherpa:SherpaTransducerAdapter",
    "sherpa_nemo_ctc": "app.adapters.sherpa:SherpaNemoCtcAdapter",
    "fastconformer_onnx": "app.adapters.fastconformer:FastConformerOnnxAdapter",
    "faster_whisper_std": "app.adapters.faster_whisper_adapter:FasterWhisperStdAdapter",
    "faster_whisper_nt": "app.adapters.faster_whisper_adapter:FasterWhisperNoTsAdapter",
    "qwen": "app.adapters.qwen:QwenAsrAdapter",
    "nemotron": "app.adapters.nemotron:NemotronAdapter",
    "tinyasr": "app.adapters.tinyasr:TinyAsrAdapter",
    "tinyasr_lm": "app.adapters.tinyasr:TinyAsrLmAdapter",
}


def available_adapters() -> list[str]:
    return sorted(_ADAPTERS)


def get_adapter_class(name: str) -> type[BaseAdapter]:
    if name not in _ADAPTERS:
        raise AdapterError(f"Adapter ناشناخته: {name}")
    module_name, class_name = _ADAPTERS[name].rsplit(":", 1)
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


__all__ = ["AdapterError", "BaseAdapter", "WorkerContext", "available_adapters", "get_adapter_class"]
