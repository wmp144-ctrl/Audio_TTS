"""Loads model_registry/models.json and exposes typed model/runtime specs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.storage.paths import PROJECT_ROOT

REGISTRY_PATH = PROJECT_ROOT / "model_registry" / "models.json"


@dataclass(frozen=True)
class DownloadFile:
    remote: str
    local: str
    size: int = 0


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label_fa: str
    type: str = "bool"          # bool | int | choice
    default: Any = None
    choices: tuple = ()
    min: int | None = None
    max: int | None = None
    scale: float = 1.0
    help_fa: str = ""


@dataclass(frozen=True)
class RuntimeSpec:
    id: str
    title_fa: str
    python: str = ""
    requirements: str = ""
    imports: tuple = ()
    rust: bool = False
    needs_kenlm: bool = False


@dataclass(frozen=True)
class ModelSpec:
    id: str
    order: int
    name: str
    name_fa: str
    group: str
    description_fa: str
    size_mb: int
    source_url: str
    code_url: str
    repo: str
    revision: str
    gated: bool
    license: str
    adapter: str
    runtime: str
    download_files: tuple[DownloadFile, ...]
    min_ram_mb: int = 1024
    min_vram_mb: int = 0
    supports_gpu: bool = False
    supports_cpu: bool = True
    platform: dict = field(default_factory=dict)
    params: tuple[ParamSpec, ...] = ()
    notes_fa: str = ""
    gated_note_fa: str = ""

    def default_params(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}

    @property
    def total_download_bytes(self) -> int:
        return sum(f.size for f in self.download_files)

    @property
    def requires_wsl2(self) -> bool:
        return self.platform.get("windows") == "wsl2"

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.repo}"


class Registry:
    def __init__(self, data: dict[str, Any]) -> None:
        self._runtimes: dict[str, RuntimeSpec] = {}
        for rid, raw in data.get("runtimes", {}).items():
            self._runtimes[rid] = RuntimeSpec(
                id=rid,
                title_fa=raw.get("title_fa", rid),
                python=str(raw.get("python", "")),
                requirements=str(raw.get("requirements", "")),
                imports=tuple(raw.get("imports", [])),
                rust=bool(raw.get("rust", False)),
                needs_kenlm=bool(raw.get("needs_kenlm", False)),
            )
        models: list[ModelSpec] = []
        for raw in data.get("models", []):
            params = tuple(
                ParamSpec(
                    key=p["key"],
                    label_fa=p.get("label_fa", p["key"]),
                    type=p.get("type", "bool"),
                    default=p.get("default"),
                    choices=tuple(p.get("choices", ())),
                    min=p.get("min"),
                    max=p.get("max"),
                    scale=float(p.get("scale", 1.0)),
                    help_fa=p.get("help_fa", ""),
                )
                for p in raw.get("params", [])
            )
            files = tuple(
                DownloadFile(remote=f["remote"], local=f.get("local", f["remote"]), size=int(f.get("size", 0)))
                for f in raw.get("download_files", [])
            )
            models.append(
                ModelSpec(
                    id=raw["id"],
                    order=int(raw.get("order", 0)),
                    name=raw["name"],
                    name_fa=raw.get("name_fa", raw["name"]),
                    group=raw.get("group", "persian"),
                    description_fa=raw.get("description_fa", ""),
                    size_mb=int(raw.get("size_mb", 0)),
                    source_url=raw.get("source_url", ""),
                    code_url=raw.get("code_url", ""),
                    repo=raw.get("repo", ""),
                    revision=raw.get("revision", "main"),
                    gated=bool(raw.get("gated", False)),
                    license=raw.get("license", ""),
                    adapter=raw["adapter"],
                    runtime=raw["runtime"],
                    download_files=files,
                    min_ram_mb=int(raw.get("min_ram_mb", 1024)),
                    min_vram_mb=int(raw.get("min_vram_mb", 0)),
                    supports_gpu=bool(raw.get("supports_gpu", False)),
                    supports_cpu=bool(raw.get("supports_cpu", True)),
                    platform=dict(raw.get("platform", {})),
                    params=params,
                    notes_fa=raw.get("notes_fa", ""),
                    gated_note_fa=raw.get("gated_note_fa", ""),
                )
            )
        models.sort(key=lambda m: m.order)
        self._models = models
        self._by_id = {m.id: m for m in models}

    def models(self) -> list[ModelSpec]:
        return list(self._models)

    def get(self, model_id: str) -> ModelSpec:
        return self._by_id[model_id]

    def runtime(self, runtime_id: str) -> RuntimeSpec:
        return self._runtimes[runtime_id]

    def runtimes(self) -> list[RuntimeSpec]:
        return list(self._runtimes.values())


_cache: Registry | None = None


def load_registry(path: Path | None = None) -> Registry:
    global _cache
    if path is None and _cache is not None:
        return _cache
    source = path or REGISTRY_PATH
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    registry = Registry(data)
    if path is None:
        _cache = registry
    return registry
