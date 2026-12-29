"""Detect CPU, RAM, GPU/VRAM, CUDA, disk space and OS version."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.storage.paths import PROJECT_ROOT


@dataclass
class GpuInfo:
    name: str
    vram_mb: int = 0
    driver: str = ""


@dataclass
class SystemInfo:
    os_name: str = ""
    os_version: str = ""
    os_build: str = ""
    python_version: str = ""
    cpu_name: str = ""
    cpu_cores: int = 0
    cpu_threads: int = 0
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpus: list[GpuInfo] = field(default_factory=list)
    cuda_available: bool = False
    cuda_version: str = ""
    disk_free_gb: float = 0.0
    is_windows: bool = False
    wsl_available: bool = False

    @property
    def primary_gpu(self) -> GpuInfo | None:
        return self.gpus[0] if self.gpus else None

    @property
    def vram_mb(self) -> int:
        return max((g.vram_mb for g in self.gpus), default=0)

    def summary_fa(self) -> str:
        lines = [
            f"سیستم‌عامل: {self.os_name} {self.os_version} (Build {self.os_build})" if self.os_build else f"سیستم‌عامل: {self.os_name} {self.os_version}",
            f"پردازنده: {self.cpu_name or 'نامشخص'} ({self.cpu_threads} رشته)",
            f"حافظه RAM: {self.ram_total_mb / 1024:.1f} GB کل / {self.ram_available_mb / 1024:.1f} GB آزاد",
            f"پایتون: {self.python_version}",
        ]
        if self.gpus:
            for gpu in self.gpus:
                lines.append(f"کارت گرافیک: {gpu.name} ({gpu.vram_mb / 1024:.1f} GB VRAM)")
        else:
            lines.append("کارت گرافیک: شناسایی نشد (اجرا روی CPU)")
        lines.append(f"CUDA: {'نسخه ' + self.cuda_version if self.cuda_available else 'در دسترس نیست'}")
        lines.append(f"فضای آزاد دیسک: {self.disk_free_gb:.1f} GB")
        lines.append(f"WSL2: {'در دسترس' if self.wsl_available else 'در دسترس نیست'}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str], timeout: int = 10) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (result.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _total_ram_mb() -> tuple[int, int]:
    system = platform.system()
    if system == "Linux":
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, rest = line.partition(":")
                parts = rest.strip().split()
                if parts:
                    info[key] = int(parts[0]) // 1024
            return info.get("MemTotal", 0), info.get("MemAvailable", 0)
        except OSError:
            return 0, 0
    if system == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024)), int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass
    if system == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        if out.isdigit():
            return int(out) // (1024 * 1024), 0
    return 0, 0


def _cpu_name() -> str:
    system = platform.system()
    if system == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], timeout=15)
        if out:
            return out.splitlines()[0].strip()
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _nvidia_smi() -> tuple[list[GpuInfo], str]:
    if not shutil.which("nvidia-smi"):
        return [], ""
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            gpus.append(GpuInfo(name=parts[0], vram_mb=int(parts[1]), driver=parts[2] if len(parts) > 2 else ""))
    cuda_out = _run(["nvidia-smi"])
    cuda_version = ""
    marker = "CUDA Version:"
    if marker in cuda_out:
        cuda_version = cuda_out.split(marker, 1)[1].strip().split()[0].strip("|")
    return gpus, cuda_version


def _windows_gpus() -> list[GpuInfo]:
    out = _run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"],
        timeout=15,
    )
    if not out:
        return []
    try:
        import json

        data = json.loads(out)
        if isinstance(data, dict):
            data = [data]
        gpus = []
        for item in data:
            name = str(item.get("Name", "")).strip()
            if not name:
                continue
            ram = item.get("AdapterRAM") or 0
            try:
                vram_mb = int(ram) // (1024 * 1024)
            except (TypeError, ValueError):
                vram_mb = 0
            gpus.append(GpuInfo(name=name, vram_mb=vram_mb))
        return gpus
    except ValueError:
        return []


def detect() -> SystemInfo:
    system = platform.system()
    total_ram, avail_ram = _total_ram_mb()
    info = SystemInfo(
        os_name=f"Windows {platform.release()}" if system == "Windows" else f"{system} {platform.release()}",
        os_version=platform.version(),
        os_build=platform.version().split(".")[-1] if system == "Windows" else "",
        python_version=platform.python_version(),
        cpu_name=_cpu_name(),
        cpu_cores=os.cpu_count() or 0,
        cpu_threads=os.cpu_count() or 0,
        ram_total_mb=total_ram,
        ram_available_mb=avail_ram,
        is_windows=system == "Windows",
    )
    try:
        info.disk_free_gb = round(shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3), 1)
    except OSError:
        info.disk_free_gb = 0.0

    gpus, cuda_version = _nvidia_smi()
    if not gpus and system == "Windows":
        gpus = [g for g in _windows_gpus() if "microsoft basic" not in g.name.lower()]
    info.gpus = gpus
    info.cuda_available = bool(cuda_version) or bool(gpus and any("nvidia" in g.name.lower() for g in gpus))
    info.cuda_version = cuda_version

    if system == "Windows" and shutil.which("wsl"):
        out = _run(["wsl", "--status"], timeout=10)
        info.wsl_available = bool(out) and "not installed" not in out.lower()
    elif system == "Linux":
        # A Linux host can run the bash-based tinyasr build directly.
        info.wsl_available = False
    return info


def check_requirements(model, system: SystemInfo | None = None) -> list[dict[str, str]]:
    """Return requirement checks as [{'level': 'error'|'warning', 'message': ...}].

    'error' entries block installation; 'warning' entries are suggestions.
    """
    system = system or detect()
    problems: list[dict[str, str]] = []
    errors: list[str] = []
    warnings: list[str] = []
    if system.is_windows and model.requires_wsl2:
        errors.append(
            "این مدل روی ویندوز به WSL2 نیاز دارد. در صفحه تنظیمات، WSL2 را فعال و نام توزیع (مثلاً Ubuntu) را وارد کنید."
        )
    if model.min_ram_mb and system.ram_total_mb and system.ram_total_mb < model.min_ram_mb:
        warnings.append(
            f"حافظه RAM کمتر از مقدار پیشنهادی است: پیشنهاد {model.min_ram_mb} مگابایت، موجود {system.ram_total_mb} مگابایت. "
            "مقدار Thread را کم کنید یا Device را روی CPU بگذارید؛ اجرای مدل ممکن است کند یا ناموفق باشد."
        )
    if model.supports_gpu and system.vram_mb and system.vram_mb < model.min_vram_mb and system.cuda_available:
        warnings.append(
            f"حافظه VRAM برای حالت GPU کم است (پیشنهاد {model.min_vram_mb} مگابایت، موجود {system.vram_mb} مگابایت). "
            "برنامه به‌صورت خودکار روی CPU اجرا می‌کند."
        )
    for message in errors:
        problems.append({"level": "error", "message": message})
    for message in warnings:
        problems.append({"level": "warning", "message": message})
    return problems
