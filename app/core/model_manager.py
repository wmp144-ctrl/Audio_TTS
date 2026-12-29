"""Model lifecycle: download, install runtime + dependencies, verify, trial run, remove."""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.core.downloader import DownloadCancelled, DownloadError, Downloader
from app.core.logbus import get_logger
from app.core.registry import ModelSpec, Registry, load_registry
from app.core.runner import RunCallbacks, Runner, RunCancelled, RunError
from app.core.runtime_manager import RuntimeError_, RuntimeManager
from app.hardware.detector import SystemInfo, check_requirements, detect
from app.storage.paths import is_windows, test_audio_path
from app.storage.settings import get_settings
from app.storage.state import (
    DOWNLOADING, ERROR, INSTALLING, NOT_INSTALLED, READY, UNSUPPORTED, StateStore,
)

log = get_logger("models")

ProgressCb = Callable[[float, str], None]


class InstallError(Exception):
    pass


@dataclass
class Verification:
    ok: bool
    problems: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)


class ModelManager:
    """All blocking operations; call them from a background thread in the GUI."""

    def __init__(self) -> None:
        self.registry: Registry = load_registry()
        self.settings = get_settings()
        self.state = StateStore()
        self.runtime = RuntimeManager()
        self.runner = Runner()
        self._progress_lock = threading.Lock()

    # ------------------------------------------------------------------ paths
    def model_dir(self, model_id: str) -> Path:
        return self.settings.models_dir / model_id

    def downloader(self) -> Downloader:
        return Downloader(self.settings.hf_token)

    # ------------------------------------------------------------------ checks
    def missing_files(self, model: ModelSpec) -> list[str]:
        missing: list[str] = []
        base = self.model_dir(model.id)
        for f in model.download_files:
            path = base / f.local
            if not path.exists():
                missing.append(f.local)
            elif f.size and path.stat().st_size != f.size:
                missing.append(f.local + " (اندازه نامعتبر)")
        return missing

    def is_downloaded(self, model: ModelSpec) -> bool:
        return not self.missing_files(model)

    def verify_files(self, model: ModelSpec) -> Verification:
        problems: list[str] = []
        missing = self.missing_files(model)
        if missing:
            problems.append("فایل‌های مدل کامل نیستند: " + "، ".join(missing[:5]))
        base = self.model_dir(model.id)
        for f in model.download_files:
            path = base / f.local
            if not path.exists():
                continue
            if f.local.endswith(".json"):
                try:
                    import json

                    json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    problems.append(f"فایل JSON خراب است: {f.local}")
            if f.local.endswith(".onnx") and path.stat().st_size < 1024:
                problems.append(f"فایل ONNX خراب است: {f.local}")
        return Verification(ok=not problems, problems=problems, missing_files=missing)

    def requirement_messages(self, model: ModelSpec, system: SystemInfo | None = None) -> list[dict[str, str]]:
        system = system or detect()
        messages = check_requirements(model, system)
        if model.gated and not self.settings.hf_token:
            messages.append({
                "level": "warning",
                "message": model.gated_note_fa or "این مخزن Gated است و برای دانلود به توکن Hugging Face نیاز دارد (تنظیمات → توکن Hugging Face).",
            })
        return messages

    def blockers(self, model: ModelSpec, system: SystemInfo | None = None) -> list[str]:
        system = system or detect()
        out = []
        for item in self.requirement_messages(model, system):
            if item["level"] == "error":
                out.append(item["message"])
        # Check disk for not-yet-downloaded files only.
        missing_bytes = sum(
            f.size for f in model.download_files
            if not (self.model_dir(model.id) / f.local).exists()
        )
        if missing_bytes and system.disk_free_gb and system.disk_free_gb < (missing_bytes / (1024 ** 3)) * 1.15:
            out.append(
                f"فضای آزاد دیسک برای دانلود کافی نیست: نیاز حدود {missing_bytes / (1024 ** 3):.1f} گیگابایت، موجود {system.disk_free_gb:.1f} گیگابایت."
            )
        if model.supports_cpu is False and not system.cuda_available:
            out.append("این مدل فقط روی GPU پشتیبانی می‌شود و روی این سیستم GPU سازگار وجود ندارد.")
        return out

    # ------------------------------------------------------------------ download
    def download(self, model_id: str, progress: ProgressCb | None = None, cancel: threading.Event | None = None) -> None:
        model = self.registry.get(model_id)
        say = progress or (lambda v, m: None)
        cancel = cancel or threading.Event()
        previous = self.state.get(model_id)
        if model.gated and not self.settings.hf_token:
            raise InstallError(model.gated_note_fa or "این مدل به توکن Hugging Face نیاز دارد.")
        self.state.set(model_id, status=DOWNLOADING, error="", progress=0.0, progress_message="شروع دانلود ...")
        say(0.0, "شروع دانلود ...")

        def on_progress(done: int, total: int, name: str) -> None:
            value = (done / total) if total else 0.0
            text = f"دانلود {name} — {done / (1024 * 1024):.0f} از {total / (1024 * 1024):.0f} مگابایت" if total else f"دانلود {name}"
            self.state.set(model_id, progress=round(value, 4), progress_message=text)
            say(value, text)

        try:
            self.downloader().download_all(
                model.repo, model.revision, model.download_files, self.model_dir(model_id),
                progress=on_progress, cancel=cancel,
            )
        except DownloadCancelled:
            self.state.set(model_id, status=previous.get("status", NOT_INSTALLED) if previous.get("status") == READY else NOT_INSTALLED,
                           error="دانلود توسط کاربر لغو شد.", progress=0.0, progress_message="")
            raise
        except DownloadError as exc:
            message = self._friendly_download_error(exc, model)
            self.state.set(model_id, status=ERROR, error=message, progress=0.0, progress_message="")
            raise InstallError(message) from exc
        except OSError as exc:
            message = f"خطای ذخیره‌سازی هنگام دانلود: {exc}"
            self.state.set(model_id, status=ERROR, error=message)
            raise InstallError(message) from exc
        self.state.set(model_id, downloaded=True, error="", progress=1.0, progress_message="دانلود کامل شد.")
        say(1.0, "دانلود کامل شد.")

    def _friendly_download_error(self, exc: Exception, model: ModelSpec) -> str:
        text = str(exc)
        if model.gated and ("401" in text or "403" in text or "توکن" in text or "دسترسی" in text):
            return model.gated_note_fa or text
        return f"دانلود مدل ناموفق بود: {text}"

    # ------------------------------------------------------------------ install
    def install(self, model_id: str, progress: ProgressCb | None = None, cancel: threading.Event | None = None) -> None:
        model = self.registry.get(model_id)
        say = progress or (lambda v, m: None)
        cancel = cancel or threading.Event()
        blockers = self.blockers(model)
        if blockers:
            message = " ".join(blockers)
            self.state.set(model_id, status=ERROR, error=message)
            raise InstallError(message)
        self.state.set(model_id, status=INSTALLING, error="", progress=0.0, progress_message="شروع نصب ...")

        def span(lo: float, hi: float) -> ProgressCb:
            return lambda value, message: say(lo + (hi - lo) * max(0.0, min(1.0, value)), message)

        try:
            # 1) weights -------------------------------------------------------
            if not self.is_downloaded(model):
                self.download(model_id, span(0.0, 0.60), cancel)
            else:
                say(0.60, "فایل‌های مدل از قبل دانلود شده‌اند.")
            if cancel.is_set():
                raise RunCancelled()
            self.state.set(model_id, status=INSTALLING, progress=0.60, progress_message="دانلود کامل شد؛ نصب محیط اجرا ...")

            # 2) runtime + dependencies ---------------------------------------
            self.runtime.ensure(model.runtime, progress=lambda msg: span(0.60, 0.80)(0.5, msg), model_dir=self.model_dir(model_id))
            if cancel.is_set():
                raise RunCancelled()
            self.state.set(model_id, status=INSTALLING, progress=0.80, progress_message="بررسی نصب ...")

            # 3) verify files + runtime imports -------------------------------
            verification = self.verify_files(model)
            if not verification.ok:
                raise InstallError(" ".join(verification.problems))
            if not self.registry.runtime(model.runtime).rust:
                ok, detail = self.runtime.verify(model.runtime)
                if not ok:
                    raise InstallError(detail)
            say(0.84, "بررسی نصب با موفقیت انجام شد؛ اجرای آزمایشی مدل ...")
            self.state.set(model_id, status=INSTALLING, progress=0.84, progress_message="اجرای آزمایشی مدل ...")

            # 4) trial run (required before Ready) -----------------------------
            result = self.run_trial(model, span(0.84, 1.0), cancel)
            self.state.set(
                model_id, status=READY, error="", progress=1.0, progress_message="آماده",
                downloaded=True, installed_at=time.time(), verified_at=time.time(),
                tested_device=result.device, test_text=result.text[:200], elapsed_sec=result.elapsed_sec,
            )
            say(1.0, "مدل با موفقیت نصب، آزمایش و آماده شد.")
        except RunCancelled:
            self.state.set(model_id, status=NOT_INSTALLED, error="عملیات توسط کاربر لغو شد.", progress=0.0, progress_message="")
            raise
        except (InstallError, RuntimeError_, RunError, DownloadError) as exc:
            message = str(exc)
            self.state.set(model_id, status=ERROR, error=message, progress=0.0, progress_message="")
            raise InstallError(message) from exc
        except Exception as exc:  # noqa: BLE001
            message = f"خطای غیرمنتظره هنگام نصب: {type(exc).__name__}: {exc}"
            log.exception("install failed for %s", model_id)
            self.state.set(model_id, status=ERROR, error=message, progress=0.0, progress_message="")
            raise InstallError(message) from exc

    def run_trial(self, model: ModelSpec, progress: ProgressCb | None = None, cancel: threading.Event | None = None):
        test_audio = test_audio_path()
        if not test_audio.exists():
            raise InstallError(
                "فایل صوتی آزمایشی (app/assets/test_fa.wav) پیدا نشد. بدون اجرای آزمایشی موفق، مدل Ready اعلام نمی‌شود."
            )
        try:
            result = self.runner.run(
                model, str(test_audio), params=model.default_params(),
                callbacks=RunCallbacks(progress=progress or (lambda v, m: None), log=lambda m: log.info("[%s] %s", model.id, m)),
                cancel=cancel,
            )
        except RunCancelled:
            raise
        except RunError as exc:
            raise InstallError(f"اجرای آزمایشی مدل ناموفق بود: {exc}") from exc
        if not result.text.strip():
            raise InstallError("مدل اجرا شد ولی در اجرای آزمایشی متنی تولید نکرد (خروجی خالی). مدل Ready اعلام نشد.")
        return result

    # ------------------------------------------------------------------ test
    def test(self, model_id: str, progress: ProgressCb | None = None, cancel: threading.Event | None = None):
        model = self.registry.get(model_id)
        say = progress or (lambda v, m: None)
        cancel = cancel or threading.Event()
        blockers = self.blockers(model)
        if blockers:
            message = " ".join(blockers)
            self.state.set(model_id, status=ERROR, error=message)
            raise InstallError(message)
        verification = self.verify_files(model)
        if not verification.ok:
            message = " ".join(verification.problems)
            self.state.set(model_id, status=ERROR, error=message)
            raise InstallError(message)
        previous = self.state.get(model_id)
        previous_status = previous.get("status", NOT_INSTALLED)
        self.state.set(model_id, status=INSTALLING, error="", progress=0.0, progress_message="اجرای آزمایشی مدل ...")
        try:
            result = self.run_trial(model, say, cancel)
        except RunCancelled:
            # A cancelled re-test must not throw away an earlier Ready state.
            self.state.set(model_id, status=previous_status if previous_status == READY else NOT_INSTALLED,
                           error="آزمون توسط کاربر لغو شد.", progress=1.0 if previous_status == READY else 0.0,
                           progress_message="آماده" if previous_status == READY else "")
            raise
        except InstallError as exc:
            self.state.set(model_id, status=ERROR, error=str(exc), progress=0.0, progress_message="")
            raise
        self.state.set(
            model_id, status=READY, error="", progress=1.0, progress_message="آماده",
            verified_at=time.time(), tested_device=result.device,
            test_text=result.text[:200], elapsed_sec=result.elapsed_sec,
        )
        say(1.0, "اجرای آزمایشی موفق بود؛ مدل Ready است.")
        return result

    # ------------------------------------------------------------------ remove
    def remove(self, model_id: str) -> None:
        model = self.registry.get(model_id)
        target = self.model_dir(model_id).resolve()
        models_root = self.settings.models_dir.resolve()
        if models_root not in target.parents:
            raise InstallError("مسیر مدل خارج از پوشه مدل‌ها است؛ حذف انجام نشد.")
        shutil.rmtree(target, ignore_errors=True)
        self.state.set(model_id, status=NOT_INSTALLED, downloaded=False, error="", progress=0.0, progress_message="", test_text="", verified_at=0)
