"""Starts one isolated worker process per transcription and reports progress."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.core.logbus import get_logger
from app.core.registry import ModelSpec
from app.core.runtime_manager import RuntimeManager
from app.storage.paths import PROJECT_ROOT, is_windows
from app.storage.settings import get_settings

log = get_logger("runner")


class RunCancelled(Exception):
    pass


class RunError(Exception):
    pass


@dataclass
class RunCallbacks:
    progress: Callable[[float, str], None] = lambda value, msg: None
    log: Callable[[str], None] = lambda msg: None


@dataclass
class RunResult:
    model_id: str
    text: str
    raw_text: str
    device: str
    elapsed_sec: float
    meta: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Runner:
    """Runs adapters in separate processes. Only one heavy job runs at a time."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.runtime_manager = RuntimeManager()

    # ------------------------------------------------------------------ helpers
    def _interpreter(self, model: ModelSpec) -> str:
        from app.core.registry import load_registry

        runtime = load_registry().runtime(model.runtime)
        if runtime.rust:
            return sys.executable
        python = self.runtime_manager.env_python(model.runtime)
        if not python.exists():
            raise RunError(
                f"محیط اجرای «{model.runtime}» ساخته نشده است. در صفحه مدل‌ها روی «نصب» بزنید تا محیط اجرا و وابستگی‌ها نصب شوند."
            )
        return str(python)

    def effective_device(self, model: ModelSpec) -> str:
        """Resolve auto/cpu/gpu to 'cpu' or 'cuda' for this model."""
        requested = self.settings.device
        if not model.supports_gpu or requested == "cpu":
            return "cpu"
        if requested in ("gpu", "cuda"):
            return "cuda" if self._system().cuda_available else "cpu"
        # auto
        return "cuda" if self._system().cuda_available else "cpu"

    def _system(self):
        from app.hardware.detector import detect

        if not hasattr(self, "_sys_cache"):
            self._sys_cache = detect()
        return self._sys_cache

    def work_dir(self, model_id: str) -> Path:
        path = self.settings.outputs_dir / ".work" / f"{model_id}_{uuid.uuid4().hex[:8]}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            if is_windows():
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
            else:
                os.killpg(os.getpgid(proc.pid), 9)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # ------------------------------------------------------------------ main
    def run(
        self,
        model: ModelSpec,
        audio_path: str,
        params: dict[str, Any] | None = None,
        callbacks: RunCallbacks | None = None,
        cancel: threading.Event | None = None,
        timeout: int | None = None,
    ) -> RunResult:
        from app.core.registry import load_registry
        from app.audio.decode import decode_to_wav16k
        from app.audio.formats import is_supported

        callbacks = callbacks or RunCallbacks()
        cancel = cancel or threading.Event()
        audio_path = str(audio_path)
        if not Path(audio_path).exists():
            raise RunError(f"فایل صوت پیدا نشد: {audio_path}")
        if not is_supported(audio_path):
            raise RunError("قالب فایل پشتیبانی نمی‌شود. قالب‌های مجاز: WAV, MP3, FLAC, M4A, OGG, MP4, MKV")
        audio_info_dir = self.work_dir(model.id)
        tmp_wav = audio_info_dir / "input_16k.wav"
        result_path = audio_info_dir / "result.json"
        worker_work = audio_info_dir / "adapter"
        worker_work.mkdir(parents=True, exist_ok=True)
        try:
            callbacks.progress(0.02, "آماده‌سازی صوت (تبدیل به 16 kHz mono) ...")
            try:
                decode_to_wav16k(audio_path, str(tmp_wav))
            except RuntimeError as exc:
                raise RunError(str(exc)) from exc
            if cancel.is_set():
                raise RunCancelled()

            runtime = load_registry().runtime(model.runtime)
            interpreter = self._interpreter(model)
            device = self.effective_device(model)
            merged_params = model.default_params()
            merged_params.update(params or {})

            env = dict(os.environ)
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing_pp if existing_pp else "")
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            env["PATH"] = self._path_with_ffmpeg(env.get("PATH", ""))

            if runtime.rust and getattr(sys, "frozen", False):
                worker_cmd = [sys.executable, "--worker"]
            else:
                worker_cmd = [interpreter, "-m", "app.core.worker"]
            cmd = [
                *worker_cmd,
                "--model-id", model.id,
                "--model-dir", str(self.settings.models_dir / model.id),
                "--audio", str(tmp_wav),
                "--out", str(result_path),
                "--work-dir", str(worker_work),
                "--params", json.dumps(merged_params, ensure_ascii=False),
                "--device", device,
                "--threads", str(self.settings.threads),
                "--precision", self.settings.precision,
            ]
            if model.gated and self.settings.hf_token:
                env["HF_TOKEN"] = self.settings.hf_token
                env["HUGGING_FACE_HUB_TOKEN"] = self.settings.hf_token

            callbacks.progress(0.05, f"اجرای مدل «{model.name_fa}» در پردازش مستقل (دستگاه: {device}) ...")
            callbacks.log("$ " + " ".join(cmd[:6]) + " ...")
            popen_kwargs: dict[str, Any] = {}
            if is_windows():
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kwargs["start_new_session"] = True
            try:
                proc = subprocess.Popen(
                    cmd, cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", bufsize=1, **popen_kwargs,
                )
            except OSError as exc:
                raise RunError(f"اجرای پردازش مدل ممکن نشد: {exc}") from exc

            stderr_tail: list[str] = []

            def read_stderr() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    line = line.rstrip()
                    if not line:
                        continue
                    stderr_tail.append(line)
                    if len(stderr_tail) > 80:
                        stderr_tail.pop(0)
                    callbacks.log(line)

            t_err = threading.Thread(target=read_stderr, daemon=True)
            t_err.start()

            cancel_seen = False
            error_from_event = ""
            done_event = False
            assert proc.stdout is not None
            start_time = time.time()
            import select

            while True:
                if cancel.is_set() and not cancel_seen:
                    cancel_seen = True
                    self._kill(proc)
                    break
                if timeout and (time.time() - start_time) > timeout:
                    self._kill(proc)
                    raise RunError(f"اجرای مدل بیش از حد طول کشید (بیش از {timeout} ثانیه) و متوقف شد.")
                # Non-blocking readline with select on POSIX; on Windows use a reader thread.
                if is_windows():
                    line = proc.stdout.readline()
                    if not line and proc.poll() is not None:
                        break
                    if not line:
                        continue
                else:
                    ready, _, _ = select.select([proc.stdout], [], [], 0.25)
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    line = proc.stdout.readline()
                    if not line:
                        break
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    callbacks.log(line)
                    continue
                kind = event.get("event")
                if kind == "progress":
                    callbacks.progress(0.05 + 0.92 * float(event.get("value", 0.0)), str(event.get("message", "")))
                elif kind == "log":
                    callbacks.log(str(event.get("message", "")))
                elif kind == "error":
                    error_from_event = str(event.get("message", ""))
                elif kind == "done":
                    done_event = True
                    callbacks.progress(0.98, "پایان اجرای مدل؛ آماده‌سازی خروجی ...")

            if cancel_seen:
                self._kill(proc)
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
                raise RunCancelled()
            try:
                returncode = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._kill(proc)
                returncode = proc.wait(timeout=10)
            t_err.join(timeout=2)

            if returncode != 0 or not result_path.exists():
                message = error_from_event
                if not message:
                    tail = " | ".join(stderr_tail[-3:])
                    message = f"پردازش مدل با خطا پایان یافت (کد خروج {returncode}). {tail}"[-900:]
                raise RunError(message)
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RunError(f"خواندن نتیجه پردازش ممکن نشد: {exc}") from exc
            if not data.get("ok"):
                raise RunError(str(data.get("error") or "خطای نامشخص در اجرای مدل"))
            callbacks.progress(1.0, "تشخیص گفتار کامل شد.")
            return RunResult(
                model_id=model.id,
                text=str(data.get("text", "")),
                raw_text=str(data.get("raw_text", data.get("text", ""))),
                device=str(data.get("device", device)),
                elapsed_sec=float(data.get("elapsed_sec", 0.0)),
                meta=dict(data.get("meta", {})),
            )
        finally:
            shutil.rmtree(audio_info_dir, ignore_errors=True)

    def _path_with_ffmpeg(self, path: str) -> str:
        """Make the bundled tools/ffmpeg directory available to workers."""
        bundled = PROJECT_ROOT / "tools" / "ffmpeg"
        if bundled.exists() and str(bundled) not in path.split(os.pathsep):
            return str(bundled) + os.pathsep + path
        return path
