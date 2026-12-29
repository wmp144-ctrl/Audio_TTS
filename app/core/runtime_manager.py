"""Per-family runtime environments (Python virtualenvs or Rust TinyASR engines)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.core.logbus import get_logger
from app.core.registry import RuntimeSpec
from app.core.wsl import WslRunner, is_windows, project_wsl_path
from app.storage.paths import PROJECT_ROOT, environments_dir, runtime_build_dir, runtime_src_dir
from app.storage.settings import get_settings

log = get_logger("runtime")

TINYASR_CLI_BIN = "runtimes/build/tinyasr/tinyasr_cli"
TINYASR_LM_BIN = "runtimes/build/tinyasr_lm/tbench_fz"


class RuntimeError_(Exception):
    pass


@dataclass
class RuntimeStatus:
    runtime_id: str
    installed: bool
    detail: str
    kind: str  # python | tinyasr | tinyasr_lm


class RuntimeManager:
    def __init__(self) -> None:
        self.settings = get_settings()

    # ------------------------------------------------------------------ paths
    def env_dir(self, runtime_id: str) -> Path:
        return environments_dir() / runtime_id

    def env_python(self, runtime_id: str) -> Path:
        env = self.env_dir(runtime_id)
        if is_windows():
            return env / "Scripts" / "python.exe"
        return env / "bin" / "python"

    def _base_python(self) -> list[str]:
        """Interpreter used to create runtime virtualenvs.

        From source this is the running Python. In a packaged (PyInstaller)
        build sys.executable is the app exe, so find a system Python instead.
        """
        if not getattr(sys, "frozen", False):
            return [sys.executable]
        import shutil

        override = os.environ.get("PERSIAN_ASR_PYTHON", "").strip()
        if override and Path(override).exists():
            return [override]
        if is_windows():
            launcher = shutil.which("py")
            if launcher:
                try:
                    probe = subprocess.run(
                        [launcher, "-3", "-c", "import sys;print(sys.executable)"],
                        capture_output=True, text=True, timeout=30,
                    )
                    found = probe.stdout.strip()
                    if probe.returncode == 0 and found and Path(found).exists():
                        return [found]
                except (OSError, subprocess.SubprocessError):
                    pass
            for name in ("python", "python3"):
                found = shutil.which(name)
                if found:
                    return [found]
            raise RuntimeError_(
                "برای ساخت محیط اجرای مدل‌ها به Python 3.10 یا جدیدتر نیاز است. "
                "Python را از python.org نصب کنید (گزینه Add python.exe to PATH) و برنامه را دوباره باز کنید."
            )
        for name in ("python3", "python"):
            found = shutil.which(name)
            if found:
                return [found]
        raise RuntimeError_("Python 3.10+ برای ساخت محیط اجرای مدل‌ها پیدا نشد.")

    def build_dir(self) -> Path:
        return runtime_build_dir()

    def marker_path(self, runtime_id: str) -> Path:
        return self.env_dir(runtime_id) / ".runtime.json"

    def _requirements_hash(self, spec: RuntimeSpec) -> str:
        import hashlib

        path = PROJECT_ROOT / spec.requirements
        if not path.exists():
            return ""
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    # ------------------------------------------------------------------ status
    def status(self, runtime_id: str) -> RuntimeStatus:
        from app.core.registry import load_registry

        spec = load_registry().runtime(runtime_id)
        if spec.rust:
            if runtime_id == "tinyasr":
                binary = PROJECT_ROOT / TINYASR_CLI_BIN
                ok = binary.exists()
                return RuntimeStatus(runtime_id, ok, "TinyASR CLI ساخته شده است." if ok else "موتور TinyASR ساخته نشده است.", "tinyasr")
            binary = PROJECT_ROOT / TINYASR_LM_BIN
            ok = binary.exists()
            return RuntimeStatus(runtime_id, ok, "موتور TinyASR+KenLM ساخته شده است." if ok else "موتور TinyASR+KenLM ساخته نشده است.", "tinyasr_lm")
        python = self.env_python(runtime_id)
        marker = self.marker_path(runtime_id)
        if not python.exists() or not marker.exists():
            return RuntimeStatus(runtime_id, False, "محیط اجرا ساخته نشده است.", "python")
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if data.get("requirements_hash") != self._requirements_hash(spec):
            return RuntimeStatus(runtime_id, False, "وابستگی‌های محیط اجرا تغییر کرده‌اند؛ نصب مجدد لازم است.", "python")
        return RuntimeStatus(runtime_id, True, f"محیط اجرا آماده است: {self.env_dir(runtime_id)}", "python")

    def verify(self, runtime_id: str) -> tuple[bool, str]:
        """Import-check the runtime environment."""
        from app.core.registry import load_registry

        spec = load_registry().runtime(runtime_id)
        st = self.status(runtime_id)
        if spec.rust:
            return st.installed, st.detail
        if not st.installed:
            return False, st.detail
        code = "import importlib\n" + "\n".join(
            f"importlib.import_module('{mod}')" for mod in spec.imports
        ) + "\nprint('OK')"
        try:
            result = subprocess.run(
                [str(self.env_python(runtime_id)), "-c", code],
                capture_output=True, text=True, timeout=180,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"اجرای بررسی وابستگی‌ها ممکن نشد: {exc}"
        if result.returncode != 0 or "OK" not in result.stdout:
            err = (result.stderr or result.stdout).strip().splitlines()
            return False, "بررسی وابستگی‌ها ناموفق بود: " + (err[-1] if err else "خطای نامشخص")
        return True, "همه وابستگی‌های محیط اجرا قابل Import هستند."

    # ------------------------------------------------------------------ install
    def ensure(
        self,
        runtime_id: str,
        progress: Callable[[str], None] | None = None,
        model_dir: Path | None = None,
        force: bool = False,
    ) -> None:
        """Create the environment and install dependencies if needed."""
        from app.core.registry import load_registry

        spec = load_registry().runtime(runtime_id)
        say = progress or (lambda msg: None)

        if spec.rust:
            if runtime_id == "tinyasr":
                self._install_tinyasr(say, force)
            else:
                if model_dir is None:
                    raise RuntimeError_("برای ساخت موتور TinyASR+KenLM، پوشه مدل لازم است.")
                self._install_tinyasr_lm(say, model_dir, force)
            return

        st = self.status(runtime_id)
        if st.installed and not force:
            say(f"محیط اجرا «{runtime_id}» از قبل نصب است.")
            return
        env = self.env_dir(runtime_id)
        python = self.env_python(runtime_id)
        say(f"ساخت محیط مجازی برای «{spec.title_fa}» در {env} ...")
        env.parent.mkdir(parents=True, exist_ok=True)
        if not python.exists():
            self._run([*self._base_python(), "-m", "venv", str(env)], say, f"ساخت venv برای {runtime_id} ناموفق بود")
        req = PROJECT_ROOT / spec.requirements
        if not req.exists():
            raise RuntimeError_(f"فایل نیازمندی‌ها پیدا نشد: {req}")
        say("به‌روزرسانی pip ...")
        self._run([str(python), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"], say, "به‌روزرسانی pip ناموفق بود", check=False)
        say(f"نصب وابستگی‌ها از {spec.requirements} (ممکن است چند دقیقه طول بکشد) ...")
        self._run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req)], say, f"نصب وابستگی‌های «{runtime_id}» ناموفق بود")
        say("بررسی نصب وابستگی‌ها ...")
        ok, detail = self.verify(runtime_id)
        if not ok:
            # verify() requires marker; do the import check directly first
            code = "import importlib\n" + "\n".join(f"importlib.import_module('{m}')" for m in spec.imports) + "\nprint('OK')"
            res = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=300)
            if res.returncode != 0 or "OK" not in res.stdout:
                tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["خطای نامشخص"]
                raise RuntimeError_(f"وابستگی‌های محیط اجرا کامل نیستند: {tail[0]}")
        marker = self.marker_path(runtime_id)
        marker.write_text(json.dumps({
            "runtime": runtime_id,
            "requirements": spec.requirements,
            "requirements_hash": self._requirements_hash(spec),
            "installed_at": time.time(),
            "python": sys.version,
        }, indent=2), encoding="utf-8")
        say(f"محیط اجرا «{runtime_id}» آماده شد.")

    def _run(self, cmd: list[str], say: Callable[[str], None], error_prefix: str, check: bool = True, timeout: int = 3600) -> subprocess.CompletedProcess:
        say("$ " + " ".join(str(c) for c in cmd))
        env = dict(os.environ)
        env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        except OSError as exc:
            raise RuntimeError_(f"{error_prefix}: {exc}") from exc
        lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                lines.append(line)
                if len(lines) > 400:
                    lines.pop(0)
        code = proc.wait(timeout=timeout)
        if code != 0 and check:
            tail = " | ".join(lines[-4:])
            raise RuntimeError_(f"{error_prefix} (کد خروج {code}): {tail[-600:]}")
        return subprocess.CompletedProcess(cmd, code, "\n".join(lines), "")

    # ------------------------------------------------------------------ tinyasr
    def _wsl(self) -> WslRunner:
        return WslRunner(self.settings.wsl_distro if self.settings.wsl_enabled else "")

    def _install_tinyasr(self, say: Callable[[str], None], force: bool) -> None:
        binary = PROJECT_ROOT / TINYASR_CLI_BIN
        if binary.exists() and not force:
            say("موتور TinyASR از قبل ساخته شده است.")
            return
        runner = self._wsl()
        if is_windows():
            if not runner.usable:
                raise RuntimeError_(
                    "ساخت موتور TinyASR روی ویندوز به WSL2 نیاز دارد. WSL2 را نصب کنید، یک توزیع (مثلاً Ubuntu) بسازید و در تنظیمات نام آن را وارد کنید. "
                    "همچنین می‌توانید Rust (MSVC) و Git را نصب کنید و scripts/build_tinyasr_cli.sh را در Git Bash اجرا کنید."
                )
        say("ساخت موتور TinyASR (Rust) ... این مرحله ممکن است چند دقیقه طول بکشد.")
        result = runner.run_script("scripts/build_tinyasr_cli.sh", log=say)
        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0 or not binary.exists():
            tail = "\n".join(out.strip().splitlines()[-6:])
            raise RuntimeError_(f"ساخت TinyASR ناموفق بود (کد {result.returncode}): {tail[-700:]}")
        say("موتور TinyASR با موفقیت ساخته شد.")

    def _install_tinyasr_lm(self, say: Callable[[str], None], model_dir: Path, force: bool) -> None:
        binary = PROJECT_ROOT / TINYASR_LM_BIN
        if binary.exists() and not force:
            say("موتور TinyASR+KenLM از قبل ساخته شده است.")
            return
        runner = self._wsl()
        if is_windows() and not runner.usable:
            raise RuntimeError_(
                "این مدل (Rizeh + LM) روی ویندوز برای ساخت KenLM و پچ TinyASR به WSL2 نیاز دارد. "
                "در ویندوز دستور «wsl --install -d Ubuntu» را اجرا کنید، سپس در صفحه تنظیمات گزینه WSL2 را فعال و نام توزیع Ubuntu را وارد کنید."
            )
        say("ساخت موتور TinyASR پچ‌شده + KenLM ... این مرحله ممکن است چند دقیقه طول بکشد.")
        result = runner.run_script("scripts/build_tinyasr_lm.sh", args=[to_wsl_path_safe(model_dir)], log=say)
        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0 or not binary.exists():
            tail = "\n".join(out.strip().splitlines()[-8:])
            raise RuntimeError_(f"ساخت TinyASR+KenLM ناموفق بود (کد {result.returncode}): {tail[-800:]}")
        say("موتور TinyASR+KenLM با موفقیت ساخته شد.")


def to_wsl_path_safe(path: Path) -> str:
    from app.core.wsl import to_wsl_path

    return to_wsl_path(path)
