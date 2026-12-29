"""WSL2 helpers: run bash commands inside a WSL distro from Windows."""

from __future__ import annotations

import ntpath
import platform
import re
import subprocess
from pathlib import Path

from app.storage.paths import PROJECT_ROOT


def is_windows() -> bool:
    return platform.system() == "Windows"


def to_wsl_path(path: str | Path) -> str:
    """Convert a Windows path to its /mnt/<drive>/... form. Other paths pass through."""
    text = str(path)
    if not is_windows():
        return text.replace("\\", "/")
    text = text.replace("\\", "/")
    match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if match:
        return f"/mnt/{match.group(1).lower()}/{match.group(2)}"
    return text


def project_wsl_path() -> str:
    return to_wsl_path(PROJECT_ROOT)


def wsl_available() -> bool:
    if not is_windows():
        return True
    try:
        result = subprocess.run(["wsl", "--status"], capture_output=True, text=True, timeout=10)
        return result.returncode == 0 or "Default Version" in (result.stdout + result.stderr)
    except (OSError, subprocess.SubprocessError):
        return False


def quote_remote(command: str) -> str:
    # Command is passed as a single argument to `bash -lc`; single quotes are escaped.
    return "'" + command.replace("'", "'\"'\"'") + "'"


class WslRunner:
    """Runs bash scripts in a WSL2 distro (Windows) or directly via bash (Linux/macOS)."""

    def __init__(self, distro: str = "") -> None:
        self.distro = distro.strip()

    @property
    def usable(self) -> bool:
        if not is_windows():
            return True
        return bool(self.distro)

    def run_script(
        self,
        script_rel: str,
        args: list[str] | None = None,
        timeout: int | None = None,
        log: callable | None = None,
    ) -> subprocess.CompletedProcess:
        args = args or []
        if not is_windows():
            cmd = ["bash", str(PROJECT_ROOT / script_rel), *args]
            return subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=False, text=True, timeout=timeout)
        if not self.distro:
            raise RuntimeError("توزیع WSL2 تنظیم نشده است. در صفحه تنظیمات نام توزیع (مثلاً Ubuntu) را وارد کنید.")
        quoted_args = " ".join("'" + a.replace("'", "'\"'\"'") + "'" for a in [f"{project_wsl_path()}/{script_rel}", *args])
        inner = f"cd '{project_wsl_path()}' && bash {quoted_args}"
        cmd = ["wsl", "-d", self.distro, "--", "bash", "-lc", inner]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def run_binary(self, binary_rel: str, args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
        """Run a built binary (relative to project root) with arguments."""
        if not is_windows():
            cmd = [str(PROJECT_ROOT / binary_rel), *args]
            return subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=timeout)
        if not self.distro:
            raise RuntimeError("توزیع WSL2 تنظیم نشده است.")
        exe = f"{project_wsl_path()}/{binary_rel}"
        quoted = " ".join("'" + a.replace("'", "'\"'\"'") + "'" for a in [exe, *args])
        cmd = ["wsl", "-d", self.distro, "--", "bash", "-lc", quoted]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
