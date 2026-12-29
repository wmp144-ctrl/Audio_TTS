"""TinyASR adapters (Rust engine).

* ``TinyAsrAdapter``   - Persian-Lombalo: en-fa.tzf + silero_vad.onnx through the
  tinyasr engine built from https://github.com/dkaraush/tinyasr (pinned rev).
* ``TinyAsrLmAdapter`` - Shenava Rizeh v1.6 + Persian LM: the model's official
  patched engine (engine/tinyasr-lm-fusion-hotwords.patch, tbench_fz) with
  KenLM shallow fusion.

Both run out-of-process. On Windows the engines are built and executed inside
WSL2; on Linux they run directly.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

from app.adapters.base import AdapterError, BaseAdapter
from app.core.wsl import WslRunner, is_windows, to_wsl_path
from app.storage.paths import PROJECT_ROOT

TINYASR_CLI = "runtimes/build/tinyasr/tinyasr_cli"
TINYASR_LM_BIN = "runtimes/build/tinyasr_lm/tbench_fz"


def _binary_path(rel: str) -> Path:
    path = PROJECT_ROOT / rel
    if is_windows() and not path.exists():
        alt = path.with_name(path.name + ".exe")
        if alt.exists():
            return alt
    return path


def _ensure_executable(path: Path) -> None:
    if not is_windows() and path.exists():
        mode = path.stat().st_mode
        if not mode & stat.S_IXUSR:
            path.chmod(mode | stat.S_IXUSR)


class TinyAsrAdapter(BaseAdapter):
    name = "tinyasr"

    def _runner(self) -> WslRunner:
        from app.storage.settings import get_settings

        settings = get_settings()
        return WslRunner(settings.wsl_distro if settings.wsl_enabled else "")

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        model_file = self.require_file("en-fa.tzf")
        vad_file = self.require_file("silero_vad.onnx")
        beam = int(self.params.get("beam", 4) or 4)
        threads = max(1, self.ctx.threads)
        binary = _binary_path(TINYASR_CLI)
        use_wsl = is_windows() and self._runner().usable

        self.progress(0.2, "اجرای موتور TinyASR ...")
        if is_windows() and not use_wsl:
            if not binary.exists():
                raise AdapterError(
                    "موتور TinyASR ساخته نشده است. در صفحه مدل‌ها روی «نصب» بزنید یا WSL2 را در تنظیمات فعال کنید."
                )
        if not binary.exists() and not use_wsl:
            raise AdapterError("موتور TinyASR ساخته نشده است. لطفاً مدل را دوباره نصب کنید.")

        if use_wsl:
            runner = self._runner()
            args = [to_wsl_path(model_file), to_wsl_path(vad_file), to_wsl_path(audio_wav), str(beam), str(threads), "fa"]
            result = runner.run_binary(TINYASR_CLI, args)
            if result.returncode != 0:
                raise AdapterError(f"اجرای TinyASR ناموفق بود: {(result.stderr or result.stdout).strip()[-500:]}")
            lines = [ln.strip() for ln in (result.stdout or "").splitlines() if ln.strip()]
            return {"text": lines[-1] if lines else "", "meta": {"engine": "tinyasr", "runner": "wsl2", "beam": beam}}

        _ensure_executable(binary)
        cmd = [str(binary), model_file, vad_file, audio_wav, str(beam), str(threads), "fa"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        except (OSError, subprocess.SubprocessError) as exc:
            raise AdapterError(f"اجرای TinyASR ممکن نشد: {exc}") from exc
        if result.returncode != 0:
            raise AdapterError(f"اجرای TinyASR ناموفق بود: {(result.stderr or result.stdout).strip()[-500:]}")
        lines = [ln.strip() for ln in (result.stdout or "").splitlines() if ln.strip()]
        return {"text": lines[-1] if lines else "", "meta": {"engine": "tinyasr", "runner": "native", "beam": beam}}


class TinyAsrLmAdapter(BaseAdapter):
    """Rizeh v1.6 + KenLM shallow fusion via the model's official tbench_fz CLI."""

    name = "tinyasr_lm"

    LM_FILES = {
        "compact": "lm/shenava-fa-lit-3gram-43mb.bin",
        "wiki4": "lm/shenava-fa-wiki-4gram.bin",
        "lit66": "lm/shenava-fa-lit-3gram-66mb.bin",
    }

    def transcribe(self, audio_wav: str) -> dict[str, Any]:
        from app.storage.settings import get_settings

        settings = get_settings()
        model_file = self.require_file("shenava-rizeh-v1.6.tzf")
        vad_file = self.require_file("silero_vad.onnx")

        lm_choice = str(self.params.get("lm_file", "compact"))
        lm_rel = self.LM_FILES.get(lm_choice, self.LM_FILES["compact"])
        lm_path = self.model_dir / lm_rel
        if not lm_path.exists():
            raise AdapterError(
                f"فایل مدل زبانی پیدا نشد: {lm_rel}. آن را از مخزن رسمی Reza2kn/Shenava-Rizeh-v1.6 دانلود و در مسیر {self.model_dir / lm_rel} قرار دهید."
            )
        alpha = float(self.params.get("alpha", 2) or 2) * 0.1
        beta = float(self.params.get("beta", 15) or 15) * 0.1
        beam = int(self.params.get("beam", 16) or 16)
        workers = 1
        binary = _binary_path(TINYASR_LM_BIN)
        use_wsl = is_windows() and bool(settings.wsl_enabled and settings.wsl_distro)

        self.work_dir.mkdir(parents=True, exist_ok=True)
        list_tsv = self.work_dir / "list.tsv"
        out_tsv = self.work_dir / "out.tsv"
        out_tsv.unlink(missing_ok=True)
        wav_arg = to_wsl_path(audio_wav) if use_wsl else audio_wav
        list_tsv.write_text("utt\t" + wav_arg.replace("\t", " ").replace("\n", " ") + "\n", encoding="utf-8")

        self.progress(0.2, "اجرای موتور TinyASR پچ‌شده با KenLM (Shallow Fusion) ...")
        if use_wsl:
            runner = WslRunner(settings.wsl_distro)
            args = [
                to_wsl_path(model_file), to_wsl_path(vad_file),
                to_wsl_path(list_tsv), to_wsl_path(out_tsv),
                str(workers), str(beam), to_wsl_path(str(lm_path)),
                f"{alpha:.2f}", f"{beta:.2f}", "-", "0",
            ]
            result = runner.run_binary(TINYASR_LM_BIN, args)
        else:
            if not binary.exists():
                raise AdapterError(
                    "موتور TinyASR+KenLM ساخته نشده است. در صفحه مدل‌ها روی «نصب» بزنید. "
                    "در ویندوز به WSL2 نیاز است (تنظیمات → WSL2)."
                )
            _ensure_executable(binary)
            cmd = [
                str(binary), model_file, vad_file, str(list_tsv), str(out_tsv),
                str(workers), str(beam), str(lm_path), f"{alpha:.2f}", f"{beta:.2f}", "-", "0",
            ]
            env = dict(os.environ)
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
            except (OSError, subprocess.SubprocessError) as exc:
                raise AdapterError(f"اجرای TinyASR+KenLM ممکن نشد: {exc}") from exc
        if result.returncode != 0 or not out_tsv.exists():
            err = (result.stderr or result.stdout or "").strip()
            raise AdapterError(f"اجرای TinyASR+KenLM ناموفق بود (کد {result.returncode}): {err[-500:]}")
        text = ""
        for line in out_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
            if "\t" in line:
                text = line.split("\t", 1)[1].strip()
                break
        return {
            "text": text,
            "meta": {"engine": "tinyasr+kenlm", "lm": lm_rel, "alpha": alpha, "beta": beta, "beam": beam},
        }
