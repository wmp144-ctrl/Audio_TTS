"""Hugging Face file downloader with resume, progress, size check and cancellation."""

from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

CHUNK = 1024 * 1024


class DownloadError(Exception):
    pass


class DownloadCancelled(Exception):
    pass


def resolve_url(repo: str, revision: str, remote_path: str) -> str:
    quoted = urllib.parse.quote(remote_path)
    return f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision)}/{quoted}?download=true"


class Downloader:
    def __init__(self, token: str = "") -> None:
        self.token = token.strip()
        self._user_agent = "PersianASR-Desktop/1.0"

    def download_file(
        self,
        repo: str,
        revision: str,
        remote_path: str,
        dest: Path,
        expected_size: int,
        progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
        retries: int = 3,
    ) -> None:
        """Download one file to ``dest`` (resumable via ``.part``). Raises DownloadError."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and expected_size and dest.stat().st_size == expected_size:
            if progress:
                progress(expected_size, expected_size)
            return

        url = resolve_url(repo, revision, remote_path)
        part = dest.with_name(dest.name + ".part")
        last_error = ""
        for attempt in range(retries):
            try:
                self._download_once(url, part, expected_size, progress, cancel)
                break
            except DownloadCancelled:
                raise
            except DownloadError as exc:
                last_error = str(exc)
                if "401" in last_error or "403" in last_error or "404" in last_error:
                    raise
                time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = f"خطای شبکه: {exc}"
                time.sleep(1.5 * (attempt + 1))
        else:
            raise DownloadError(last_error or "دانلود ناموفق بود")

        actual = part.stat().st_size if part.exists() else 0
        if expected_size and actual != expected_size:
            raise DownloadError(
                f"اندازه فایل دانلودشده با اندازه رسمی یکی نیست ({remote_path}: دریافت {actual} بایت، انتظار {expected_size} بایت). فایل ناقص یا خراب است."
            )
        if actual == 0:
            raise DownloadError(f"فایل دانلودشده خالی است: {remote_path}")
        os.replace(part, dest)

    def _download_once(
        self,
        url: str,
        part: Path,
        expected_size: int,
        progress: Callable[[int, int], None] | None,
        cancel: threading.Event | None,
    ) -> None:
        existing = part.stat().st_size if part.exists() else 0
        if expected_size and existing > expected_size:
            part.unlink(missing_ok=True)
            existing = 0
        headers = {"User-Agent": self._user_agent}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise DownloadError(
                    "دسترسی به مخزن رد شد (HTTP {}). این مخزن ممکن است Gated باشد؛ در صفحه مدل در Hugging Face دسترسی را بپذیرید و توکن HF را در تنظیمات وارد کنید.".format(exc.code)
                ) from exc
            if exc.code == 404:
                raise DownloadError(f"فایل در مخزن پیدا نشد (HTTP 404): {url}") from exc
            raise DownloadError(f"خطای HTTP {exc.code} هنگام دانلود {url}") from exc
        with response:
            status = getattr(response, "status", 200)
            mode = "ab" if (existing and status == 206) else "wb"
            if mode == "wb":
                existing = 0
            total = expected_size
            content_range = response.headers.get("Content-Range")
            if content_range and "/" in content_range:
                try:
                    total = int(content_range.rsplit("/", 1)[1])
                except ValueError:
                    pass
            if total and progress:
                progress(existing, total)
            done = existing
            last_report = 0.0
            with open(part, mode) as fh:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise DownloadCancelled()
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if progress and (now - last_report > 0.15 or done == total):
                        last_report = now
                        progress(done, total or done)

    def download_all(
        self,
        repo: str,
        revision: str,
        files,
        model_dir: Path,
        progress: Callable[[int, int, str], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download a model's file list. ``progress(done_bytes, total_bytes, filename)``."""
        total = sum(f.size for f in files)
        done_before = 0
        for f in files:
            def on_file(done: int, _tot: int, name: str = f.local, base: int = done_before) -> None:
                if progress:
                    progress(min(base + done, total or base + done), total, name)

            self.download_file(repo, revision, f.remote, model_dir / f.local, f.size, on_file, cancel)
            done_before += f.size
        if progress:
            progress(total, total, "")
