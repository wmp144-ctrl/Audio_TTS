"""Shared GUI helpers: task runner (background thread + Qt signals) and styling."""

from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from app.core.logbus import get_logger

log = get_logger("gui")


class TaskRunner(QObject):
    """Runs a blocking function in a Python thread and reports via Qt signals.

    ``fn`` is called as ``fn(progress_cb, cancel_event)``.
    """

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, fn) -> None:
        if self.running:
            raise RuntimeError("عملیات قبلی هنوز تمام نشده است.")
        self.cancel_event = threading.Event()

        def progress_cb(value: float, message: str = "") -> None:
            self.progress.emit(float(value), str(message))

        def work() -> None:
            try:
                result = fn(progress_cb, self.cancel_event)
            except Exception as exc:  # noqa: BLE001
                name = type(exc).__name__
                if "Cancelled" in name or "RunCancelled" in name or "DownloadCancelled" in name:
                    self.cancelled.emit()
                    return
                log.error("task failed: %s\n%s", exc, traceback.format_exc())
                self.failed.emit(str(exc))
                return
            self.finished.emit(result)

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self.cancel_event.set()


STATUS_COLORS = {
    "Not Installed": ("#e9ecef", "#495057"),
    "Downloading": ("#cfe2ff", "#084298"),
    "Installing": ("#fff3cd", "#664d03"),
    "Ready": ("#d1e7dd", "#0f5132"),
    "Error": ("#f8d7da", "#842029"),
    "Unsupported on Current System": ("#e2e3e5", "#41464b"),
}


APP_STYLE = """
QWidget { font-size: 10.5pt; }
QMainWindow, QWidget#page { background: #f6f7fb; }
QLabel#pageTitle { font-size: 17pt; font-weight: bold; color: #1b2430; }
QLabel#muted { color: #5c6773; }
QLabel#errorLabel { color: #b02a37; }
QLabel#successLabel { color: #0f5132; }
QFrame#card { background: #ffffff; border: 1px solid #dfe3ea; border-radius: 10px; }
QPushButton { background: #ffffff; border: 1px solid #c9d0da; border-radius: 7px; padding: 6px 14px; }
QPushButton:hover { background: #eef2f8; }
QPushButton:disabled { color: #9aa3ad; background: #f1f3f6; }
QPushButton#primary { background: #1f6feb; color: white; border: 1px solid #1f6feb; font-weight: bold; }
QPushButton#primary:hover { background: #1a5fd0; }
QPushButton#primary:disabled { background: #9dbcf0; border-color: #9dbcf0; }
QPushButton#danger { color: #b02a37; }
QListWidget#sidebar { background: #1b2430; border: none; color: #dbe3ee; font-size: 11.5pt; }
QListWidget#sidebar::item { padding: 14px 18px; }
QListWidget#sidebar::item:selected { background: #2f6fde; color: white; }
QPlainTextEdit, QLineEdit, QComboBox, QSpinBox { background: #ffffff; border: 1px solid #c9d0da; border-radius: 6px; padding: 5px 8px; }
QPlainTextEdit#output { font-size: 12pt; }
QProgressBar { border: 1px solid #c9d0da; border-radius: 6px; background: #ffffff; text-align: center; height: 20px; }
QProgressBar::chunk { background: #2f6fde; border-radius: 5px; }
"""


def apply_app_style(app: QApplication) -> None:
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    font = QFont("Segoe UI")
    font.setPointSize(10)
    for family in ("Vazirmatn", "Segoe UI", "Tahoma", "DejaVu Sans"):
        font.setFamily(family)
        if QFont(family).exactMatch():
            break
    app.setFont(font)
    app.setStyleSheet(APP_STYLE)


def status_badge_style(status: str) -> str:
    bg, fg = STATUS_COLORS.get(status, ("#e9ecef", "#495057"))
    return f"background:{bg}; color:{fg}; border-radius: 6px; padding: 3px 10px; font-weight: bold;"
