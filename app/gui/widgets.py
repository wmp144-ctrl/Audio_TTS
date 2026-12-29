"""Small reusable widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel

from app.audio.formats import SUPPORTED_EXTENSIONS


class DropZone(QLabel):
    """Drag & drop area for audio files."""

    fileDropped = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(84)
        self.setText("فایل صوتی را اینجا بکشید و رها کنید\nیا از دکمه «انتخاب فایل» استفاده کنید")
        self.setStyleSheet(
            "border: 2px dashed #9db4d6; border-radius: 10px; background: #eef4fd; color: #31507a; padding: 10px;"
        )
        self._default_text = self.text()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith(SUPPORTED_EXTENSIONS):
                    event.acceptProposedAction()
                    self.setStyleSheet(
                        "border: 2px dashed #1f6feb; border-radius: 10px; background: #dfeafc; color: #1b3f73; padding: 10px;"
                    )
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.setStyleSheet(
            "border: 2px dashed #9db4d6; border-radius: 10px; background: #eef4fd; color: #31507a; padding: 10px;"
        )
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if path.lower().endswith(SUPPORTED_EXTENSIONS):
                    self.fileDropped.emit(path)
                    event.acceptProposedAction()
                    break
        else:
            event.ignore()
        self.setStyleSheet(
            "border: 2px dashed #9db4d6; border-radius: 10px; background: #eef4fd; color: #31507a; padding: 10px;"
        )
