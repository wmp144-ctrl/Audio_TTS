"""Main window with sidebar navigation: Transcription, Models, Settings."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QMainWindow, QStackedWidget, QWidget

from app import __version__
from app.core.model_manager import ModelManager
from app.gui.models_page import ModelsPage
from app.gui.settings_page import SettingsPage
from app.gui.transcription_page import TranscriptionPage


class MainWindow(QMainWindow):
    def __init__(self, manager: ModelManager | None = None) -> None:
        super().__init__()
        self.manager = manager or ModelManager()
        self.setWindowTitle(f"Persian ASR — تشخیص گفتار فارسی آفلاین (نسخه {__version__})")
        self.resize(1180, 800)
        self.setMinimumSize(980, 680)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = QListWidget(objectName="sidebar")
        self.sidebar.addItems(["رونویسی گفتار", "مدل‌ها", "تنظیمات"])
        self.sidebar.setFixedWidth(190)
        self.sidebar.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        layout.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        self.page_transcription = TranscriptionPage(self.manager)
        self.page_models = ModelsPage(self.manager, on_changed=self._models_changed)
        self.page_settings = SettingsPage(self.manager, on_saved=self._settings_saved)
        self.stack.addWidget(self.page_transcription)
        self.stack.addWidget(self.page_models)
        self.stack.addWidget(self.page_settings)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.sidebar.currentRowChanged.connect(self._switch_page)
        self.sidebar.setCurrentRow(0)

        sysinfo = self.manager.runner._system()
        self.statusBar().showMessage(
            f"CPU: {sysinfo.cpu_name or 'نامشخص'} | RAM: {sysinfo.ram_total_mb / 1024:.1f} GB | "
            f"GPU: {sysinfo.primary_gpu.name if sysinfo.primary_gpu else 'ندارد'} | "
            f"دیسک آزاد: {sysinfo.disk_free_gb:.1f} GB"
        )

    def _switch_page(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        if row == 1:
            self.page_models.refresh()
        elif row == 0:
            self.page_transcription.reload_models()

    def _models_changed(self) -> None:
        self.page_transcription.reload_models()

    def _settings_saved(self) -> None:
        self.page_transcription.reload_models()
        self.page_models.refresh()

    def closeEvent(self, event) -> None:  # noqa: N802
        for row in self.page_models.rows.values():
            if row.task.running:
                row.task.cancel()
        if self.page_transcription._task.running:
            self.page_transcription._task.cancel()
        super().closeEvent(event)
