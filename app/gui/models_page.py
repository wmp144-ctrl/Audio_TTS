"""Models page: list of the 18 models with install / test / remove actions."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from app.core.model_manager import ModelManager
from app.core.registry import ModelSpec
from app.gui.theme import TaskRunner, status_badge_style
from app.storage.state import DOWNLOADING, ERROR, INSTALLING, NOT_INSTALLED, READY


@dataclass
class _Row:
    model: ModelSpec
    frame: QFrame
    lbl_name: QLabel
    lbl_desc: QLabel
    lbl_meta: QLabel
    lbl_status: QLabel
    lbl_note: QLabel
    progress: QProgressBar
    btn_download: QPushButton
    btn_install: QPushButton
    btn_test: QPushButton
    btn_remove: QPushButton
    btn_source: QPushButton
    task: TaskRunner
    busy: str = ""  # "", "download", "install", "test"


class ModelsPage(QWidget):
    def __init__(self, manager: ModelManager, on_changed=None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.manager = manager
        self.on_changed = on_changed
        self.rows: dict[str, _Row] = {}
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        header.addWidget(QLabel("مدل‌ها (۱۸ مدل)", objectName="pageTitle"), 1)
        btn_refresh = QPushButton("به‌روزرسانی وضعیت")
        btn_refresh.clicked.connect(self.refresh)
        header.addWidget(btn_refresh)
        root.addLayout(header)

        note = QLabel(
            "وضعیت هر مدل فقط پس از دانلود کامل، نصب محیط اجرا، بررسی فایل‌ها و اجرای آزمایشی موفق روی فایل صوتی نمونه «Ready» می‌شود. "
            "دانلود و اجرا در پردازش‌های جدا انجام می‌شوند.",
            objectName="muted",
        )
        note.setWordWrap(True)
        root.addWidget(note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        container = QWidget()
        container.setObjectName("page")
        self.list_layout = QVBoxLayout(container)
        self.list_layout.setContentsMargins(0, 0, 6, 0)
        self.list_layout.setSpacing(10)
        self.list_layout.addStretch(1)
        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        for model in self.manager.registry.models():
            row = self._build_row(model)
            self.rows[model.id] = row
            self.list_layout.insertWidget(self.list_layout.count() - 1, row.frame)

    def _build_row(self, model: ModelSpec) -> _Row:
        frame = QFrame(objectName="card")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)

        top = QHBoxLayout()
        lbl_name = QLabel(f"{model.order}. {model.name_fa}  <span style='color:#6b7684; font-weight:normal;'>({model.name})</span>")
        lbl_name.setTextFormat(Qt.TextFormat.RichText)
        lbl_name.setStyleSheet("font-size: 12pt; font-weight: bold;")
        top.addWidget(lbl_name, 1)
        lbl_status = QLabel("")
        top.addWidget(lbl_status)
        lay.addLayout(top)

        lbl_desc = QLabel(model.description_fa, objectName="muted")
        lbl_desc.setWordWrap(True)
        lay.addWidget(lbl_desc)

        runtime_title = self.manager.registry.runtime(model.runtime).title_fa
        lbl_meta = QLabel(
            f"حجم دانلود: {model.size_mb} مگابایت | Runtime: {runtime_title} | "
            f"منبع: {model.repo} | مجوز: {model.license or 'نامشخص'}"
        )
        lbl_meta.setWordWrap(True)
        lbl_meta.setStyleSheet("color:#3d4a5c;")
        lay.addWidget(lbl_meta)

        lbl_note = QLabel("")
        lbl_note.setWordWrap(True)
        lbl_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(lbl_note)

        progress = QProgressBar()
        progress.setRange(0, 1000)
        progress.setVisible(False)
        lay.addWidget(progress)

        btns = QHBoxLayout()
        btn_download = QPushButton("دانلود مدل")
        btn_install = QPushButton("نصب و آماده‌سازی", objectName="primary")
        btn_test = QPushButton("تست اجرا")
        btn_remove = QPushButton("حذف مدل", objectName="danger")
        btn_source = QPushButton("صفحه رسمی مدل")
        btns.addWidget(btn_download)
        btns.addWidget(btn_install)
        btns.addWidget(btn_test)
        btns.addWidget(btn_remove)
        btns.addWidget(btn_source)
        btns.addStretch(1)
        lay.addLayout(btns)

        task = TaskRunner(self)
        row = _Row(
            model=model, frame=frame, lbl_name=lbl_name, lbl_desc=lbl_desc, lbl_meta=lbl_meta,
            lbl_status=lbl_status, lbl_note=lbl_note, progress=progress,
            btn_download=btn_download, btn_install=btn_install, btn_test=btn_test,
            btn_remove=btn_remove, btn_source=btn_source, task=task,
        )
        btn_download.clicked.connect(lambda: self._start_operation(model.id, "download"))
        btn_install.clicked.connect(lambda: self._start_operation(model.id, "install"))
        btn_test.clicked.connect(lambda: self._start_operation(model.id, "test"))
        btn_remove.clicked.connect(lambda: self._remove(model.id))
        btn_source.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(model.source_url)))
        task.progress.connect(lambda v, m, mid=model.id: self._on_progress(mid, v, m))
        task.finished.connect(lambda res, mid=model.id: self._on_finished(mid, res))
        task.failed.connect(lambda msg, mid=model.id: self._on_failed(mid, msg))
        task.cancelled.connect(lambda mid=model.id: self._on_cancelled(mid))
        return row

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        system = self.manager.runner._system()
        for mid, row in self.rows.items():
            model = row.model
            state = self.manager.state.get(mid)
            status = state.get("status", NOT_INSTALLED)
            downloaded = self.manager.is_downloaded(model)
            row.lbl_status.setText(status)
            row.lbl_status.setStyleSheet(status_badge_style(status))
            row.lbl_note.setText("")
            if row.busy:
                continue
            if status == ERROR and state.get("error"):
                row.lbl_note.setStyleSheet("color:#b02a37;")
                row.lbl_note.setText("خطا: " + state["error"])
            elif status == READY and state.get("verified_at"):
                import time as _t

                when = _t.strftime("%Y-%m-%d %H:%M", _t.localtime(state.get("verified_at", 0)))
                row.lbl_note.setStyleSheet("color:#0f5132;")
                row.lbl_note.setText(
                    f"آماده — آخرین آزمون موفق: {when} | دستگاه آزمون: {state.get('tested_device', '-')} | "
                    f"متن آزمایشی: {state.get('test_text', '')[:60]}"
                )
            elif downloaded:
                row.lbl_note.setStyleSheet("color:#664d03;")
                row.lbl_note.setText("فایل‌های مدل دانلود شده‌اند؛ برای Ready شدن، «نصب و آماده‌سازی» یا «تست اجرا» را اجرا کنید.")
            elif model.gated and not self.manager.settings.hf_token:
                row.lbl_note.setStyleSheet("color:#664d03;")
                row.lbl_note.setText(model.gated_note_fa)
            warnings = [m["message"] for m in self.manager.requirement_messages(model, system) if m["level"] == "warning"]
            if warnings and status not in (ERROR,):
                row.lbl_note.setStyleSheet("color:#664d03;")
                row.lbl_note.setText((row.lbl_note.text() + "\n" if row.lbl_note.text() else "") + " ".join(warnings))

            row.btn_download.setEnabled(not row.busy and not downloaded)
            row.btn_install.setEnabled(not row.busy)
            row.btn_test.setEnabled(not row.busy and downloaded)
            row.btn_remove.setEnabled(not row.busy and self.manager.model_dir(mid).exists())
            row.btn_download.setText("دانلود مدل" if not downloaded else "دانلود شده ✓")

    # ------------------------------------------------------------------ operations
    def _start_operation(self, model_id: str, kind: str) -> None:
        row = self.rows[model_id]
        if row.busy:
            return
        for other in self.rows.values():
            if other.task.running:
                QMessageBox.information(self, "عملیات در حال اجرا", "یک عملیات دیگر در حال اجراست. ابتدا آن را تمام یا لغو کنید.")
                return
        row.busy = kind
        row.progress.setVisible(True)
        row.progress.setValue(0)
        labels = {"download": "در حال دانلود ...", "install": "در حال نصب و آماده‌سازی ...", "test": "در حال اجرای آزمایشی ..."}
        row.lbl_note.setStyleSheet("color:#084298;")
        row.lbl_note.setText(labels[kind])
        self._set_buttons(row, running=True, kind=kind)

        if kind == "download":
            fn = lambda progress, cancel: self.manager.download(model_id, progress, cancel)
        elif kind == "install":
            fn = lambda progress, cancel: self.manager.install(model_id, progress, cancel)
        else:
            fn = lambda progress, cancel: self.manager.test(model_id, progress, cancel)
        row.task.start(fn)

    def _set_buttons(self, row: _Row, running: bool, kind: str = "") -> None:
        for b in (row.btn_download, row.btn_install, row.btn_test, row.btn_remove):
            b.setEnabled(not running)
        if running:
            row.btn_cancel = getattr(row, "btn_cancel", None)
            if row.btn_cancel is None:
                row.btn_cancel = QPushButton("لغو")
                row.btn_cancel.clicked.connect(lambda mid=row.model.id: self.rows[mid].task.cancel())
                row.btn_test.parentWidget().layout().itemAt(row.btn_test.parentWidget().layout().count() - 1).layout().insertWidget(0, row.btn_cancel)
            row.btn_cancel.setVisible(True)

    @Slot(float, str)
    def _on_progress(self, model_id: str, value: float, message: str) -> None:
        row = self.rows[model_id]
        row.progress.setVisible(True)
        row.progress.setValue(int(value * 1000))
        if message:
            row.lbl_note.setStyleSheet("color:#084298;")
            row.lbl_note.setText(message)

    def _finish_row(self, model_id: str) -> None:
        row = self.rows[model_id]
        row.busy = ""
        cancel_btn = getattr(row, "btn_cancel", None)
        if cancel_btn is not None:
            cancel_btn.setVisible(False)
        row.progress.setVisible(False)
        self.refresh()
        if self.on_changed:
            self.on_changed()

    @Slot(object)
    def _on_finished(self, model_id: str, _result) -> None:
        self._finish_row(model_id)

    @Slot(str)
    def _on_failed(self, model_id: str, message: str) -> None:
        self._finish_row(model_id)
        row = self.rows[model_id]
        row.lbl_note.setStyleSheet("color:#b02a37;")
        row.lbl_note.setText("خطا: " + message)
        self.manager.state.set(model_id, status=ERROR, error=message)
        QMessageBox.critical(self, "خطا", f"عملیات مدل «{row.model.name_fa}» ناموفق بود:\n\n{message}")

    @Slot()
    def _on_cancelled(self, model_id: str) -> None:
        self._finish_row(model_id)
        row = self.rows[model_id]
        row.lbl_note.setStyleSheet("color:#664d03;")
        row.lbl_note.setText("عملیات توسط کاربر لغو شد.")

    def _remove(self, model_id: str) -> None:
        row = self.rows[model_id]
        answer = QMessageBox.question(
            self, "حذف مدل",
            f"فایل‌های مدل «{row.model.name_fa}» از دیسک حذف شوند؟\n(محیط اجرا و مدل‌های دیگر حذف نمی‌شوند.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            if row.task.running:
                row.task.cancel()
            self.manager.remove(model_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "خطا", str(exc))
        self.refresh()
        if self.on_changed:
            self.on_changed()
