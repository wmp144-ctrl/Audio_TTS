"""Settings page: model storage, CPU/GPU, threads, precision, WSL2, memory, HF token."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from app.core.model_manager import ModelManager
from app.gui.theme import TaskRunner, status_badge_style
from app.hardware.detector import detect
from app.storage.settings import get_settings


class SettingsPage(QWidget):
    def __init__(self, manager: ModelManager, on_saved=None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.manager = manager
        self.settings = get_settings()
        self.on_saved = on_saved
        self._task = TaskRunner(self)
        self._task.finished.connect(self._runtime_done)
        self._task.failed.connect(self._runtime_failed)
        self._task.progress.connect(lambda v, m: self.lbl_runtime.setText(m))
        self._build_ui()
        self.load_values()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
        root.addWidget(QLabel("تنظیمات", objectName="pageTitle"))

        card = QFrame(objectName="card")
        form = QFormLayout(card)
        form.setContentsMargins(16, 14, 16, 14)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setSpacing(10)

        # models dir
        row = QHBoxLayout()
        self.edit_models = QLineEdit()
        btn_browse = QPushButton("انتخاب پوشه ...")
        btn_browse.clicked.connect(self._browse_models)
        row.addWidget(self.edit_models, 1)
        row.addWidget(btn_browse)
        wrap = QWidget()
        wrap.setLayout(row)
        form.addRow("محل ذخیره مدل‌ها:", wrap)

        row2 = QHBoxLayout()
        self.edit_outputs = QLineEdit()
        btn_browse2 = QPushButton("انتخاب پوشه ...")
        btn_browse2.clicked.connect(self._browse_outputs)
        row2.addWidget(self.edit_outputs, 1)
        row2.addWidget(btn_browse2)
        wrap2 = QWidget()
        wrap2.setLayout(row2)
        form.addRow("محل ذخیره خروجی TXT:", wrap2)

        self.combo_device = QComboBox()
        self.combo_device.addItem("خودکار (اگر GPU دارای CUDA باشد GPU، وگرنه CPU)", "auto")
        self.combo_device.addItem("فقط CPU", "cpu")
        self.combo_device.addItem("GPU (CUDA) در صورت پشتیبانی مدل", "gpu")
        form.addRow("دستگاه اجرا:", self.combo_device)

        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(1, max(1, os.cpu_count() or 8))
        form.addRow("تعداد Thread:", self.spin_threads)

        self.combo_precision = QComboBox()
        self.combo_precision.addItem("خودکار (بهترین Precision پشتیبانی‌شده هر مدل)", "auto")
        self.combo_precision.addItem("Float16 (GPU)", "float16")
        self.combo_precision.addItem("Int8 (کمترین حافظه روی CPU)", "int8")
        self.combo_precision.addItem("Float32 (دقیق‌ترین روی CPU)", "float32")
        form.addRow("Precision:", self.combo_precision)

        self.chk_wsl = QCheckBox("استفاده از WSL2 برای موتورهای TinyASR (ریزه + LM و لومبالو)")
        form.addRow("WSL2:", self.chk_wsl)
        self.edit_distro = QLineEdit()
        self.edit_distro.setPlaceholderText("نام توزیع WSL2، مثلاً Ubuntu")
        form.addRow("نام توزیع WSL2:", self.edit_distro)

        self.spin_ram = QSpinBox()
        self.spin_ram.setRange(0, 512 * 1024)
        self.spin_ram.setSingleStep(512)
        self.spin_ram.setSuffix(" مگابایت")
        self.spin_ram.setSpecialValueText("بدون محدودیت")
        form.addRow("سقف حافظه اختصاصی مدل‌ها:", self.spin_ram)

        self.edit_token = QLineEdit()
        self.edit_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_token.setPlaceholderText("برای مدل Gated مثل C1Tech (اختیاری) — در فایل تنظیمات محلی ذخیره می‌شود")
        form.addRow("توکن Hugging Face:", self.edit_token)

        self.chk_norm = QCheckBox("نمایش نرمال‌سازی حروف فارسی در صفحه رونویسی (متن خام حفظ می‌شود)")
        form.addRow("متن:", self.chk_norm)

        btns = QHBoxLayout()
        btn_save = QPushButton("ذخیره تنظیمات", objectName="primary")
        btn_save.clicked.connect(self.save_values)
        btn_detect = QPushButton("به‌روزرسانی اطلاعات سیستم")
        btn_detect.clicked.connect(self.refresh_system)
        btns.addWidget(btn_save)
        btns.addWidget(btn_detect)
        btns.addStretch(1)
        form.addRow("", self._wrap(btns))
        root.addWidget(card)

        # system info
        sys_card = QFrame(objectName="card")
        slay = QVBoxLayout(sys_card)
        slay.setContentsMargins(16, 12, 16, 12)
        slay.addWidget(QLabel("مشخصات سیستم", objectName="muted"))
        self.sys_info = QPlainTextEdit()
        self.sys_info.setReadOnly(True)
        self.sys_info.setMinimumHeight(170)
        self.sys_info.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        slay.addWidget(self.sys_info)
        root.addWidget(sys_card, 1)

        # runtime status
        rt_card = QFrame(objectName="card")
        rlay = QVBoxLayout(rt_card)
        rlay.setContentsMargins(16, 12, 16, 12)
        top = QHBoxLayout()
        top.addWidget(QLabel("محیط‌های اجرا (Runtime):"), 1)
        self.btn_install_rt = QPushButton("نصب/بررسی محیط اجرای انتخاب‌شده")
        self.btn_install_rt.clicked.connect(self._install_selected_runtime)
        top.addWidget(self.btn_install_rt)
        rlay.addLayout(top)
        self.combo_runtime = QComboBox()
        self.combo_runtime.currentIndexChanged.connect(self._show_runtime_status)
        rlay.addWidget(self.combo_runtime)
        self.lbl_runtime = QLabel("", objectName="muted")
        self.lbl_runtime.setWordWrap(True)
        rlay.addWidget(self.lbl_runtime)
        root.addWidget(rt_card)

    @staticmethod
    def _wrap(layout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        return w

    # ------------------------------------------------------------------ load/save
    def load_values(self) -> None:
        s = self.settings
        self.edit_models.setText(str(s.get("models_dir")))
        self.edit_outputs.setText(str(s.get("outputs_dir")))
        idx = self.combo_device.findData(s.get("device"))
        self.combo_device.setCurrentIndex(max(0, idx))
        self.spin_threads.setValue(s.threads)
        idx = self.combo_precision.findData(s.get("precision"))
        self.combo_precision.setCurrentIndex(max(0, idx))
        self.chk_wsl.setChecked(bool(s.get("wsl_enabled")))
        self.edit_distro.setText(str(s.get("wsl_distro") or ""))
        self.spin_ram.setValue(int(s.get("max_ram_mb") or 0))
        self.edit_token.setText(str(s.get("hf_token") or ""))
        self.chk_norm.setChecked(bool(s.get("normalize_text")))
        self.refresh_system()
        self.refresh_runtimes()

    def save_values(self) -> None:
        models_dir = self.edit_models.text().strip()
        outputs_dir = self.edit_outputs.text().strip()
        if not models_dir:
            QMessageBox.warning(self, "تنظیمات", "محل ذخیره مدل‌ها نمی‌تواند خالی باشد.")
            return
        from pathlib import Path

        try:
            Path(models_dir).mkdir(parents=True, exist_ok=True)
            Path(outputs_dir or models_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "تنظیمات", f"ساخت پوشه ممکن نشد: {exc}")
            return
        self.settings.update({
            "models_dir": models_dir,
            "outputs_dir": outputs_dir or models_dir,
            "device": self.combo_device.currentData(),
            "threads": int(self.spin_threads.value()),
            "precision": self.combo_precision.currentData(),
            "wsl_enabled": self.chk_wsl.isChecked(),
            "wsl_distro": self.edit_distro.text().strip(),
            "max_ram_mb": int(self.spin_ram.value()),
            "hf_token": self.edit_token.text().strip(),
            "normalize_text": self.chk_norm.isChecked(),
        })
        QMessageBox.information(self, "تنظیمات", "تنظیمات ذخیره شد.")
        self.refresh_runtimes()
        if self.on_saved:
            self.on_saved()

    def _browse_models(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "انتخاب پوشه مدل‌ها", self.edit_models.text() or str(self.settings.models_dir))
        if path:
            self.edit_models.setText(path)

    def _browse_outputs(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "انتخاب پوشه خروجی", self.edit_outputs.text() or str(self.settings.outputs_dir))
        if path:
            self.edit_outputs.setText(path)

    # ------------------------------------------------------------------ system
    def refresh_system(self) -> None:
        info = detect()
        self.manager.runner._sys_cache = info
        self.sys_info.setPlainText(info.summary_fa())

    # ------------------------------------------------------------------ runtimes
    def refresh_runtimes(self) -> None:
        current = self.combo_runtime.currentData()
        self.combo_runtime.clear()
        rt = self.manager.runtime
        for spec in self.manager.registry.runtimes():
            st = rt.status(spec.id)
            self.combo_runtime.addItem(f"{spec.title_fa} — {'نصب‌شده' if st.installed else 'نصب‌نشده'} ({spec.id})", spec.id)
        if current:
            idx = self.combo_runtime.findData(current)
            if idx >= 0:
                self.combo_runtime.setCurrentIndex(idx)
        self._show_runtime_status()

    def _show_runtime_status(self, *_args) -> None:
        rid = self.combo_runtime.currentData()
        if not rid:
            return
        spec = self.manager.registry.runtime(rid)
        st = self.manager.runtime.status(rid)
        self.lbl_runtime.setText(f"{spec.title_fa}: {st.detail}")

    def _install_selected_runtime(self) -> None:
        rid = self.combo_runtime.currentData()
        if not rid or self._task.running:
            return
        spec = self.manager.registry.runtime(rid)
        if spec.rust:
            QMessageBox.information(
                self, "محیط اجرا",
                "محیط‌های TinyASR همراه با نصب مدل مربوطه (ریزه + LM یا لومبالو) ساخته می‌شوند؛ "
                "زیرا به فایل‌های همان مدل نیاز دارند. لطفاً از صفحه «مدل‌ها» دکمه «نصب و آماده‌سازی» همان مدل را بزنید.",
            )
            return
        self.btn_install_rt.setEnabled(False)
        self.lbl_runtime.setText("در حال نصب محیط اجرا ...")
        self._task.start(lambda progress, cancel: self.manager.runtime.ensure(rid, progress=lambda msg: progress(0.5, msg)))

    def _runtime_done(self, _result) -> None:
        self.btn_install_rt.setEnabled(True)
        ok, detail = self.manager.runtime.verify(self.combo_runtime.currentData())
        self.lbl_runtime.setText(("بررسی موفق: " if ok else "بررسی ناموفق: ") + detail)
        self.refresh_runtimes()

    def _runtime_failed(self, message: str) -> None:
        self.btn_install_rt.setEnabled(True)
        self.lbl_runtime.setText("خطا: " + message)
        QMessageBox.critical(self, "خطای محیط اجرا", message)
