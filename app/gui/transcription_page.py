"""Transcription page: audio input, model choice, parameters, run, text output."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from app.audio.formats import FILE_DIALOG_FILTER, is_supported
from app.audio.info import AudioInfo, probe_audio
from app.audio.decode import ffmpeg_available
from app.core.model_manager import ModelManager
from app.core.registry import ModelSpec
from app.core.runner import RunCallbacks
from app.core.textnorm import normalize_persian_chars
from app.gui.theme import TaskRunner, status_badge_style
from app.gui.widgets import DropZone
from app.storage.paths import PROJECT_ROOT
from app.storage.settings import get_settings
from app.storage.state import READY

try:  # QtMultimedia is optional at import time (e.g. headless test environments)
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    MULTIMEDIA_AVAILABLE = True
except Exception:  # noqa: BLE001
    QAudioOutput = None  # type: ignore
    QMediaPlayer = None  # type: ignore
    MULTIMEDIA_AVAILABLE = False


class TranscriptionPage(QWidget):
    def __init__(self, manager: ModelManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.manager = manager
        self.settings = get_settings()
        self.audio_path: str = ""
        self.audio_info: AudioInfo | None = None
        self.raw_text: str = ""
        self.result_meta: dict = {}
        self._param_widgets: dict[str, QWidget] = {}
        self._player = None
        self._audio_out = None
        self._task = TaskRunner(self)
        self._task.progress.connect(self._on_progress)
        self._task.finished.connect(self._on_finished)
        self._task.failed.connect(self._on_failed)
        self._task.cancelled.connect(self._on_cancelled)
        self._build_ui()
        self.reload_models()
        self._init_player()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        title = QLabel("رونویسی گفتار", objectName="pageTitle")
        root.addWidget(title)

        # ---- audio card -------------------------------------------------
        audio_card = QFrame(objectName="card")
        lay = QVBoxLayout(audio_card)
        lay.setContentsMargins(14, 12, 14, 12)
        self.drop = DropZone()
        self.drop.fileDropped.connect(self.set_audio_file)
        lay.addWidget(self.drop)

        row = QHBoxLayout()
        self.btn_pick = QPushButton("انتخاب فایل صوتی")
        self.btn_pick.clicked.connect(self._pick_file)
        row.addWidget(self.btn_pick)
        self.lbl_info = QLabel("فایلی انتخاب نشده است.", objectName="muted")
        self.lbl_info.setWordWrap(True)
        row.addWidget(self.lbl_info, 1)
        lay.addLayout(row)

        prow = QHBoxLayout()
        self.btn_play = QPushButton("▶ پخش")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_stop = QPushButton("■ توقف")
        self.btn_stop.clicked.connect(self._stop_play)
        self.slider = QSpinBox()
        self.slider.setRange(0, 0)
        self.slider.setSuffix(" ثانیه")
        self.slider.setFixedWidth(130)
        self.slider.valueChanged.connect(self._seek)
        self.lbl_time = QLabel("00:00 / 00:00", objectName="muted")
        for w in (self.btn_play, self.btn_stop, self.lbl_time, self.slider):
            prow.addWidget(w)
        prow.addStretch(1)
        lay.addLayout(prow)
        if not MULTIMEDIA_AVAILABLE or not ffmpeg_available():
            for w in (self.btn_play, self.btn_stop, self.slider):
                w.setEnabled(False)
            self.btn_play.setToolTip("برای پخش صوت به QtMultimedia نیاز است.")
        root.addWidget(audio_card)

        # ---- model + params card ----------------------------------------
        model_card = QFrame(objectName="card")
        mlay = QVBoxLayout(model_card)
        mlay.setContentsMargins(14, 12, 14, 12)
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("مدل:"))
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(340)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        mrow.addWidget(self.combo_model, 1)
        self.lbl_status = QLabel("")
        mrow.addWidget(self.lbl_status)
        mlay.addLayout(mrow)
        self.lbl_desc = QLabel("", objectName="muted")
        self.lbl_desc.setWordWrap(True)
        mlay.addWidget(self.lbl_desc)

        self.params_form = QFormLayout()
        self.params_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        mlay.addLayout(self.params_form)

        run_row = QHBoxLayout()
        self.btn_start = QPushButton("شروع تشخیص", objectName="primary")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.setMinimumWidth(160)
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel = QPushButton("لغو")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._task.cancel)
        run_row.addWidget(self.btn_start)
        run_row.addWidget(self.btn_cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        run_row.addWidget(self.progress, 1)
        mlay.addLayout(run_row)
        self.lbl_progress = QLabel("", objectName="muted")
        mlay.addWidget(self.lbl_progress)
        root.addWidget(model_card)

        # ---- output card -------------------------------------------------
        out_card = QFrame(objectName="card")
        olay = QVBoxLayout(out_card)
        olay.setContentsMargins(14, 12, 14, 12)
        orow = QHBoxLayout()
        orow.addWidget(QLabel("متن تشخیص‌داده‌شده (قابل ویرایش):"))
        orow.addStretch(1)
        self.chk_norm = QCheckBox("نمایش نرمال‌سازی حروف فارسی (متن اصلی حفظ می‌شود)")
        self.chk_norm.setChecked(bool(self.settings.get("normalize_text")))
        self.chk_norm.toggled.connect(self._update_normalized_view)
        orow.addWidget(self.chk_norm)
        olay.addLayout(orow)

        self.output = QPlainTextEdit(objectName="output")
        self.output.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.output.setPlaceholderText("متن خروجی مدل اینجا نمایش داده می‌شود ...")
        self.output.setMinimumHeight(150)
        self.output.textChanged.connect(self._refresh_normalized_view)
        olay.addWidget(self.output, 1)

        self.norm_view = QPlainTextEdit()
        self.norm_view.setReadOnly(True)
        self.norm_view.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.norm_view.setPlaceholderText("نسخه نرمال‌شده (فقط نمایش) ...")
        self.norm_view.setMaximumHeight(90)
        self.norm_view.setVisible(self.chk_norm.isChecked())
        olay.addWidget(self.norm_view)

        brow = QHBoxLayout()
        self.btn_copy = QPushButton("کپی متن")
        self.btn_copy.clicked.connect(self._copy_text)
        self.btn_save = QPushButton("ذخیره TXT (UTF-8)")
        self.btn_save.clicked.connect(self._save_txt)
        self.btn_open_out = QPushButton("باز کردن پوشه خروجی")
        self.btn_open_out.clicked.connect(self._open_outputs)
        brow.addWidget(self.btn_copy)
        brow.addWidget(self.btn_save)
        brow.addWidget(self.btn_open_out)
        brow.addStretch(1)
        self.lbl_meta = QLabel("", objectName="muted")
        brow.addWidget(self.lbl_meta)
        olay.addLayout(brow)
        root.addWidget(out_card, 1)

    # ------------------------------------------------------------------ player
    def _init_player(self) -> None:
        if not MULTIMEDIA_AVAILABLE:
            return
        try:
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_position)
            self._player.durationChanged.connect(self._on_duration)
            self._player.playbackStateChanged.connect(self._on_playback_state)
        except Exception:  # noqa: BLE001
            self._player = None

    def _toggle_play(self) -> None:
        if self._player is None or not self.audio_path:
            return
        if self._player.playbackState() == getattr(QMediaPlayer.PlaybackState, "PlayingState", 1):
            self._player.pause()
        else:
            if not self._player.source().isValid():
                self._player.setSource(QUrl.fromLocalFile(self.audio_path))
            self._player.play()

    def _stop_play(self) -> None:
        if self._player is not None:
            self._player.stop()
            self.slider.setValue(0)

    def _seek(self, seconds: int) -> None:
        if self._player is not None and self._player.source().isValid():
            self._player.setPosition(seconds * 1000)

    @Slot(int)
    def _on_position(self, ms: int) -> None:
        try:
            self.slider.blockSignals(True)
            self.slider.setValue(int(ms / 1000))
            self.slider.blockSignals(False)
            cur = int(ms / 1000)
            total = int((self.audio_info.duration_sec if self.audio_info else 0))
            self.lbl_time.setText(f"{cur // 60:02d}:{cur % 60:02d} / {total // 60:02d}:{total % 60:02d}")
        except Exception:  # noqa: BLE001
            pass

    @Slot(int)
    def _on_duration(self, ms: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, int(ms / 1000)))
        self.slider.blockSignals(False)

    def _on_playback_state(self, state) -> None:
        playing = state == getattr(QMediaPlayer.PlaybackState, "PlayingState", 1)
        self.btn_play.setText("⏸ توقف موقت" if playing else "▶ پخش")

    # ------------------------------------------------------------------ audio input
    def _pick_file(self) -> None:
        last_dir = str(Path(self.settings.get("last_audio") or str(Path.home())).parent) if self.settings.get("last_audio") else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "انتخاب فایل صوتی", last_dir, FILE_DIALOG_FILTER)
        if path:
            self.set_audio_file(path)

    def set_audio_file(self, path: str) -> None:
        if not Path(path).exists():
            QMessageBox.warning(self, "خطا", f"فایل پیدا نشد:\n{path}")
            return
        if not is_supported(path):
            QMessageBox.warning(self, "قالب پشتیبانی‌نشده", "فقط فایل‌های WAV, MP3, FLAC, M4A, OGG, MP4 و MKV پشتیبانی می‌شوند.")
            return
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        self.audio_path = path
        try:
            self.audio_info = probe_audio(path)
        except Exception as exc:  # noqa: BLE001
            self.audio_info = None
            QMessageBox.warning(self, "خطا در خواندن فایل", str(exc))
            return
        info = self.audio_info
        self.lbl_info.setText(
            f"{Path(path).name} — مدت: {info.duration_text} — حجم: {info.size_text}"
            + (f" — {info.sample_rate} Hz / {info.channels} کانال" if info.sample_rate else "")
            + (f" — کدک: {info.codec}" if info.codec else "")
        )
        self.drop.setText(f"فایل انتخاب‌شده:\n{Path(path).name}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, int(info.duration_sec))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._update_time_label(0, info.duration_sec)
        self.settings.set("last_audio", path)
        self.settings.save()

    def _update_time_label(self, pos: float, total: float) -> None:
        self.lbl_time.setText(f"{int(pos) // 60:02d}:{int(pos) % 60:02d} / {int(total) // 60:02d}:{int(total) % 60:02d}")

    # ------------------------------------------------------------------ models
    def reload_models(self) -> None:
        current = self.combo_model.currentData()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        for model in self.manager.registry.models():
            st = self.manager.state.status(model.id)
            self.combo_model.addItem(f"{model.name_fa}  —  {st}", model.id)
        if current:
            idx = self.combo_model.findData(current)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
        elif self.settings.get("last_model"):
            idx = self.combo_model.findData(self.settings.get("last_model"))
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
        self.combo_model.blockSignals(False)
        self._on_model_changed()

    def selected_model(self) -> ModelSpec | None:
        mid = self.combo_model.currentData()
        return self.manager.registry.get(mid) if mid else None

    def _on_model_changed(self, *_args) -> None:
        model = self.selected_model()
        # clear old param widgets
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self._param_widgets = {}
        if model is None:
            return
        self.settings.set("last_model", model.id)
        self.settings.save()
        st = self.manager.state.status(model.id)
        self.lbl_status.setText(st)
        self.lbl_status.setStyleSheet(status_badge_style(st))
        self.lbl_desc.setText(model.description_fa + (f"\n{model.notes_fa}" if model.notes_fa else ""))
        for p in model.params:
            if p.type == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
            elif p.type == "int":
                w = QSpinBox()
                w.setRange(int(p.min if p.min is not None else 0), int(p.max if p.max is not None else 9999))
                w.setValue(int(p.default or 0))
            elif p.type == "choice":
                w = QComboBox()
                for c in p.choices:
                    label = {"compact": "فشرده ۴۳ مگابایتی (دانلود پیش‌فرض)", "wiki4": "کامل ۹۸۹ مگابایتی (wiki4)", "lit66": "ادبی ۶۶ مگابایتی"}.get(c, c)
                    w.addItem(label, c)
                idx = w.findData(p.default)
                if idx >= 0:
                    w.setCurrentIndex(idx)
            else:
                w = QLineEdit(str(p.default or ""))
            if p.type in ("int", "choice", "str"):
                w.setMinimumWidth(170)
            if p.help_fa:
                w.setToolTip(p.help_fa)
            self._param_widgets[p.key] = w
            self.params_form.addRow(p.label_fa + ":", w)

    def _collect_params(self) -> dict:
        from PySide6.QtWidgets import QCheckBox as _CB

        out = {}
        for key, w in self._param_widgets.items():
            if isinstance(w, _CB):
                out[key] = w.isChecked()
            elif isinstance(w, QSpinBox):
                out[key] = w.value()
            elif isinstance(w, QComboBox):
                out[key] = w.currentData()
            elif isinstance(w, QLineEdit):
                out[key] = w.text()
        return out

    # ------------------------------------------------------------------ run
    def _start(self) -> None:
        model = self.selected_model()
        if model is None:
            return
        if not self.audio_path:
            QMessageBox.information(self, "فایل صوتی", "ابتدا یک فایل صوتی انتخاب کنید.")
            return
        if not ffmpeg_available() and not (PROJECT_ROOT / "tools" / "ffmpeg").exists():
            QMessageBox.warning(self, "ffmpeg", "ffmpeg پیدا نشد. برای خواندن فایل‌های صوتی، ffmpeg را نصب کنید (scripts/install_ffmpeg_windows.ps1).")
            return
        st = self.manager.state.status(model.id)
        if st != READY:
            QMessageBox.information(
                self, "مدل آماده نیست",
                f"وضعیت مدل «{model.name_fa}» برابر «{st}» است. اجرای مدل فقط در وضعیت «Ready» (پس از نصب و آزمون موفق) مجاز است.\n"
                "برای نصب و آزمایش مدل به صفحه «مدل‌ها» بروید.",
            )
            return
        params = self._collect_params()
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_progress.setText("در حال اجرا ...")
        self.lbl_meta.setText("")
        self.output.setPlaceholderText("در حال تشخیص گفتار ...")
        self._task.start(lambda progress, cancel: self.manager.runner.run(
            model, self.audio_path, params=params,
            callbacks=RunCallbacks(progress=progress, log=lambda m: None),
            cancel=cancel,
        ))

    @Slot(float, str)
    def _on_progress(self, value: float, message: str) -> None:
        self.progress.setValue(int(value * 1000))
        if message:
            self.lbl_progress.setText(message)

    @Slot(object)
    def _on_finished(self, result) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(1000)
        self.raw_text = result.raw_text or result.text
        self.output.setPlainText(self.raw_text)
        self.result_meta = {
            "model_id": result.model_id, "device": result.device,
            "elapsed_sec": result.elapsed_sec, **result.meta,
        }
        self.lbl_meta.setText(f"زمان اجرا: {result.elapsed_sec:.1f} ثانیه — دستگاه: {result.device}")
        self.lbl_progress.setText("تشخیص گفتار کامل شد.")
        self._update_normalized_view()

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.lbl_progress.setText("خطا در اجرای مدل.")
        self.output.setPlaceholderText("متن خروجی مدل اینجا نمایش داده می‌شود ...")
        QMessageBox.critical(self, "خطای مدل", message)

    @Slot()
    def _on_cancelled(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_progress.setText("عملیات توسط کاربر لغو شد.")

    # ------------------------------------------------------------------ output
    def _current_text(self) -> str:
        return self.output.toPlainText()

    def _update_normalized_view(self, *_args) -> None:
        show = self.chk_norm.isChecked()
        self.norm_view.setVisible(show)
        self._refresh_normalized_view()
        self.settings.set("normalize_text", show)
        self.settings.save()

    def _refresh_normalized_view(self) -> None:
        """Keep the read-only normalized view in sync with the editable raw text."""
        if self.chk_norm.isChecked():
            self.norm_view.setPlainText(normalize_persian_chars(self.output.toPlainText()))

    def _copy_text(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self._current_text())
        self.lbl_progress.setText("متن در کلیپ‌بورد کپی شد.")

    def _default_output_path(self) -> Path:
        stem = Path(self.audio_path).stem if self.audio_path else "transcript"
        model = self.selected_model()
        suffix = f"_{model.id}" if model else ""
        return self.settings.outputs_dir / f"{stem}{suffix}.txt"

    def _save_txt(self) -> None:
        text = self._current_text()
        if not text.strip():
            QMessageBox.information(self, "ذخیره متن", "متنی برای ذخیره وجود ندارد.")
            return
        default = self._default_output_path()
        path, _ = QFileDialog.getSaveFileName(self, "ذخیره خروجی متنی", str(default), "Text file (*.txt);;All files (*)")
        if not path:
            return
        try:
            Path(path).write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "خطا در ذخیره", f"ذخیره فایل ممکن نشد: {exc}")
            return
        self.lbl_progress.setText(f"فایل ذخیره شد: {path}")

    def _open_outputs(self) -> None:
        self.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.settings.outputs_dir)))
