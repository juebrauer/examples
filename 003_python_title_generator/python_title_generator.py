#!/usr/bin/env python3
"""Cinema Title Generator — run this file to open the PySide6 editor."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import threading
import time

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog,
    QFontComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox,
    QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from title_audio import SOUND_PRESETS, SoundPlayer

from title_render import (Cancelled, FPS, HEIGHT, Settings, TitleAnimation, WIDTH,
                          export_batch, load_settings, output_paths, save_settings, split_titles,
                          validate_batch)

SETTINGS_PATH = Path(__file__).resolve().with_name("settings.json")


def timestamp(seconds):
    minutes, seconds = divmod(max(0, seconds), 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.animation = None
        self.seconds = 0.0
        self.setMinimumSize(400, 225)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#08090b"))
        scale = min(self.width() / WIDTH, self.height() / HEIGHT)
        painter.translate((self.width() - WIDTH * scale) / 2,
                          (self.height() - HEIGHT * scale) / 2)
        painter.scale(scale, scale)
        painter.setClipRect(0, 0, WIDTH, HEIGHT)
        if self.animation:
            self.animation.paint(painter, self.seconds)
        painter.end()


class ExportWorker(QThread):
    progress = Signal(int)
    current = Signal(str)
    result = Signal(str, str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.cancelled = threading.Event()

    def run(self):
        def current(index, total, path):
            self.current.emit(f"Generating {index} / {total}: {path.name}")
        try:
            paths = export_batch(self.settings, self.cancelled, self.progress.emit, current)
        except Cancelled:
            self.result.emit("cancelled", "Export cancelled. Completed videos were kept.")
        except Exception as exc:
            self.result.emit("error", f"Export failed. Completed videos were kept.\n{exc}")
        else:
            self.result.emit("success", f"Saved {len(paths)} video(s) to {paths[0].parent}")


class MainWindow(QMainWindow):
    def __init__(self, settings_path=SETTINGS_PATH):
        super().__init__()
        self.settings_path = settings_path
        warning = ""
        try:
            self.settings = load_settings(settings_path)
        except (OSError, ValueError, TypeError) as exc:
            self.settings = Settings()
            warning = f"Could not load settings: {exc}"
        self.worker = None
        self.sound_player = None
        self.last_sound_count = 0
        self.playing = False
        self.preview_error = ""
        self.setWindowTitle("Cinema Title Generator")
        self.resize(1240, 940)
        root_widget = QWidget()
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        title = QLabel("CINEMA TITLES")
        title.setStyleSheet("font-size: 24px; font-weight: 600; color: #e8dcc0; padding: 8px;")
        root.addWidget(title)
        root.addWidget(QLabel(f"Typewriter titles • {WIDTH} × {HEIGHT} • {FPS} fps • One MP4 per title"))
        splitter = QSplitter()
        root.addWidget(splitter, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Titles — one title per line"))
        self.titles = QPlainTextEdit(self.settings.titles)
        self.titles.setPlaceholderText("Once upon a time…\nThe next chapter")
        left_layout.addWidget(self.titles, 1)
        self.file_list = QPlainTextEdit()
        self.file_list.setReadOnly(True)
        self.file_list.setMaximumHeight(140)
        left_layout.addWidget(QLabel("Output filenames"))
        left_layout.addWidget(self.file_list)
        hint = QLabel("Each non-empty line becomes a separate video.\nLong titles wrap automatically. The text stays in place while typing.")
        hint.setWordWrap(True)
        left_layout.addWidget(hint)
        splitter.addWidget(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.selection = QComboBox()
        self.selection.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.selection.setMinimumContentsLength(20)
        right_layout.addWidget(QLabel("Preview title"))
        right_layout.addWidget(self.selection)
        self.preview = Preview()
        right_layout.addWidget(self.preview, 1)
        self.preview_message = QLabel()
        self.preview_message.setWordWrap(True)
        self.preview_message.setTextFormat(Qt.TextFormat.PlainText)
        right_layout.addWidget(self.preview_message)
        playback = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle_play)
        playback.addWidget(self.play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.valueChanged.connect(self.seek)
        playback.addWidget(self.slider, 1)
        self.time_label = QLabel()
        playback.addWidget(self.time_label)
        right_layout.addLayout(playback)
        form = QFormLayout()
        self.font = QFontComboBox()
        self.font.setCurrentFont(QFont(self.settings.font))
        form.addRow("Font", self.font)
        self.font_size = QSpinBox()
        self.font_size.setRange(16, 160)
        self.font_size.setValue(self.settings.font_size)
        self.font_size.setSuffix(" px")
        form.addRow("Font size", self.font_size)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(1, 60)
        self.speed.setValue(self.settings.speed)
        self.speed.setSuffix(" characters / second")
        form.addRow("Typing speed", self.speed)
        self.timing = QComboBox()
        self.timing.addItem("Random intervals", "random")
        self.timing.addItem("Equal intervals", "uniform")
        self.timing.setCurrentIndex(self.timing.findData(self.settings.timing))
        form.addRow("Character timing", self.timing)
        pause_row = QHBoxLayout()
        self.word_pause = QCheckBox("Pause after each word")
        self.word_pause.setChecked(self.settings.word_pause)
        pause_row.addWidget(self.word_pause)
        self.pause_seconds = QDoubleSpinBox()
        self.pause_seconds.setRange(0, 5)
        self.pause_seconds.setSingleStep(.1)
        self.pause_seconds.setValue(self.settings.word_pause_seconds)
        self.pause_seconds.setSuffix(" s")
        self.pause_seconds.setEnabled(self.settings.word_pause)
        self.word_pause.toggled.connect(self.pause_seconds.setEnabled)
        pause_row.addWidget(self.pause_seconds)
        form.addRow("Word pauses", pause_row)
        self.hold = QDoubleSpinBox()
        self.hold.setRange(.5, 30)
        self.hold.setValue(self.settings.hold_seconds)
        self.hold.setSuffix(" s")
        form.addRow("Hold finished title", self.hold)
        self.cursor = QComboBox()
        for label, value in (("Block cursor", "block"), ("Line cursor", "line"), ("No cursor", "none")):
            self.cursor.addItem(label, value)
        self.cursor.setCurrentIndex(self.cursor.findData(self.settings.cursor))
        form.addRow("Cursor", self.cursor)
        sound_row = QHBoxLayout()
        self.sound_combo = QComboBox()
        for key, label in SOUND_PRESETS:
            self.sound_combo.addItem(label, key)
        self.sound_combo.addItem("No sound", "none")
        self.sound_combo.setCurrentIndex(self.sound_combo.findData(self.settings.sound))
        sound_row.addWidget(self.sound_combo, 1)
        self.audition = QPushButton("Listen")
        self.audition.setToolTip("Play one keystroke using the selected sound and volume")
        self.audition.clicked.connect(self.listen_sound)
        sound_row.addWidget(self.audition)
        form.addRow("Keystroke sound", sound_row)
        volume_row = QHBoxLayout()
        self.sound_volume = QSlider(Qt.Orientation.Horizontal)
        self.sound_volume.setRange(0, 100)
        self.sound_volume.setValue(self.settings.sound_volume)
        self.volume_label = QLabel()
        volume_row.addWidget(self.sound_volume, 1)
        volume_row.addWidget(self.volume_label)
        form.addRow("Sound volume", volume_row)
        colors = QHBoxLayout()
        for key, label in (("foreground", "Text color"), ("background", "Background color")):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, k=key: self.pick_color(k))
            setattr(self, key, button)
            colors.addWidget(button)
        form.addRow("Colors", colors)
        form_widget = QWidget()
        form_widget.setLayout(form)
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setMinimumHeight(260)
        form_scroll.setWidget(form_widget)
        right_layout.addWidget(form_scroll)
        splitter.addWidget(right)
        splitter.setSizes([420, 780])
        destination = QHBoxLayout()
        destination.addWidget(QLabel("Output folder"))
        self.output = QLineEdit(self.settings.output_folder)
        destination.addWidget(self.output, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        destination.addWidget(browse)
        root.addLayout(destination)
        actions = QHBoxLayout()
        self.generate = QPushButton("Generate all titles")
        self.generate.setStyleSheet("background: #9f8759; color: white; font-weight: bold; padding: 10px 24px;")
        self.generate.clicked.connect(self.start_export)
        actions.addWidget(self.generate)
        self.cancel = QPushButton("Cancel export")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_export)
        actions.addWidget(self.cancel)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel(warning or "Ready. Settings are saved automatically.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(400)
        self.debounce.timeout.connect(self.changed)
        self.selection.currentIndexChanged.connect(self.rebuild_preview)
        for signal in (self.titles.textChanged, self.output.textChanged,
                       self.font.currentFontChanged, self.font_size.valueChanged,
                       self.speed.valueChanged, self.timing.currentIndexChanged,
                       self.word_pause.toggled, self.pause_seconds.valueChanged,
                       self.hold.valueChanged, self.cursor.currentIndexChanged,
                       self.sound_combo.currentIndexChanged, self.sound_volume.valueChanged):
            signal.connect(self.schedule_change)
        self.sound_combo.currentIndexChanged.connect(self.update_sound_controls)
        self.sound_volume.valueChanged.connect(self.update_sound_controls)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.refresh_titles()
        self.update_colors()
        self.update_sound_controls()

    def collect(self):
        return replace(self.settings, titles=self.titles.toPlainText(),
                       output_folder=self.output.text().strip(), font=self.font.currentFont().family(),
                       font_size=self.font_size.value(), speed=self.speed.value(),
                       timing=self.timing.currentData(), word_pause=self.word_pause.isChecked(),
                       word_pause_seconds=self.pause_seconds.value(), hold_seconds=self.hold.value(),
                       cursor=self.cursor.currentData(), sound=self.sound_combo.currentData(),
                       sound_volume=self.sound_volume.value())

    def schedule_change(self, *args):
        self.debounce.start()

    def persist(self):
        self.settings = self.collect()
        try:
            save_settings(self.settings_path, self.settings)
        except (OSError, ValueError) as exc:
            self.status.setText(f"Could not save settings: {exc}")

    def changed(self):
        self.persist()
        self.refresh_titles()

    def refresh_titles(self):
        titles = split_titles(self.titles.toPlainText())
        old_index = max(0, self.selection.currentIndex())
        self.selection.blockSignals(True)
        self.selection.clear()
        for index, title in enumerate(titles, 1):
            self.selection.addItem(f"{index:03d}  {title}")
            self.selection.setItemData(index - 1, title, Qt.ItemDataRole.ToolTipRole)
        if titles:
            self.selection.setCurrentIndex(min(old_index, len(titles) - 1))
        self.selection.blockSignals(False)
        self.file_list.setPlainText("\n".join(path.name for path in output_paths(self.collect())))
        self.rebuild_preview()

    def rebuild_preview(self, *args):
        self.playing = False
        self.stop_sound()
        self.play.setText("Play")
        self.preview.animation = None
        self.preview_error = ""
        titles = split_titles(self.titles.toPlainText())
        index = self.selection.currentIndex()
        if 0 <= index < len(titles):
            try:
                self.preview.animation = TitleAnimation(titles[index], self.collect())
            except ValueError as exc:
                self.preview_error = str(exc)
        self.preview_message.setText(self.preview_error)
        self.play.setEnabled(self.preview.animation is not None)
        self.slider.setEnabled(self.preview.animation is not None)
        self.slider.setValue(0)
        self.seek(0)

    def seek(self, value):
        duration = self.preview.animation.duration if self.preview.animation else 0
        self.preview.seconds = value / 10000 * duration
        self.stop_sound()
        self.last_sound_count = (self.preview.animation.visible_count(self.preview.seconds)
                                 if self.preview.animation else 0)
        self.update_time()
        if self.playing:
            self.started = time.monotonic() - self.preview.seconds
        self.preview.update()

    def update_time(self):
        duration = self.preview.animation.duration if self.preview.animation else 0
        self.time_label.setText(f"{timestamp(self.preview.seconds)} / {timestamp(duration)}")

    def toggle_play(self):
        if self.debounce.isActive():
            self.debounce.stop()
            self.changed()
        if not self.preview.animation:
            return
        self.playing = not self.playing
        if self.playing:
            if self.slider.value() == 10000:
                self.slider.setValue(0)
            self.started = time.monotonic() - self.preview.seconds
            self.prepare_sound()
        else:
            self.stop_sound()
        self.play.setText("Pause" if self.playing else "Play")

    def stop_sound(self):
        if self.sound_player:
            self.sound_player.stop()

    def prepare_sound(self):
        sound = self.sound_combo.currentData()
        if sound == "none" or not self.sound_volume.value():
            return False
        try:
            if self.sound_player is None:
                self.sound_player = SoundPlayer(self)
            self.sound_player.configure(sound, self.sound_volume.value())
        except ValueError as exc:
            self.status.setText(str(exc))
            return False
        return True

    def listen_sound(self):
        self.playing = False
        self.play.setText("Play")
        self.stop_sound()
        if self.prepare_sound():
            self.sound_player.play()

    def update_sound_controls(self, *args):
        self.volume_label.setText(f"{self.sound_volume.value()}%")
        self.audition.setEnabled(self.sound_combo.currentData() != "none" and self.sound_volume.value() > 0)
        self.stop_sound()

    def tick(self):
        if not self.playing or not self.preview.animation:
            return
        seconds = min(time.monotonic() - self.started, self.preview.animation.duration)
        count = self.preview.animation.visible_count(seconds)
        if self.sound_player and self.sound_combo.currentData() != "none" and self.sound_volume.value():
            for cluster, _ in self.preview.animation.clusters[self.last_sound_count:count]:
                if not cluster.isspace():
                    self.sound_player.play()
        self.last_sound_count = count
        self.slider.blockSignals(True)
        self.slider.setValue(round(seconds / self.preview.animation.duration * 10000))
        self.slider.blockSignals(False)
        self.preview.seconds = seconds
        self.update_time()
        self.preview.update()
        if seconds >= self.preview.animation.duration:
            self.playing = False
            self.play.setText("Play")

    def update_colors(self):
        for key in ("foreground", "background"):
            getattr(self, key).setToolTip(getattr(self.settings, key))

    def pick_color(self, key):
        color = QColorDialog.getColor(QColor(getattr(self.settings, key)), self, "Choose color")
        if color.isValid():
            setattr(self.settings, key, color.name())
            self.update_colors()
            self.changed()

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output.text())
        if folder:
            self.output.setText(folder)

    def start_export(self):
        self.debounce.stop()
        self.playing = False
        self.play.setText("Play")
        self.stop_sound()
        self.persist()
        settings = self.collect()
        try:
            paths = validate_batch(settings)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot export titles", str(exc))
            return
        existing = [path for path in paths if path.exists()]
        if existing:
            names = "\n".join(path.name for path in existing[:8])
            if len(existing) > 8:
                names += f"\n… and {len(existing) - 8} more"
            if QMessageBox.question(self, "Replace existing videos?",
                                    f"Replace {len(existing)} existing video(s)?\n\n{names}",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        self.generate.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.setValue(0)
        self.worker = ExportWorker(settings)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.current.connect(self.status.setText)
        self.worker.result.connect(self.export_result)
        self.worker.finished.connect(self.export_finished)
        self.worker.start()

    def cancel_export(self):
        if self.worker:
            self.worker.cancelled.set()
            self.cancel.setEnabled(False)
            self.status.setText("Cancelling export…")

    def export_result(self, kind, message):
        self.status.setText(message)
        if kind == "error":
            QMessageBox.critical(self, "Export failed", message)

    def export_finished(self):
        self.generate.setEnabled(True)
        self.cancel.setEnabled(False)
        self.worker.deleteLater()
        self.worker = None

    def closeEvent(self, event):
        self.playing = False
        self.stop_sound()
        if self.worker is not None:
            self.cancel_export()
            self.status.setText("Cancelling export… Close again when the export has stopped.")
            event.ignore()
            return
        self.debounce.stop()
        self.persist()
        event.accept()


def apply_theme(app):
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { background-color: #202227; color: #e5e5e5; }
        QPlainTextEdit, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
            background: #14161a; padding: 6px; border: 1px solid #44474e; border-radius: 4px;
        }
        QPushButton { background: #363941; padding: 7px 12px; border-radius: 4px; }
        QPushButton:disabled { color: #777; background: #292b30; }
        QProgressBar { border: 1px solid #44474e; text-align: center; }
        QProgressBar::chunk { background: #7d704f; }
        QToolTip { color: white; background: #363941; }
    """)


def main():
    app = QApplication(sys.argv)
    apply_theme(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
