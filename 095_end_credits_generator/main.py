"""Run with: python3 main.py"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import threading
import time

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication, QColorDialog, QDoubleSpinBox, QFileDialog, QFontComboBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)

from render import (Cancelled, CreditRoll, FPS, HEIGHT, Settings, WIDTH,
                    export_video, load_settings, save_settings)

SETTINGS_PATH = Path(__file__).resolve().with_name("settings.json")


def timestamp(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.roll = None
        self.seconds = 0
        self.setMinimumSize(400, 225)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#08090b"))
        scale = min(self.width() / WIDTH, self.height() / HEIGHT)
        painter.translate((self.width() - WIDTH * scale) / 2,
                          (self.height() - HEIGHT * scale) / 2)
        painter.scale(scale, scale)
        painter.setClipRect(0, 0, WIDTH, HEIGHT)
        if self.roll:
            self.roll.paint(painter, self.seconds)
        painter.end()


class ExportWorker(QThread):
    progress = Signal(int)
    result = Signal(str, str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.cancelled = threading.Event()

    def run(self):
        try:
            export_video(self.settings, self.cancelled, self.progress.emit)
        except Cancelled:
            self.result.emit("cancelled", "Export cancelled.")
        except Exception as exc:
            self.result.emit("error", str(exc))
        else:
            self.result.emit("success", f"Video saved to {self.settings.output}")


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
        self.playing = False
        self.setWindowTitle("Cinema Credits Generator")
        self.resize(1200, 820)
        container = QWidget()
        self.setCentralWidget(container)
        root = QVBoxLayout(container)
        title = QLabel("CINEMA CREDITS")
        title.setStyleSheet("font-size: 24px; font-weight: 600; color: #e8dcc0; padding: 8px;")
        root.addWidget(title)
        root.addWidget(QLabel(f"Slow, cinematic end credits • 1280 × 720 • {FPS} fps • H.264 MP4"))
        splitter = QSplitter()
        root.addWidget(splitter, 1)
        editor_panel = QWidget()
        editor_layout = QVBoxLayout(editor_panel)
        editor_layout.addWidget(QLabel("Credit text"))
        self.text = QPlainTextEdit(self.settings.text)
        self.text.setPlaceholderText("Enter your credits here…")
        editor_layout.addWidget(self.text, 1)
        help_label = QLabel("# HEADING creates a section heading.\nRole | Name creates two columns. Blank lines add space.\nLong lines wrap automatically.")
        help_label.setWordWrap(True)
        editor_layout.addWidget(help_label)
        splitter.addWidget(editor_panel)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Preview"))
        self.preview = Preview()
        right_layout.addWidget(self.preview, 1)
        controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle_play)
        controls.addWidget(self.play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.valueChanged.connect(self.seek)
        controls.addWidget(self.slider, 1)
        self.time_label = QLabel()
        controls.addWidget(self.time_label)
        right_layout.addLayout(controls)
        form = QFormLayout()
        self.font = QFontComboBox()
        self.font.setCurrentFont(QFont(self.settings.font))
        form.addRow("Font", self.font)
        self.font_size = QSpinBox()
        self.font_size.setRange(16, 64)
        self.font_size.setValue(self.settings.font_size)
        self.font_size.setSuffix(" px")
        form.addRow("Font size", self.font_size)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(6, 80)
        self.speed.setValue(self.settings.speed)
        self.speed.setSuffix(" px / second")
        form.addRow("Scroll speed", self.speed)
        colors = QHBoxLayout()
        self.foreground = QPushButton("Text color")
        self.background = QPushButton("Background color")
        self.foreground.clicked.connect(lambda: self.pick_color("foreground"))
        self.background.clicked.connect(lambda: self.pick_color("background"))
        colors.addWidget(self.foreground)
        colors.addWidget(self.background)
        form.addRow("Colors", colors)
        right_layout.addLayout(form)
        splitter.addWidget(right)
        splitter.setSizes([430, 730])
        destination = QHBoxLayout()
        destination.addWidget(QLabel("Output MP4"))
        self.output = QLineEdit(self.settings.output)
        destination.addWidget(self.output, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        destination.addWidget(browse)
        root.addLayout(destination)
        actions = QHBoxLayout()
        self.generate = QPushButton("Generate")
        self.generate.setStyleSheet("background: #9f8759; color: white; font-weight: bold; padding: 10px 24px;")
        self.generate.clicked.connect(self.start_export)
        self.cancel = QPushButton("Cancel export")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_export)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        actions.addWidget(self.generate)
        actions.addWidget(self.cancel)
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
        self.text.textChanged.connect(self.schedule_change)
        self.font.currentFontChanged.connect(self.schedule_change)
        self.font_size.valueChanged.connect(self.schedule_change)
        self.speed.valueChanged.connect(self.schedule_change)
        self.output.textChanged.connect(self.schedule_change)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_colors()
        self.rebuild()

    def collect(self):
        return replace(self.settings, text=self.text.toPlainText(), output=self.output.text().strip(),
                       font=self.font.currentFont().family(), font_size=self.font_size.value(),
                       speed=self.speed.value())

    def schedule_change(self, *args):
        self.debounce.start()

    def persist(self):
        self.settings = self.collect()
        try:
            save_settings(self.settings_path, self.settings)
        except OSError as exc:
            self.status.setText(f"Could not save settings: {exc}")

    def changed(self):
        self.persist()
        self.rebuild()

    def rebuild(self):
        self.playing = False
        self.play.setText("Play")
        try:
            self.preview.roll = CreditRoll(self.collect())
        except ValueError:
            self.preview.roll = None
        self.slider.setValue(0)
        self.seek(0)

    def update_colors(self):
        for key in ("foreground", "background"):
            color = getattr(self.settings, key)
            getattr(self, key).setToolTip(color)

    def pick_color(self, key):
        color = QColorDialog.getColor(QColor(getattr(self.settings, key)), self, "Choose color")
        if color.isValid():
            setattr(self.settings, key, color.name())
            self.update_colors()
            self.changed()

    def browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save credits video", self.output.text(),
                                             "MP4 video (*.mp4)")
        if path:
            self.output.setText(path if path.lower().endswith(".mp4") else path + ".mp4")

    def seek(self, value):
        duration = self.preview.roll.duration if self.preview.roll else 0
        self.preview.seconds = value / 10000 * duration
        self.time_label.setText(f"{timestamp(self.preview.seconds)} / {timestamp(duration)}")
        if self.playing:
            self.started = time.monotonic() - self.preview.seconds
        self.preview.update()

    def toggle_play(self):
        if not self.preview.roll:
            return
        self.playing = not self.playing
        if self.playing:
            if self.slider.value() == 10000:
                self.slider.setValue(0)
            self.started = time.monotonic() - self.preview.seconds
        self.play.setText("Pause" if self.playing else "Play")

    def tick(self):
        if not self.playing or not self.preview.roll:
            return
        seconds = min(time.monotonic() - self.started, self.preview.roll.duration)
        self.slider.blockSignals(True)
        self.slider.setValue(round(seconds / self.preview.roll.duration * 10000))
        self.slider.blockSignals(False)
        self.preview.seconds = seconds
        self.time_label.setText(f"{timestamp(seconds)} / {timestamp(self.preview.roll.duration)}")
        self.preview.update()
        if seconds >= self.preview.roll.duration:
            self.playing = False
            self.play.setText("Play")

    def start_export(self):
        self.debounce.stop()
        self.persist()
        settings = self.collect()
        if not settings.text.strip():
            QMessageBox.warning(self, "Missing text", "Please enter some credit text.")
            return
        output = Path(settings.output).expanduser()
        if output.suffix.lower() != ".mp4" or not output.parent.is_dir():
            QMessageBox.warning(self, "Invalid output", "Choose an existing folder and an .mp4 filename.")
            return
        if output.exists() and QMessageBox.question(
                self, "Replace video?", f"Replace the existing file?\n{output}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.generate.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.setValue(0)
        self.status.setText("Generating video… You can continue editing the next credits.")
        self.worker = ExportWorker(settings)
        self.worker.progress.connect(self.progress.setValue)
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
        if self.worker is not None:
            self.cancel_export()
            self.status.setText("Cancelling export… Please close the window again when it has stopped.")
            event.ignore()
            return
        self.persist()
        event.accept()


def main():
    app = QApplication(sys.argv)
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
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
