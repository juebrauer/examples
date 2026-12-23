"""Run with: python main.py"""
from __future__ import annotations

from pathlib import Path
import json
import math
import sys
import threading

from PySide6.QtCore import QIODevice, QSaveFile, Qt, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from render import DEFAULT_CLOSING_TEXT, Cancelled, Exporter, Settings, discover


class ExportThread(QThread):
    progress = Signal(int, str)
    timing = Signal(float, float)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.cancel_event = threading.Event()

    def run(self):
        try:
            path = Exporter(self.settings, self.progress.emit, self.cancel_event, timing=self.timing.emit).run()
            self.succeeded.emit(str(path))
        except Cancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path | None = None):
        super().__init__()
        self.config_path = config_path if config_path is not None else Path(__file__).resolve().with_name('year_in_review.config')
        self.setWindowTitle('Year in Review — Video Maker')
        self.resize(820, 760)
        self.worker = None
        self.last_output = None
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        heading = QLabel('Year in Review')
        heading.setStyleSheet('font-size: 28px; font-weight: bold;')
        layout.addWidget(heading)
        intro = QLabel('Turn your monthly family videos into one movie. Everything is processed locally.')
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.config = QGroupBox('Movie settings')
        form = QFormLayout(self.config)
        form.setVerticalSpacing(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.config)
        layout.addWidget(scroll, 1)
        self.source = QLineEdit()
        self.source.setPlaceholderText('Folder containing 01, 02, …, 12')
        form.addRow('Source directory', self.path_row(self.source, self.choose_source))
        self.summary = QLabel('Choose a source directory to scan the month folders.')
        self.summary.setWordWrap(True)
        form.addRow('', self.summary)
        self.source.editingFinished.connect(self.scan)

        self.title = QPlainTextEdit('JAHRESRÜCKBLICK 2026')
        self.title.setMaximumHeight(70)
        form.addRow('Opening title (10 seconds)', self.title)
        self.year = QSpinBox()
        self.year.setRange(1900, 2200)
        self.year.setValue(2026)
        form.addRow('Year on month cards', self.year)
        self.language = QComboBox()
        self.language.addItems(['German (JANUAR, FEBRUAR, MÄRZ, …)', 'English (JANUARY, FEBRUARY, MARCH, …)'])
        form.addRow('Month names', self.language)
        self.clip = QDoubleSpinBox()
        self.clip.setRange(.1, 3600)
        self.clip.setValue(10)
        self.clip.setSuffix(' s')
        self.clip.setDecimals(2)
        form.addRow('First N seconds per video', self.clip)
        self.animation = QDoubleSpinBox()
        self.animation.setRange(.5, 120)
        self.animation.setValue(5)
        self.animation.setSuffix(' s')
        self.animation.setDecimals(2)
        form.addRow('Month animation duration', self.animation)
        self.resolution = QComboBox()
        self.resolution.addItem('Full HD — 1920 × 1080 (30 fps)', (1920, 1080))
        self.resolution.addItem('HD — 1280 × 720 (30 fps)', (1280, 720))
        form.addRow('Output size', self.resolution)
        self.closing_text = QPlainTextEdit(DEFAULT_CLOSING_TEXT)
        self.closing_text.setMaximumHeight(90)
        self.closing_text.setPlaceholderText('Optional — leave empty to skip the closing text')
        form.addRow('Closing text (before ending image)', self.closing_text)
        self.closing_duration = QDoubleSpinBox()
        self.closing_duration.setRange(.5, 120)
        self.closing_duration.setDecimals(2)
        self.closing_duration.setValue(10)
        self.closing_duration.setSuffix(' s')
        self.closing_duration.setToolTip('Total duration: letters brighten one by one, pause, then explode in reading order.')
        form.addRow('Closing text animation duration', self.closing_duration)
        self.ending = QLineEdit()
        self.ending.setPlaceholderText('Select the final photo (required)')
        form.addRow('Ending image', self.path_row(self.ending, self.choose_ending))
        self.ending_duration = QDoubleSpinBox()
        self.ending_duration.setRange(.1, 86400)
        self.ending_duration.setDecimals(2)
        self.ending_duration.setValue(60)
        self.ending_duration.setSuffix(' s')
        form.addRow('Ending image duration', self.ending_duration)
        self.music = QLineEdit()
        self.music.setPlaceholderText('Optional — repeats until the movie ends')
        form.addRow('Music file', self.path_row(self.music, self.choose_music))
        mix = QWidget()
        mix_layout = QHBoxLayout(mix)
        mix_layout.setContentsMargins(0, 0, 0, 0)
        self.mix_slider = QSlider(Qt.Orientation.Horizontal)
        self.mix_slider.setRange(0, 100)
        self.mix_slider.setValue(50)
        self.original_volume = QSpinBox()
        self.original_volume.setRange(0, 100)
        self.original_volume.setValue(50)
        self.original_volume.setSuffix('%')
        self.original_volume.setToolTip('Original video volume. Background music uses the remaining percentage.')
        self.music_volume_label = QLabel('Background music: 50%')
        self.mix_slider.valueChanged.connect(self.original_volume.setValue)
        self.original_volume.valueChanged.connect(self.mix_slider.setValue)
        self.original_volume.valueChanged.connect(
            lambda value: self.music_volume_label.setText(f'Background music: {100 - value}%'))
        mix_layout.addWidget(QLabel('Original video:'))
        mix_layout.addWidget(self.original_volume)
        mix_layout.addWidget(self.mix_slider, 1)
        mix_layout.addWidget(self.music_volume_label)
        form.addRow('Audio mix', mix)
        self.font = QLineEdit()
        self.font.setPlaceholderText('Optional — use the default bold font')
        form.addRow('Text font', self.path_row(self.font, self.choose_font))
        self.output = QLineEdit()
        self.output.setPlaceholderText('Destination MP4 file')
        form.addRow('Output video', self.path_row(self.output, self.choose_output))
        note = QLabel('Order: title → January card + clips → … → December card + clips → closing text → ending image.\n'
                      'All 12 month cards are included. Clips are sorted by filename (2 before 10).\n'
                      'Portrait videos and photos keep their proportions.')
        note.setWordWrap(True)
        form.addRow('', note)

        self.status = QLabel('Ready')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.time_estimate = QLabel('Estimated generation time will appear when you start an export.')
        self.time_estimate.setWordWrap(True)
        layout.addWidget(self.time_estimate)
        buttons = QHBoxLayout()
        self.generate = QPushButton('Generate')
        self.generate.setMinimumHeight(40)
        self.generate.clicked.connect(lambda: self.start())
        self.test_generate = QPushButton('Test Generate')
        self.test_generate.setMinimumHeight(40)
        self.test_generate.setToolTip('Use only the first video per month. Saves to a separate _test.mp4 file.')
        self.test_generate.clicked.connect(lambda: self.start(test_generate=True))
        self.cancel = QPushButton('Cancel')
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_export)
        self.open_output = QPushButton('Open video')
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self.open_video)
        buttons.addWidget(self.generate, 1)
        buttons.addWidget(self.test_generate, 1)
        buttons.addWidget(self.cancel)
        buttons.addWidget(self.open_output)
        layout.addLayout(buttons)
        self.config_notice = QLabel()
        self.config_notice.setWordWrap(True)
        self.config_notice.hide()
        layout.addWidget(self.config_notice)

        self.text_fields = {'source': self.source, 'ending': self.ending,
                            'music': self.music, 'font': self.font, 'output': self.output}
        self.number_fields = {'year': self.year, 'clip_seconds': self.clip,
                              'animation_seconds': self.animation,
                              'ending_seconds': self.ending_duration,
                              'closing_seconds': self.closing_duration,
                              'original_volume_percent': self.original_volume}
        self.choice_fields = {'month_language': self.language, 'resolution': self.resolution}
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(300)
        self.save_timer.timeout.connect(self.save_settings)
        self.load_settings()
        for field in self.text_fields.values():
            field.textChanged.connect(self.schedule_save)
        self.title.textChanged.connect(self.schedule_save)
        self.closing_text.textChanged.connect(self.schedule_save)
        for field in self.number_fields.values():
            field.valueChanged.connect(self.schedule_save)
        for field in self.choice_fields.values():
            field.currentIndexChanged.connect(self.schedule_save)

    def schedule_save(self, *_):
        self.save_timer.start()

    def save_settings(self):
        self.save_timer.stop()
        values = {key: field.text() for key, field in self.text_fields.items()}
        values['title'] = self.title.toPlainText()
        values['closing_text'] = self.closing_text.toPlainText()
        values.update({key: field.value() for key, field in self.number_fields.items()})
        values.update({key: field.currentIndex() for key, field in self.choice_fields.items()})
        data = (json.dumps(values, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
        # QSaveFile replaces the config atomically after writing successfully.
        target = QSaveFile(str(self.config_path))
        if not target.open(QIODevice.OpenModeFlag.WriteOnly):
            self.config_notice.setText(f'Could not save settings: {target.errorString()} ({self.config_path})')
            self.config_notice.show()
            return
        if target.write(data) != len(data):
            target.cancelWriting()
            self.config_notice.setText(f'Could not write settings: {target.errorString()}')
            self.config_notice.show()
            return
        if not target.commit():
            self.config_notice.setText(f'Could not save settings: {target.errorString()}')
            self.config_notice.show()
            return
        self.config_notice.hide()

    def load_settings(self):
        try:
            values = json.loads(self.config_path.read_text(encoding='utf-8'))
            if not isinstance(values, dict):
                raise ValueError('Expected a JSON object.')
        except FileNotFoundError:
            return
        except (OSError, ValueError, UnicodeError) as exc:
            self.config_notice.setText(f'Could not load settings; using defaults: {exc}')
            self.config_notice.show()
            return
        for key, field in self.text_fields.items():
            if isinstance(values.get(key), str):
                field.setText(values[key])
        if isinstance(values.get('title'), str):
            self.title.setPlainText(values['title'])
        if isinstance(values.get('closing_text'), str):
            self.closing_text.setPlainText(values['closing_text'])
        for key, field in self.number_fields.items():
            value = values.get(key)
            valid_type = type(value) is int if isinstance(field, QSpinBox) else type(value) in (int, float)
            if valid_type and field.minimum() <= value <= field.maximum() and math.isfinite(value):
                field.setValue(value)
        for key, field in self.choice_fields.items():
            value = values.get(key)
            if type(value) is int and 0 <= value < field.count():
                field.setCurrentIndex(value)
        if self.source.text():
            self.scan()

    def path_row(self, field, callback):
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        button = QPushButton('Browse…')
        button.clicked.connect(callback)
        row.addWidget(field, 1)
        row.addWidget(button)
        return container

    def choose_source(self):
        folder = QFileDialog.getExistingDirectory(self, 'Choose source directory', self.source.text())
        if folder:
            self.source.setText(folder)
            if not self.output.text():
                self.output.setText(str(Path(folder) / 'year_in_review_2026.mp4'))
            self.scan()

    def scan(self):
        folder = Path(self.source.text()).expanduser()
        if not self.source.text().strip() or not folder.is_dir():
            self.summary.setText('Please choose a valid source directory.')
            return
        try:
            months = discover(folder, Path(self.output.text()).expanduser() if self.output.text() else None)
            counts = '  ·  '.join(f'{index:02}: {len(videos)}' for index, videos in enumerate(months, 1))
            self.summary.setText(f'{sum(map(len, months))} videos found\n{counts}')
        except OSError as exc:
            self.summary.setText(f'Cannot scan directory: {exc}')

    def choose_file(self, field, caption, filters):
        path, _ = QFileDialog.getOpenFileName(self, caption,
                                            field.text() or self.source.text(), filters)
        if path:
            field.setText(path)

    def choose_ending(self):
        self.choose_file(self.ending, 'Choose ending image',
                         'Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*)')

    def choose_music(self):
        self.choose_file(self.music, 'Choose background music',
                         'Audio (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus *.wma);;All files (*)')

    def choose_font(self):
        self.choose_file(self.font, 'Choose font', 'Fonts (*.ttf *.otf);;All files (*)')

    def choose_output(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save year in review',
                                             self.output.text() or 'year_in_review_2026.mp4', 'MP4 video (*.mp4)')
        if path:
            self.output.setText(path if Path(path).suffix else path + '.mp4')

    def start(self, test_generate=False):
        self.save_settings()
        try:
            if not self.source.text().strip() or not Path(self.source.text()).expanduser().is_dir():
                raise ValueError('Please choose a source directory.')
            for name, field in [('Ending image', self.ending), ('Music', self.music), ('Font', self.font)]:
                if (field is self.ending or field.text().strip()) and not Path(field.text()).expanduser().is_file():
                    raise ValueError(f'{name}: please select an existing file.')
            if not self.output.text().strip():
                raise ValueError('Please choose an output MP4 file.')
            output = Path(self.output.text()).expanduser().resolve()
            if test_generate:
                output = output.with_name(f'{output.stem}_test{output.suffix}')
            width, height = self.resolution.currentData()
            settings = Settings(
                source=Path(self.source.text()).expanduser().resolve(), output=output,
                ending=Path(self.ending.text()).expanduser().resolve(),
                music=Path(self.music.text()).expanduser().resolve() if self.music.text().strip() else None,
                font=Path(self.font.text()).expanduser().resolve() if self.font.text().strip() else None,
                title=self.title.toPlainText().strip(), year=self.year.value(),
                clip_seconds=self.clip.value(), animation_seconds=self.animation.value(),
                width=width, height=height, english_months=self.language.currentIndex() == 1,
                test_generate=test_generate,
                original_volume_percent=self.original_volume.value(),
                ending_seconds=self.ending_duration.value(),
                closing_text=self.closing_text.toPlainText().strip(),
                closing_seconds=self.closing_duration.value(),
            )
            if output.exists() and QMessageBox.question(
                    self, 'Replace existing video?', f'Replace this file after a successful export?\n{output}',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, 'Check settings', str(exc))
            return
        self.config.setEnabled(False)
        self.generate.setEnabled(False)
        self.test_generate.setEnabled(False)
        self.open_output.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.setValue(0)
        self.status.setText('Starting test export (first video per month)…' if test_generate else 'Starting export…')
        self.time_estimate.setText('Estimated total: calculating…')
        self.worker = ExportThread(settings, self)
        self.worker.progress.connect(self.update_progress)
        self.worker.timing.connect(self.update_timing)
        self.worker.succeeded.connect(self.success)
        self.worker.failed.connect(self.failure)
        self.worker.cancelled.connect(self.cancelled)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def update_progress(self, value, message):
        self.progress.setValue(value)
        self.status.setText(message)

    @staticmethod
    def format_duration(seconds):
        seconds = max(0, math.ceil(seconds))
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f'{hours}h {minutes:02}m {seconds:02}s' if hours else f'{minutes}m {seconds:02}s'

    def update_timing(self, elapsed, remaining):
        if self.progress.value() >= 100:
            self.time_estimate.setText(f'Completed in {self.format_duration(elapsed)}')
        else:
            self.time_estimate.setText(
                f'Estimated total: ~{self.format_duration(elapsed + remaining)}  ·  '
                f'Remaining: ~{self.format_duration(remaining)}  ·  Elapsed: {self.format_duration(elapsed)}')

    def success(self, path):
        self.last_output = path
        self.open_output.setEnabled(True)
        self.progress.setValue(100)
        self.status.setText(f'Video saved: {path}')

    def failure(self, message):
        self.time_estimate.setText('Time estimate stopped — export failed.')
        self.status.setText('Export failed. See the error message for details.')
        QMessageBox.critical(self, 'Export failed', message)

    def cancelled(self):
        self.time_estimate.setText('Time estimate stopped — export cancelled.')
        self.status.setText('Export cancelled. Temporary files have been removed.')
        self.progress.setValue(0)

    def finished(self):
        self.config.setEnabled(True)
        self.generate.setEnabled(True)
        self.test_generate.setEnabled(True)
        self.cancel.setEnabled(False)
        self.worker.deleteLater()
        self.worker = None

    def cancel_export(self):
        if self.worker:
            self.worker.cancel_event.set()
            self.cancel.setEnabled(False)
            self.status.setText('Cancelling export…')

    def open_video(self):
        if self.last_output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_output))

    def closeEvent(self, event):
        self.save_settings()
        if self.worker:
            self.cancel_export()
            self.status.setText('Cancelling export… Please close the window again when cancellation finishes.')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
