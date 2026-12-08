"""Oberfläche und Ablaufsteuerung; kein Torch-/Transformers-Code."""
from datetime import datetime
import time

import cv2
from PIL import Image
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout,
    QLabel, QMainWindow, QPlainTextEdit, QPushButton, QSplitter,
    QVBoxLayout, QWidget,
)

from camera import CameraScan, CameraStream
from config import VlmConfig
from workers import AnalysisJob, VlmWorker


class ImageView(QLabel):
    """Seitenverhältnis erhalten; QImage besitzt seinen eigenen Pixelpuffer."""
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self._pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 220)
        self.setStyleSheet("background: #17212b; color: #d7e1eb; border-radius: 6px;")

    def set_rgb(self, rgb):
        height, width, _ = rgb.shape
        qimage = QImage(rgb.data, width, height, rgb.strides[0],
                        QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimage)
        self._rescale()

    def reset(self, text):
        self._pixmap = None
        self.clear()
        self.setText(text)

    def _rescale(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class MainWindow(QMainWindow):
    def __init__(self, config: VlmConfig):
        super().__init__()
        self.config = config
        self.camera = None
        self.scanner = None
        self.vlm = None
        self.model_ready = False
        self.busy = False
        self.closing = False
        self.last_analyzed_frame = None
        self.last_sequence = -1
        self.pending_camera = None
        self.setWindowTitle("LFM3-VL-2B · Kamera und Bildbeschreibung")
        self.resize(1200, 780)
        self._build_ui()

        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(33)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self.preview_timer.start()
        self.close_timer = QTimer(self)
        self.close_timer.setInterval(100)
        self.close_timer.timeout.connect(self.finish_close)
        QTimer.singleShot(0, self.scan_cameras)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        header = QLabel("LFM3-VL-2B — Live-Kamera mit visueller Aufgabe")
        header.setStyleSheet("font-size: 21px; font-weight: 600; padding: 8px;")
        layout.addWidget(header)
        top = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(280)
        self.camera_combo.currentIndexChanged.connect(self.camera_selected)
        self.scan_button = QPushButton("Kameras suchen")
        self.scan_button.clicked.connect(self.scan_cameras)
        self.start_button = QPushButton("Kamera starten")
        self.start_button.clicked.connect(self.start_camera)
        self.stop_button = QPushButton("Kamera stoppen")
        self.stop_button.clicked.connect(self.stop_camera)
        top.addWidget(QLabel("Kamera:"))
        top.addWidget(self.camera_combo, 1)
        for button in (self.scan_button, self.start_button, self.stop_button):
            top.addWidget(button)
        layout.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Livebild"))
        self.preview = ImageView("Kamera auswählen und starten")
        left_layout.addWidget(self.preview, 3)
        self.camera_status = QLabel("Kamera ist gestoppt.")
        self.camera_status.setWordWrap(True)
        left_layout.addWidget(self.camera_status)
        left_layout.addWidget(QLabel("Zuletzt zur Analyse übergebenes Bild"))
        self.snapshot = ImageView("Noch keine Analyse")
        self.snapshot.setMinimumSize(200, 140)
        self.snapshot.setMaximumHeight(210)
        left_layout.addWidget(self.snapshot, 1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.load_button = QPushButton("VLM laden / herunterladen")
        self.load_button.clicked.connect(self.load_model)
        right_layout.addWidget(self.load_button)
        self.model_status = QLabel("Modell noch nicht geladen. Kamera kann unabhängig verwendet werden.")
        self.model_status.setWordWrap(True)
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        right_layout.addWidget(self.model_status)
        right_layout.addWidget(QLabel("Aufgabe für das VLM:"))
        self.task = QPlainTextEdit("Describe the image")
        self.task.setMaximumHeight(115)
        self.task.setPlaceholderText("Welche Aufgabe soll das Modell zum Bild bearbeiten?")
        right_layout.addWidget(self.task)

        controls = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("1 · Manuell (per Knopfdruck)", "manual")
        self.mode_combo.addItem("2 · Fortlaufend (ohne Pause)", "continuous")
        self.mode_combo.setToolTip(
            "Manuell: ein Bild je Klick. Fortlaufend: nach jeder Antwort sofort das nächste aktuelle Bild."
        )
        self.mode_combo.currentIndexChanged.connect(self.mode_changed)
        self.analyze_button = QPushButton("Jetzt analysieren")
        self.analyze_button.clicked.connect(self.analyze)
        controls.addWidget(QLabel("Modus:"))
        controls.addWidget(self.mode_combo, 1)
        controls.addWidget(self.analyze_button)
        right_layout.addLayout(controls)
        self.analysis_status = QLabel("Bereit, sobald Kamera und Modell gestartet sind.")
        self.analysis_status.setWordWrap(True)
        self.analysis_status.setTextFormat(Qt.TextFormat.PlainText)
        right_layout.addWidget(self.analysis_status)
        right_layout.addWidget(QLabel("VLM-Ausgabe:"))
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Hier erscheint die Antwort zum analysierten Einzelbild.")
        right_layout.addWidget(self.output, 1)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([600, 600])
        layout.addWidget(splitter, 1)
        self.update_controls()

    def update_controls(self):
        running = self.camera is not None
        scanning = self.scanner is not None
        enabled = not self.closing
        self.scan_button.setEnabled(enabled and not scanning and not running)
        self.start_button.setEnabled(enabled and not scanning and not running
                                     and self.camera_combo.currentData() is not None)
        self.stop_button.setEnabled(enabled and running)
        self.camera_combo.setEnabled(enabled and not scanning)
        self.load_button.setEnabled(enabled and self.vlm is None)
        self.mode_combo.setEnabled(enabled)
        self.analyze_button.setEnabled(enabled and running and self.model_ready and not self.busy
                                       and self.mode_combo.currentData() == "manual")

    @Slot(int)
    def mode_changed(self, index):
        self.update_controls()
        self.maybe_analyze()

    @Slot()
    def scan_cameras(self):
        if self.scanner is not None or self.camera is not None or self.closing:
            return
        self.camera_status.setText("Suche Kameras …")
        self.scanner = CameraScan()
        self.scanner.found.connect(self.cameras_found)
        self.scanner.error.connect(self.camera_status.setText)
        self.scanner.finished.connect(self.scan_finished)
        self.scanner.start()
        self.update_controls()

    @Slot(object)
    def cameras_found(self, cameras):
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for camera in cameras:
            self.camera_combo.addItem(camera.label, camera)
        self.camera_combo.blockSignals(False)
        self.camera_status.setText(
            f"{len(cameras)} Kameragerät(e) gefunden."
            if cameras else "Keine Kamera gefunden. Anschluss und Kameraberechtigung prüfen."
        )

    @Slot()
    def scan_finished(self):
        self.scanner.deleteLater()
        self.scanner = None
        self.update_controls()

    @Slot(int)
    def camera_selected(self, index):
        if self.camera is not None and not self.closing:
            self.pending_camera = self.camera_combo.currentData()
            self.camera.requestInterruption()
        self.update_controls()

    @Slot()
    def start_camera(self):
        selected = self.camera_combo.currentData()
        if self.camera is not None or selected is None or self.closing:
            return
        self.last_sequence = -1
        self.camera = CameraStream(selected)
        self.camera.error.connect(self.camera_status.setText)
        self.camera.opened.connect(self.camera_opened)
        self.camera.finished.connect(self.camera_finished)
        self.camera_status.setText("Kamera wird geöffnet …")
        self.camera.start()
        self.update_controls()

    @Slot(str)
    def camera_opened(self, label):
        self.camera_status.setText(f"Live: {label}")

    @Slot()
    def stop_camera(self):
        self.pending_camera = None
        if self.camera is not None:
            self.camera.requestInterruption()
            self.camera_status.setText("Kamera wird gestoppt …")

    @Slot()
    def camera_finished(self):
        self.camera.deleteLater()
        self.camera = None
        self.preview.reset("Kamera gestoppt")
        if self.camera_status.text() == "Kamera wird gestoppt …":
            self.camera_status.setText("Kamera gestoppt.")
        if self.pending_camera is not None and not self.closing:
            self.pending_camera = None
            self.start_camera()
        self.update_controls()

    @Slot()
    def refresh_preview(self):
        if self.camera is None or self.closing:
            return
        latest = self.camera.latest()
        if latest is not None:
            frame, stamp, sequence = latest
            if sequence != self.last_sequence:
                self.last_sequence = sequence
                self.preview.set_rgb(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                # Startet auch nach Modellladen/Kamerawechsel oder wenn nach einer
                # sehr schnellen Analyse erst jetzt ein neuer Frame verfügbar ist.
                self.maybe_analyze()

    @Slot()
    def load_model(self):
        if self.vlm is not None or self.closing:
            return
        self.model_status.setText("VLM wird geladen …")
        self.vlm = VlmWorker(self.config)
        self.vlm.status.connect(self.model_status.setText)
        self.vlm.ready.connect(self.model_loaded)
        self.vlm.result.connect(self.show_result)
        self.vlm.error.connect(self.model_error)
        self.vlm.completed.connect(self.analysis_completed)
        self.vlm.finished.connect(self.model_finished)
        self.vlm.start()
        self.update_controls()

    @Slot(str)
    def model_loaded(self, detail):
        self.model_ready = True
        self.model_status.setText(detail)
        self.update_controls()
        self.maybe_analyze()

    @Slot(str)
    def model_error(self, message):
        self.mode_combo.setCurrentIndex(0)
        self.analysis_status.setText(message + " Auf manuellen Modus gewechselt.")
        if not self.model_ready:
            self.model_status.setText("Modell konnte nicht geladen werden; erneutes Laden möglich.")

    @Slot()
    def model_finished(self):
        self.vlm.deleteLater()
        self.vlm = None
        self.model_ready = False
        self.busy = False
        self.update_controls()

    @Slot()
    def maybe_analyze(self):
        if (self.closing or self.mode_combo.currentData() != "continuous"
                or self.busy or self.camera is None or self.camera.isInterruptionRequested()):
            return
        latest = self.camera.latest()
        if latest is not None and (id(self.camera), latest[2]) != self.last_analyzed_frame:
            self.analyze()

    @Slot()
    def analyze(self):
        if (self.closing or self.busy or not self.model_ready
                or self.camera is None or self.vlm is None
                or self.camera.isInterruptionRequested()):
            return
        task = self.task.toPlainText().strip()
        if not task:
            self.analysis_status.setText("Bitte eine Aufgabe eingeben.")
            return
        latest = self.camera.latest()
        if latest is None:
            return
        frame, captured_at, sequence = latest
        if time.time() - captured_at > 2:
            self.analysis_status.setText("Warte auf ein frisches Kamerabild …")
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        job = AnalysisJob(Image.fromarray(rgb), task, captured_at, self.camera.camera.label)
        if self.vlm.submit(job):
            self.busy = True
            self.last_analyzed_frame = (id(self.camera), sequence)
            self.snapshot.set_rgb(rgb)
            self.analysis_status.setText("Bild wird analysiert … Livebild läuft weiter.")
            self.update_controls()

    @Slot(object, object)
    def show_result(self, job, result):
        stamp = datetime.fromtimestamp(job.captured_at).strftime("%H:%M:%S")
        self.output.setPlainText(
            f"Bild aufgenommen: {stamp}\nKamera: {job.camera_label}\n"
            f"Aufgabe: {job.task}\n\n{result.text}"
        )
        suffix = " · Tokenlimit erreicht, Antwort eventuell unvollständig" if result.truncated else ""
        self.analysis_status.setText(
            f"Analyse abgeschlossen: {result.elapsed:.1f} s · {result.tokens} Tokens{suffix}"
        )

    @Slot()
    def analysis_completed(self):
        self.busy = False
        self.update_controls()
        # Erst nach Rückkehr in den GUI-Eventloop weiterarbeiten. Es gibt keine
        # künstliche Pause und keinen Auftrag mit einem vorab gepufferten Bild.
        QTimer.singleShot(0, self.maybe_analyze)

    def closeEvent(self, event):
        workers = [worker for worker in (self.camera, self.scanner, self.vlm)
                   if worker is not None]
        if not any(worker.isRunning() for worker in workers):
            for worker in workers:
                worker.wait()
            event.accept()
            return
        event.ignore()
        if self.closing:
            return
        self.closing = True
        self.preview_timer.stop()
        self.mode_combo.setCurrentIndex(0)
        self.pending_camera = None
        if self.camera is not None:
            self.camera.requestInterruption()
        if self.scanner is not None:
            self.scanner.requestInterruption()
        if self.vlm is not None:
            self.vlm.stop()
        self.analysis_status.setText(
            "Beenden … laufende Generierung wird abgebrochen. "
            "Ein Modelldownload oder Kamera-Treiberaufruf muss zunächst zurückkehren."
        )
        self.update_controls()
        self.close_timer.start()

    @Slot()
    def finish_close(self):
        workers = (self.camera, self.scanner, self.vlm)
        if all(worker is None or not worker.isRunning() for worker in workers):
            self.close_timer.stop()
            self.close()
