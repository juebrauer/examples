"""PySide6-Oberfläche. Daten und Lernalgorithmus stehen in eigenen Modulen."""

import secrets

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QProgressBar, QSpinBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QVBoxLayout, QWidget,
)

from data import CLASS_NAMES, IMAGE_SIZE, box_iou, fingerprint, make_scene
from model import TrainingConfig, predict, train


class TrainingWorker(QThread):
    epoch_done = Signal(object)
    data_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

    def run(self):
        try:
            train(self.config, self.epoch_done.emit,
                  self.isInterruptionRequested, self.data_ready.emit)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class ImageView(QWidget):
    """Bild und Boxen verwenden dieselbe Skalierung, auch beim Fenster-Resize."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.scene = None
        self.class_id = 0
        self.predicted_box = None
        self.show_truth = True

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#e8edf2"))
        if self.scene is None:
            return
        side = min(self.width(), self.height()) - 36
        area = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        pixels = self.scene.image
        image = QImage(pixels.data, IMAGE_SIZE, IMAGE_SIZE, pixels.strides[0],
                       QImage.Format.Format_Grayscale8).copy()
        painter.drawImage(area, image)

        def draw_box(box, color, dashed=False):
            x1, y1, x2, y2 = box
            pen = QPen(QColor(color), 3)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(area.left() + x1 * side, area.top() + y1 * side,
                                   (x2 - x1) * side, (y2 - y1) * side))

        if self.show_truth and self.scene.present[self.class_id]:
            draw_box(self.scene.boxes[self.class_id], "#159447", dashed=True)
        if self.predicted_box is not None:
            draw_box(self.predicted_box, "#e34f20")


class DemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CNN: Objektlokalisierung mit Klassen-Anfrage")
        self.resize(1100, 800)
        self.model = None
        self.worker = None
        self.excluded_images = set()
        # Eigener Zufallsstrom: weder Trainings- noch Validierungs-Seed.
        self.test_rng = np.random.default_rng(secrets.randbits(128))

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        title = QLabel("Ein Bild + eine gewünschte Klasse → eine Bounding Box")
        title.setStyleSheet("font-size: 21px; font-weight: bold; padding: 8px;")
        layout.addWidget(title)
        description = QLabel(
            "Das CNN lernt Position, Größe und Form aus künstlichen 64 × 64-Bildern. "
            "Pro Klasse gibt es höchstens ein Objekt. Die Formen überdecken sich nicht. "
            "Training läuft im Hintergrund auf der CPU.")
        description.setWordWrap(True)
        layout.addWidget(description)

        controls = QHBoxLayout()
        self.samples = QSpinBox()
        self.samples.setRange(200, 20000)
        self.samples.setSingleStep(500)
        self.samples.setValue(2500)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 500)
        self.epochs.setValue(35)
        controls.addWidget(QLabel("Trainingsbilder:"))
        controls.addWidget(self.samples)
        controls.addWidget(QLabel("Epochen:"))
        controls.addWidget(self.epochs)
        self.start_button = QPushButton("Neues Modell trainieren")
        self.start_button.clicked.connect(self.start_training)
        controls.addWidget(self.start_button)
        self.stop_button = QPushButton("Training stoppen")
        self.stop_button.clicked.connect(self.stop_training)
        self.stop_button.setEnabled(False)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.setRange(0, self.epochs.value())
        layout.addWidget(self.progress)
        self.status = QLabel("Noch kein Modell trainiert. Starte zuerst das Training.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        body = QHBoxLayout()
        self.view = ImageView()
        body.addWidget(self.view, 3)
        panel = QVBoxLayout()
        form = QFormLayout()
        self.class_choice = QComboBox()
        self.class_choice.addItems(CLASS_NAMES)
        self.class_choice.currentIndexChanged.connect(self.update_prediction)
        form.addRow("Gesuchte Klasse:", self.class_choice)
        panel.addLayout(form)
        new_button = QPushButton("Neues, ungesehenes Testbild")
        new_button.clicked.connect(self.new_test_image)
        panel.addWidget(new_button)
        self.truth = QCheckBox("Tatsächliche Box anzeigen (grün gestrichelt)")
        self.truth.setChecked(True)
        self.truth.toggled.connect(self.update_prediction)
        panel.addWidget(self.truth)
        legend = QLabel("Orange: Modellvorhersage · Grün: tatsächliche Box")
        legend.setWordWrap(True)
        panel.addWidget(legend)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result.setStyleSheet("font-size: 15px; padding: 10px; background: #edf2f7;")
        panel.addWidget(self.result)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Epoche", "Train-Loss", "Val-IoU", "Val-Präsenz"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        panel.addWidget(self.table)
        explanation = QLabel(
            "Val-IoU: mittlere Box-Überlappung für vorhandene Objekte (höher ist besser), "
            "auch wenn das Modell sie als fehlend einstuft. Val-Präsenz: Anteil korrekter "
            "Vorhanden/Fehlt-Entscheidungen. 256 separate Validierungsbilder; "
            "die interaktiven Testbilder sind nochmals unabhängig.")
        explanation.setWordWrap(True)
        panel.addWidget(explanation)
        body.addLayout(panel, 3)
        layout.addLayout(body, 1)
        layout.addWidget(QLabel(
            "Koordinaten: Ursprung links oben; x nach rechts, y nach unten. "
            "x₂/y₂ sind exklusive Grenzen; Bildbereich 0 … 64. Präsenzschwelle: 0,5."))
        self.new_test_image()

    def new_test_image(self):
        while True:
            scene = make_scene(self.test_rng)
            if fingerprint(scene.image) not in self.excluded_images:
                self.view.scene = scene
                break
        self.update_prediction()

    def set_excluded_images(self, fingerprints):
        self.excluded_images = fingerprints
        if fingerprint(self.view.scene.image) in fingerprints:
            self.new_test_image()

    def start_training(self):
        self.model = None
        self.table.setRowCount(0)
        self.progress.setRange(0, self.epochs.value())
        self.progress.setValue(0)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.samples.setEnabled(False)
        self.epochs.setEnabled(False)
        self.status.setText("Erzeuge Trainingsdaten und trainiere ein neues CNN …")
        self.update_prediction()
        config = TrainingConfig(epochs=self.epochs.value(), samples=self.samples.value())
        self.worker = TrainingWorker(config, self)
        self.worker.epoch_done.connect(self.on_epoch)
        self.worker.data_ready.connect(self.set_excluded_images)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def stop_training(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.stop_button.setEnabled(False)
            self.status.setText("Training wird gestoppt; letzter fertiger Stand bleibt verfügbar.")

    def on_epoch(self, metrics):
        self.model = metrics["model"]
        epoch = metrics["epoch"]
        self.progress.setValue(epoch)
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [str(epoch), f'{metrics["loss"]:.4f}',
                  f'{metrics["iou"]:.1%}', f'{metrics["presence_accuracy"]:.1%}']
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.scrollToBottom()
        self.status.setText(f"Epoche {epoch} abgeschlossen. Testen ist schon während des Trainings möglich.")
        self.update_prediction()

    def on_error(self, message):
        self.status.setText("Fehler beim Training: " + message)

    def on_finished(self):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.samples.setEnabled(True)
        self.epochs.setEnabled(True)
        if not self.status.text().startswith("Fehler"):
            self.status.setText(
                f"Training beendet. {self.progress.value()} Epochen abgeschlossen. "
                "Erzeuge neue Testbilder oder ändere die gesuchte Klasse.")
        self.worker.deleteLater()
        self.worker = None

    def update_prediction(self, *_):
        class_id = self.class_choice.currentIndex()
        self.view.class_id = class_id
        self.view.show_truth = self.truth.isChecked()
        self.view.predicted_box = None
        scene = self.view.scene
        if scene is None:
            return

        def coordinates(box):
            return "(" + ", ".join(f"{v * IMAGE_SIZE:.1f}" for v in box) + ")"

        if scene.present[class_id]:
            text = "Tatsächlich: " + coordinates(scene.boxes[class_id])
        else:
            text = "Tatsächlich: gesuchte Klasse fehlt."
        if self.model is None:
            text = "Vorhersage: noch kein trainiertes Modell.\n\n" + text
        else:
            box, confidence = predict(self.model, scene.image, class_id)
            prediction = "Vorhersage: " + coordinates(box)
            if confidence >= 0.5:
                self.view.predicted_box = box
            else:
                prediction = "Vorhersage: gesuchte Klasse fehlt.\nBox-Ausgabe (ausgeblendet): " + coordinates(box)
            text = f"{prediction}\nPräsenzwert: {confidence:.1%}\n\n{text}"
            if scene.present[class_id]:
                text += f"\nBox-IoU: {box_iou(box, scene.boxes[class_id]):.1%}"
        self.result.setText(text)
        self.view.update()

    def closeEvent(self, event):
        # Das Fenster darf den noch laufenden QThread nicht zerstören.
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()
        event.accept()
