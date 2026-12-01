"""PySide6-Oberfläche und Zeichnen. Der Lernalgorithmus steht in ff_model.py."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QMainWindow, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from data import BOUNDS, CLASS_NAMES, make_dataset
from ff_model import ForwardForward


BLUE = QColor("#2474bd")
ORANGE = QColor("#df7a19")
COLORS = (BLUE, ORANGE)


class Plane(QWidget):
    """Punkte und optional eine NumPy-berechnete Entscheidungsfläche."""

    selected = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 260)
        self.x = np.empty((0, 2))
        self.y = np.empty(0, dtype=int)
        self.prediction = None
        self.background = None
        self.point = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def area(self):
        return QRectF(46, 14, self.width() - 62, self.height() - 54)

    def position(self, x, y):
        xmin, xmax, ymin, ymax = BOUNDS
        r = self.area()
        return QPointF(r.left() + (x - xmin) / (xmax - xmin) * r.width(),
                       r.bottom() - (y - ymin) / (ymax - ymin) * r.height())

    def set_surface(self, prediction):
        # Zeile 0 des Bildes liegt oben, also bei großem y.
        rgb = np.array([[222, 237, 250], [255, 232, 209]], dtype=np.uint8)[prediction]
        rgb = np.ascontiguousarray(rgb)
        self.background = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                                 rgb.strides[0], QImage.Format.Format_RGB888).copy()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.area()
        p.fillRect(r, QColor("#f9fbfe"))
        if self.background is not None:
            p.drawImage(r, self.background)
        for x in (-1, 0, 1, 2):
            a, b = self.position(x, BOUNDS[2]), self.position(x, BOUNDS[3])
            p.setPen(QPen(QColor("#d7dee7"), 1))
            p.drawLine(a, b)
            p.setPen(QColor("#425169"))
            p.drawText(QRectF(a.x() - 18, r.bottom() + 4, 36, 20),
                       Qt.AlignmentFlag.AlignCenter, str(x))
        for y in (-1, 0, 1):
            a, b = self.position(BOUNDS[0], y), self.position(BOUNDS[1], y)
            p.setPen(QPen(QColor("#d7dee7"), 1))
            p.drawLine(a, b)
            p.setPen(QColor("#425169"))
            p.drawText(QRectF(1, a.y() - 10, 36, 20),
                       Qt.AlignmentFlag.AlignRight, str(y))
        p.setClipRect(r)
        for i, (x, y) in enumerate(self.x):
            point = self.position(x, y)
            wrong = self.prediction is not None and self.prediction[i] != self.y[i]
            p.setPen(QPen(QColor("#bc2039") if wrong else QColor("white"), 2 if wrong else 0.6))
            p.setBrush(COLORS[self.y[i]])
            p.drawEllipse(point, 3.6, 3.6)
        if self.point is not None:
            point = self.position(*self.point)
            p.setPen(QPen(QColor("#15263d"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(point, 8, 8)
            p.drawLine(point + QPointF(-12, 0), point + QPointF(12, 0))
            p.drawLine(point + QPointF(0, -12), point + QPointF(0, 12))
        p.setClipping(False)
        p.setPen(QColor("#425169"))
        p.drawRect(r)
        p.drawText(QRectF(r.center().x() - 40, self.height() - 22, 80, 20),
                   Qt.AlignmentFlag.AlignCenter, "Merkmal x₁")
        p.drawText(4, 12, "x₂")

    def mousePressEvent(self, event):
        r, pos = self.area(), event.position()
        if event.button() == Qt.MouseButton.LeftButton and r.contains(pos):
            xmin, xmax, ymin, ymax = BOUNDS
            self.selected.emit(xmin + (pos.x() - r.left()) / r.width() * (xmax - xmin),
                               ymax - (pos.y() - r.top()) / r.height() * (ymax - ymin))


class LearningCurve(QWidget):
    def __init__(self):
        super().__init__()
        self.history = []
        self.setMinimumSize(300, 160)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(44, 16, self.width() - 62, self.height() - 52)
        p.fillRect(r, QColor("#f9fbfe"))
        for value in (0, 0.5, 1):
            y = r.bottom() - value * r.height()
            pen = QPen(QColor("#bdc6d3"), 1)
            if value == 0.5:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor("#425169"))
            p.drawText(QRectF(0, y - 10, 38, 20), Qt.AlignmentFlag.AlignRight,
                       f"{value:.0%}")
        max_epoch = max(50, self.history[-1][0]) if self.history else 50
        for column, color in ((1, QColor("#79919e")), (2, BLUE)):
            points = [QPointF(r.left() + e / max_epoch * r.width(),
                              r.bottom() - row[column] * r.height())
                      for row in self.history for e in [row[0]]]
            p.setPen(QPen(color, 2))
            for a, b in zip(points, points[1:]):
                p.drawLine(a, b)
            if points:
                p.drawEllipse(points[-1], 2.5, 2.5)
        p.setPen(QColor("#425169"))
        p.drawText(QRectF(r.left(), r.bottom() + 7, r.width(), 23),
                   Qt.AlignmentFlag.AlignCenter, f"Epoche 0 → {max_epoch}")


def wrapped(text):
    label = QLabel(text)
    label.setWordWrap(True)
    return label


class DemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Forward-Forward · Lernen ohne globale Backpropagation")
        self.resize(1380, 960)
        self.setStyleSheet("""
            QMainWindow { background: #eef2f7; }
            QLabel { color: #23354d; }
            QGroupBox { background: white; border: 1px solid #d5deea;
                        border-radius: 7px; margin-top: 12px; padding: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
            QPushButton { padding: 7px 13px; }
            QTableWidget { border: 1px solid #d5deea; }
        """)
        self.data = make_dataset()
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.advance)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        title = QLabel("Forward-Forward: Welcher Halbmond gehört zu diesem Punkt?")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(wrapped(
            "Aufgabe: Aus den Koordinaten (x₁, x₂) die Klasse 0 oder 1 bestimmen. "
            "500 Trainingspunkte zum Lernen · 300 separate Testpunkte zur Messung · "
            "Zufallsniveau bei ausgewogenen Klassen: 50 %."))

        controls = QHBoxLayout()
        self.run_button = QPushButton("▶ Training starten")
        self.run_button.clicked.connect(self.toggle_training)
        self.step_button = QPushButton("1 Epoche")
        self.step_button.clicked.connect(self.single_step)
        reset = QPushButton("Zurücksetzen")
        reset.clicked.connect(self.reset)
        self.lr = QDoubleSpinBox()
        self.lr.setRange(0.01, 0.30)
        self.lr.setSingleStep(0.01)
        self.lr.setValue(0.20)
        self.limit = QSpinBox()
        self.limit.setRange(1, 3000)
        self.limit.setValue(800)
        self.limit.setSingleStep(100)
        self.selection = QComboBox()
        self.selection.addItems(["Testpunkte", "Trainingspunkte"])
        self.selection.currentIndexChanged.connect(lambda: self.refresh(record=False))
        for w in (self.run_button, self.step_button, reset, QLabel("Lernrate"), self.lr,
                  QLabel("Stopp bei Epoche"), self.limit, self.selection):
            controls.addWidget(w)
        controls.addStretch()
        layout.addLayout(controls)
        layout.addWidget(wrapped(
            "Lernweg: Punkt + richtiges Label → Goodness erhöhen; "
            "derselbe Punkt + falsches Label → Goodness senken. "
            "Jede Schicht lernt lokal: 4 Eingaben → 32 ReLU → 32 ReLU. "
            "Vor jeder Schicht wird der Eingabevektor auf Länge 1 normiert."))
        self.metrics = QLabel()
        self.metrics.setStyleSheet("font-size: 17px; font-weight: bold; padding: 6px;")
        layout.addWidget(self.metrics)

        plots = QHBoxLayout()
        self.task_plot, self.model_plot = Plane(), Plane()
        for name, plot, caption in (
            ("1 · Die Aufgabe: wahre Klassen", self.task_plot,
             "Blau = Klasse 0 · Orange = Klasse 1. Klicke einen Punkt an."),
            ("2 · Das Modell: gelernte Entscheidungsfläche", self.model_plot,
             "Fläche = Vorhersage · Punkte = Wahrheit · roter Rand = Fehler."),
        ):
            group = QGroupBox(name)
            box = QVBoxLayout(group)
            box.addWidget(plot, 1)
            box.addWidget(wrapped(caption))
            plots.addWidget(group, 1)
            plot.selected.connect(self.select_point)
        layout.addLayout(plots, 3)

        bottom = QHBoxLayout()
        curve_group = QGroupBox("3 · Klassifikationsleistung während des Lernens")
        box = QVBoxLayout(curve_group)
        self.curve = LearningCurve()
        box.addWidget(self.curve, 1)
        box.addWidget(wrapped("Blau: Testgenauigkeit · Grau: Trainingsgenauigkeit · "
                              "gestrichelt: 50 %. Testdaten verändern keine Gewichte."))
        self.confusion = QLabel()
        box.addWidget(self.confusion)
        self.local_stats = wrapped("")
        box.addWidget(self.local_stats)
        bottom.addWidget(curve_group, 1)

        point_group = QGroupBox("4 · Vorhersage zum angeklickten Punkt")
        box = QVBoxLayout(point_group)
        self.point_label = wrapped("")
        box.addWidget(self.point_label)
        self.table = QTableWidget(3, 3)
        self.table.setHorizontalHeaderLabels(["Goodness", "Label 0", "Label 1"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setMaximumHeight(135)
        box.addWidget(self.table)
        self.point_result = wrapped("")
        box.addWidget(self.point_result)
        box.addWidget(wrapped("Für die Vorhersage beide Labels ausprobieren. "
                              "Die größere Summe gewinnt. Goodness ist eine Bewertung, "
                              "keine Wahrscheinlichkeit. Für frei gewählte Punkte "
                              "ist die wahre Klasse unbekannt."))
        bottom.addWidget(point_group, 1)
        layout.addLayout(bottom, 2)

        # Ein festes Gitter nur zur Darstellung; niemals Trainingsdaten.
        gx = np.linspace(BOUNDS[0], BOUNDS[1], 120)
        gy = np.linspace(BOUNDS[3], BOUNDS[2], 80)
        xx, yy = np.meshgrid(gx, gy)
        self.grid = np.column_stack((xx.ravel(), yy.ravel()))
        self.reset()

    def reset(self):
        self.timer.stop()
        self.run_button.setText("▶ Training starten")
        self.step_button.setEnabled(True)
        self.model = ForwardForward()
        self.curve.history = []
        self.point = self.data.test_x[0].copy()
        self.refresh()

    def toggle_training(self):
        if self.timer.isActive():
            self.timer.stop()
        elif self.model.epoch < self.limit.value():
            self.timer.start()
        self.run_button.setText("Ⅱ Pause" if self.timer.isActive() else "▶ Training starten")
        self.step_button.setEnabled(not self.timer.isActive())

    def single_step(self):
        if self.model.epoch < self.limit.value():
            self.model.train_epoch(self.data.train_x, self.data.train_y, self.lr.value())
            self.refresh()

    def advance(self):
        for _ in range(min(5, max(0, self.limit.value() - self.model.epoch))):
            self.model.train_epoch(self.data.train_x, self.data.train_y, self.lr.value())
        self.refresh()
        if self.model.epoch >= self.limit.value():
            self.timer.stop()
            self.run_button.setText("▶ Training starten")
            self.step_button.setEnabled(True)

    def select_point(self, x, y):
        self.point = np.array([x, y])
        self.update_point()

    def update_point(self):
        for plot in (self.task_plot, self.model_plot):
            plot.point = self.point
            plot.update()
        g = self.model.layer_goodness(self.point[None])[0]
        scores = g.sum(axis=1)
        winner = int(scores.argmax())
        self.point_label.setText(f"Koordinaten: x₁ = {self.point[0]:.2f}, x₂ = {self.point[1]:.2f}")
        for row, name in enumerate(("Schicht 1: Σh²", "Schicht 2: Σh²", "Summe")):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            values = g[:, row] if row < 2 else scores
            for label in (0, 1):
                item = QTableWidgetItem(f"{values[label]:.3f}")
                if label == winner:
                    item.setBackground(QColor("#e1f1e7"))
                self.table.setItem(row, label + 1, item)
        self.point_result.setText(f"Vorhersage: {CLASS_NAMES[winner]} · "
                                  f"Vorsprung der Summe: {abs(scores[0] - scores[1]):.3f}")

    def refresh(self, record=True):
        train = self.model.evaluate(self.data.train_x, self.data.train_y)
        test = self.model.evaluate(self.data.test_x, self.data.test_y)
        if record:
            self.curve.history.append((self.model.epoch, train['accuracy'], test['accuracy']))
        self.metrics.setText(
            f"Epoche {self.model.epoch}   |   Training: {train['accuracy']:.1%}   |   "
            f"Test: {test['accuracy']:.1%} ({np.trace(test['confusion'])}/300 richtig)")
        c = test['confusion']
        self.confusion.setText(
            f"Test: Wahr 0 → vorhergesagt 0: {c[0,0]} / 1: {c[0,1]}     "
            f"Wahr 1 → vorhergesagt 0: {c[1,0]} / 1: {c[1,1]}")
        self.local_stats.setText(
            "Training: mittlere Goodness richtig / falsch (Ziel: über / unter θ = 2): "
            + " · ".join(f"Schicht {i+1}: {p:.2f} / {n:.2f}"
                          for i, (p, n) in enumerate(zip(train['positive'], train['negative']))))
        if self.selection.currentIndex() == 0:
            x, y = self.data.test_x, self.data.test_y
        else:
            x, y = self.data.train_x, self.data.train_y
        for plot in (self.task_plot, self.model_plot):
            plot.x, plot.y = x, y
        self.model_plot.prediction = self.model.predict(x)
        self.model_plot.set_surface(self.model.predict(self.grid).reshape(80, 120))
        self.curve.update()
        self.update_point()
