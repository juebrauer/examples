"""Integrationstests: echte Qt-Threads, synthetische Kamera und Fake-VLM."""
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

import camera
import ui
from config import VlmConfig
from vlm import VlmResult
from workers import VlmWorker


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


def until(app, predicate, timeout=4):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("Zeitlimit beim Warten auf Qt-Worker überschritten")


class Capture:
    def __init__(self):
        self.released = False
        self.fail = False
        self.color = (10, 20, 230)

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def read(self):
        # BGR: im Modell muss daraus RGB=(230, 20, 10) werden.
        frame = np.empty((48, 64, 3), dtype=np.uint8)
        frame[:] = self.color
        return not self.fail, frame

    def release(self):
        self.released = True


class Backend:
    def __init__(self, config):
        self.jobs = []
        self.active = 0
        self.peak = 0
        self.hold = False
        self.release_count = 0
        self.fail = False
        self.cancelled = False

    def load(self, status):
        status("Fake-Modell wird geladen")
        return "Fake-VLM bereit"

    def describe(self, image, task, cancel):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.jobs.append((image.copy(), task))
        try:
            if self.fail:
                raise RuntimeError("Simulierter Analysefehler")
            while self.hold and len(self.jobs) > self.release_count and not cancel.is_set():
                time.sleep(0.005)
            if cancel.is_set():
                self.cancelled = True
                raise InterruptedError()
            return VlmResult("A red test image.", 0.02, 6, False)
        finally:
            self.active -= 1


@pytest.fixture
def demo(app, monkeypatch):
    captures = []
    backend = Backend(VlmConfig())

    def open_camera(source):
        capture = Capture()
        captures.append(capture)
        return capture

    monkeypatch.setattr(camera, "open_camera", open_camera)
    # Keine echte Gerätesuche in dieser Testsuite.
    monkeypatch.setattr(ui.MainWindow, "scan_cameras", lambda self: None)
    monkeypatch.setattr(ui, "VlmWorker", lambda config: VlmWorker(config, lambda _: backend))
    window = ui.MainWindow(VlmConfig())
    window.camera_combo.addItem("Testkamera", camera.CameraInfo(0, "Testkamera"))
    window.show()
    app.processEvents()
    try:
        yield window, backend, captures
    finally:
        window.close()
        until(app, lambda: not window.isVisible())
        app.processEvents()


def start(app, window):
    window.start_camera()
    window.load_model()
    until(app, lambda: window.model_ready and window.camera.latest() is not None)


def test_image_task_result_and_camera_release(app, demo):
    window, backend, captures = demo
    start(app, window)
    window.task.setPlainText("Name the color")
    window.analyze()
    until(app, lambda: "A red test image." in window.output.toPlainText() and not window.busy)
    image, task = backend.jobs[0]
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (230, 20, 10)
    assert task == "Name the color"
    assert "Aufgabe: Name the color" in window.output.toPlainText()
    assert "Kamera: Testkamera" in window.output.toPlainText()
    assert window.snapshot._pixmap is not None
    window.stop_camera()
    until(app, lambda: window.camera is None)
    assert captures[0].released


def test_slow_analysis_never_queues_old_frames_and_close_cancels(app, demo):
    window, backend, captures = demo
    backend.hold = True
    start(app, window)
    window.mode_combo.setCurrentIndex(1)
    window.maybe_analyze()
    until(app, lambda: len(backend.jobs) == 1)
    for _ in range(20):
        window.maybe_analyze()
        window.analyze()
        app.processEvents()
    assert len(backend.jobs) == 1
    assert backend.peak == 1
    window.close()
    until(app, lambda: not window.isVisible())
    assert backend.cancelled
    assert captures[0].released


def test_error_pauses_automation_and_allows_retry(app, demo):
    window, backend, captures = demo
    start(app, window)
    backend.fail = True
    window.mode_combo.setCurrentIndex(1)
    window.analyze()
    until(app, lambda: not window.busy and "Simulierter Analysefehler" in window.analysis_status.text())
    assert window.mode_combo.currentData() == "manual"
    backend.fail = False
    window.analyze()
    until(app, lambda: "A red test image." in window.output.toPlainText())
    assert len(backend.jobs) == 2


def test_camera_read_failure_releases_device(app, monkeypatch):
    capture = Capture()
    capture.fail = True
    monkeypatch.setattr(camera, "open_camera", lambda source: capture)
    worker = camera.CameraStream(camera.CameraInfo(0, "Defekte Testkamera"))
    errors = []
    worker.error.connect(errors.append)
    worker.start()
    until(app, lambda: not worker.isRunning())
    worker.wait()
    app.processEvents()
    assert capture.released
    assert worker.latest() is None
    assert errors and "Kein Kamerabild" in errors[0]


def test_failed_model_load_can_be_retried(app, demo):
    window, backend, _ = demo
    def fail(status):
        raise RuntimeError("Simulierter Downloadfehler")
    backend.load = fail
    window.load_model()
    until(app, lambda: window.vlm is None)
    assert window.load_button.isEnabled()
    assert not window.model_ready
    assert "Simulierter Downloadfehler" in window.analysis_status.text()


def test_continuous_mode_immediately_uses_current_frame_and_task(app, demo):
    window, backend, captures = demo
    backend.hold = True
    start(app, window)
    window.mode_combo.setCurrentIndex(1)
    until(app, lambda: len(backend.jobs) == 1)
    assert not window.analyze_button.isEnabled()
    # Während der ersten Inferenz ändern sich Kamerabild und Aufgabe.
    captures[0].color = (30, 200, 40)
    window.task.setPlainText("Count objects")
    until(app, lambda: tuple(window.camera.latest()[0][0, 0]) == (30, 200, 40))
    backend.release_count = 1
    # Die zweite Analyse muss ohne Warteintervall starten. Sie bleibt im Fake-VLM
    # blockiert, damit wir den übergebenen Frame deterministisch prüfen können.
    until(app, lambda: len(backend.jobs) == 2, timeout=1)
    assert backend.jobs[1][1] == "Count objects"
    assert backend.jobs[1][0].getpixel((0, 0)) == (40, 200, 30)
    assert backend.peak == 1


def test_manual_mode_requires_each_button_click(app, demo):
    window, backend, _ = demo
    start(app, window)
    assert window.mode_combo.currentData() == "manual"
    assert window.analyze_button.isEnabled()
    for _ in range(10):
        window.maybe_analyze()
        window.refresh_preview()
        app.processEvents()
    assert backend.jobs == []
    window.analyze_button.click()
    until(app, lambda: len(backend.jobs) == 1 and not window.busy)
    for _ in range(10):
        window.maybe_analyze()
        window.refresh_preview()
        app.processEvents()
    assert len(backend.jobs) == 1
    window.analyze_button.click()
    until(app, lambda: len(backend.jobs) == 2 and not window.busy)


def test_switch_to_manual_finishes_current_job_without_starting_another(app, demo):
    window, backend, _ = demo
    backend.hold = True
    start(app, window)
    window.mode_combo.setCurrentIndex(1)
    until(app, lambda: len(backend.jobs) == 1)
    window.mode_combo.setCurrentIndex(0)
    backend.release_count = 1
    until(app, lambda: not window.busy)
    for _ in range(10):
        window.refresh_preview()
        window.maybe_analyze()
        app.processEvents()
    assert len(backend.jobs) == 1
    assert window.analyze_button.isEnabled()


def test_camera_switch_releases_old_capture(app, demo):
    window, _, captures = demo
    window.camera_combo.addItem("Zweite Kamera", camera.CameraInfo(1, "Zweite Kamera"))
    window.start_camera()
    until(app, lambda: window.camera.latest() is not None)
    window.camera_combo.setCurrentIndex(1)
    until(app, lambda: len(captures) == 2 and window.camera.latest() is not None)
    assert captures[0].released
    assert window.camera.camera.label == "Zweite Kamera"
