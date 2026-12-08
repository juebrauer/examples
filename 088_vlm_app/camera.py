"""OpenCV-Kamera im Hintergrund, mit genau einem aktuellen Frame im Puffer."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
import sys
import time

import cv2
from PySide6.QtCore import QThread, Signal


@dataclass(frozen=True)
class CameraInfo:
    source: int | str
    label: str


def open_camera(source):
    if sys.platform.startswith("linux"):
        backend = cv2.CAP_V4L2
    elif sys.platform == "win32":
        backend = cv2.CAP_DSHOW
    else:
        backend = cv2.CAP_ANY
    return cv2.VideoCapture(source, backend)


class CameraScan(QThread):
    found = Signal(object)
    error = Signal(str)

    def run(self):
        try:
            cameras = []
            if sys.platform.startswith("linux"):
                # Gerätepfade statt fragiler Zuordnung zwischen Qt- und OpenCV-Indizes.
                for path in sorted(Path("/dev").glob("video*")):
                    if self.isInterruptionRequested():
                        return
                    name_path = Path("/sys/class/video4linux") / path.name / "name"
                    name = name_path.read_text().strip() if name_path.exists() else "Kamera"
                    cameras.append(CameraInfo(str(path), f"{name} ({path})"))
            else:
                # OpenCV hat keine plattformübergreifende Geräteauflistung.
                for index in range(6):
                    if self.isInterruptionRequested():
                        return
                    cap = open_camera(index)
                    try:
                        if cap.isOpened():
                            ok, _ = cap.read()
                            if ok:
                                cameras.append(CameraInfo(index, f"Kamera {index}"))
                    finally:
                        cap.release()
            self.found.emit(cameras)
        except Exception as exc:
            self.error.emit(f"Kamerasuche: {exc}")


class CameraStream(QThread):
    error = Signal(str)
    opened = Signal(str)

    def __init__(self, camera: CameraInfo):
        super().__init__()
        self.camera = camera
        self._lock = Lock()
        self._latest = None

    def latest(self):
        """Kopie verhindert, dass Aufnahme und GUI denselben Speicher verändern."""
        with self._lock:
            if self._latest is None:
                return None
            frame, stamp, sequence = self._latest
            return frame.copy(), stamp, sequence

    def run(self):
        cap = None
        try:
            cap = open_camera(self.camera.source)
            if not cap.isOpened():
                raise RuntimeError("Gerät kann nicht geöffnet werden (belegt oder keine Bildkamera).")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Backend darf diesen Hinweis ignorieren.
            self.opened.emit(self.camera.label)
            sequence = 0
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Kein Kamerabild empfangen. Verbindung prüfen.")
                sequence += 1
                with self._lock:
                    self._latest = (frame, time.time(), sequence)
                self.msleep(5)
        except Exception as exc:
            self.error.emit(f"Kamera: {exc}")
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._latest = None
