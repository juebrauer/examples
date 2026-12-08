"""Qt-Adapter für das synchrone VLM: ein Worker, maximal ein Auftrag."""
from dataclasses import dataclass
from queue import Queue, Empty, Full
from threading import Event

from PIL import Image
from PySide6.QtCore import QThread, Signal

from config import VlmConfig
from vlm import LiquidVlm


@dataclass(frozen=True)
class AnalysisJob:
    image: Image.Image
    task: str
    captured_at: float
    camera_label: str


class VlmWorker(QThread):
    status = Signal(str)
    ready = Signal(str)
    result = Signal(object, object)
    error = Signal(str)
    completed = Signal()

    def __init__(self, config: VlmConfig, backend_factory=LiquidVlm):
        super().__init__()
        self.config = config
        self.backend_factory = backend_factory
        self._jobs = Queue(maxsize=1)
        self._stop = Event()

    def submit(self, job: AnalysisJob) -> bool:
        if self._stop.is_set():
            return False
        try:
            self._jobs.put_nowait(job)
            return True
        except Full:
            return False

    def stop(self):
        # Direkt aufrufbar: Event ist threadsicher, kein blockierter Qt-Slot nötig.
        self._stop.set()

    def run(self):
        try:
            backend = self.backend_factory(self.config)
            detail = backend.load(self.status.emit)
            if self._stop.is_set():
                return
            self.ready.emit(detail)
            while not self._stop.is_set():
                try:
                    job = self._jobs.get(timeout=0.2)
                except Empty:
                    continue
                try:
                    if not self._stop.is_set():
                        result = backend.describe(job.image, job.task, self._stop)
                        if not self._stop.is_set():
                            self.result.emit(job, result)
                except InterruptedError:
                    pass
                except Exception as exc:
                    self.error.emit(f"Analyse: {type(exc).__name__}: {exc}")
                finally:
                    self.completed.emit()
        except Exception as exc:
            self.error.emit(f"Modell laden: {type(exc).__name__}: {exc}")
