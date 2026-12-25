"""Run: QT_QPA_PLATFORM=offscreen python3 -m unittest -v test_credits"""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PySide6.QtGui import QColor, QFontMetricsF
from PySide6.QtWidgets import QApplication

from main import ExportWorker, MainWindow
from render import Cancelled, CreditRoll, FPS, Settings, export_video, load_settings, save_settings

APP = QApplication.instance() or QApplication([])


def vertical_centroid(pixels, stride, height):
    weights = [sum(pixels[y * stride:(y + 1) * stride]) for y in range(height)]
    return sum(y * value for y, value in enumerate(weights)) / sum(weights)


class CreditsTests(unittest.TestCase):
    def test_fractional_motion_never_stalls_or_jumps_a_whole_pixel(self):
        # Regression: drawText produced [1, 0, 0, 0, 1, ...] pixel steps here.
        for speed, size in ((6, 16), (18, 32), (12.5, 64), (80, 32)):
            with self.subTest(speed=speed, size=size):
                roll = CreditRoll(Settings(text="Smooth scrolling", speed=speed,
                                           font_size=size, foreground="#ffffff"))
                start = 1 + 360 / speed
                positions = []
                for i in range(20):
                    frame = roll.frame(start + i / FPS)
                    positions.append(vertical_centroid(frame.constBits(),
                                                       frame.bytesPerLine(), frame.height()))
                for previous, current in zip(positions, positions[1:]):
                    self.assertAlmostEqual(previous - current, speed / FPS, delta=.04)

    def test_settings_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            self.assertEqual(load_settings(path), Settings())
            settings = Settings(text="Grüße — 映画", output=str(Path(folder) / "film.mp4"))
            save_settings(path, settings)
            self.assertEqual(load_settings(path), settings)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            path.write_text('{"speed": 0}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_layout_wraps_and_scrolls_offscreen(self):
        roll = CreditRoll(Settings(text="# CAST\nRole | " + "W" * 200 + "\nGrüße"))
        for item in roll.items:
            self.assertLessEqual(QFontMetricsF(item.font).horizontalAdvance(item.text),
                                 item.rect.width() + .01)
        background = QColor(roll.settings.background)
        for second in (0, roll.duration):
            image = roll.frame(second)
            self.assertTrue(all(image.pixelColor(x, y) == background
                                for x in range(0, 1280, 10) for y in range(0, 720, 10)))
        image = roll.frame(1 + 360 / roll.settings.speed)
        self.assertTrue(any(image.pixelColor(x, y) != background
                            for x in range(1280) for y in range(350, 390)))

    def test_interface_restores_all_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            window = MainWindow(path)
            window.text.setPlainText("# THANK YOU\nGrüße!")
            window.output.setText(str(Path(folder) / "result.mp4"))
            window.speed.setValue(12.5)
            window.font_size.setValue(40)
            window.settings.foreground = "#ffffff"
            window.close()
            restored = MainWindow(path)
            self.assertEqual(restored.text.toPlainText(), "# THANK YOU\nGrüße!")
            self.assertEqual(restored.speed.value(), 12.5)
            self.assertEqual(restored.font_size.value(), 40)
            self.assertEqual(restored.settings.foreground, "#ffffff")
            restored.slider.setValue(5000)
            self.assertAlmostEqual(restored.preview.seconds, restored.preview.roll.duration / 2)
            restored.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_actual_threaded_mp4_export(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "test.mp4"
            # Fast scroll keeps the integration test short; GUI defaults to 18 px/s.
            settings = Settings(text="# CREDITS\nGrüße!", speed=1200, output=str(output))
            worker = ExportWorker(settings)
            results, progress = [], []
            worker.result.connect(lambda kind, message: results.append((kind, message)))
            worker.progress.connect(progress.append)
            worker.start()
            deadline = time.monotonic() + 60
            while worker.isRunning() and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(.01)
            if worker.isRunning():
                worker.cancelled.set()
                worker.wait()
                self.fail("Export timed out")
            APP.processEvents()
            self.assertEqual(results[0][0], "success", results)
            self.assertEqual(progress[-1], 100)
            metadata = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(output)]))
            video = metadata["streams"][0]
            self.assertEqual((video["width"], video["height"]), (1280, 720))
            self.assertEqual(video["codec_name"], "h264")
            self.assertEqual(video["pix_fmt"], "yuv420p")
            self.assertEqual(video["r_frame_rate"], "60/1")
            self.assertAlmostEqual(float(metadata["format"]["duration"]),
                                   CreditRoll(settings).frame_count / FPS, delta=.04)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_encoded_slow_scroll_keeps_fractional_motion_and_regular_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "smooth.mp4"
            settings = Settings(text="Smooth scrolling", speed=18, foreground="#ffffff",
                                output=str(output))
            roll = CreditRoll(settings)
            # Export a half-second excerpt with fully visible text, using the real encoder.
            source_frame = roll.frame
            roll.frame = lambda seconds: source_frame(21 + seconds)
            roll.frame_count = 30
            with patch("render.CreditRoll", return_value=roll):
                export_video(settings, threading.Event())
            decoded = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo",
                "-pix_fmt", "gray", "pipe:1"])
            frame_size = 1280 * 720
            self.assertEqual(len(decoded), roll.frame_count * frame_size)
            pixels = memoryview(decoded)
            positions = [vertical_centroid(pixels[i:i + frame_size], 1280, 720)
                         for i in range(0, len(decoded), frame_size)]
            for previous, current in zip(positions, positions[1:]):
                self.assertAlmostEqual(previous - current, settings.speed / FPS, delta=.06)
            timestamps = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(output)]))
            times = [float(frame["best_effort_timestamp_time"]) for frame in timestamps["frames"]]
            self.assertEqual(len(times), roll.frame_count)
            for previous, current in zip(times, times[1:]):
                self.assertAlmostEqual(current - previous, 1 / FPS, delta=.000002)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_cancel_keeps_existing_output_and_removes_temporary(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "existing.mp4"
            output.write_bytes(b"existing video")
            cancelled = threading.Event()
            def cancel_after_first_frame(value):
                cancelled.set()
            with self.assertRaises(Cancelled):
                export_video(Settings(output=str(output)), cancelled, cancel_after_first_frame)
            self.assertEqual(output.read_bytes(), b"existing video")
            self.assertEqual(list(Path(folder).iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
