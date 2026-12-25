"""Run: QT_QPA_PLATFORM=offscreen python3 -m unittest -v test_title_generator"""
from dataclasses import replace
from array import array
import hashlib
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
import wave
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from python_title_generator import ExportWorker, MainWindow
from title_audio import (SAMPLE_RATE, SOUND_PRESETS, load_sample, sample_path,
                         sound_events, write_audio_track)
from title_render import (Cancelled, FPS, LEAD_IN, Settings, TitleAnimation, export_batch,
                          export_title, graphemes, load_settings, output_paths, save_settings,
                          split_titles)

APP = QApplication.instance() or QApplication([])


def image_bytes(image):
    return bytes(image.constBits())


class TitleTests(unittest.TestCase):
    def test_equal_intervals_and_word_pauses(self):
        settings = Settings(timing="uniform", speed=10, word_pause=False)
        animation = TitleAnimation("AB CD", settings)
        for index, value in enumerate(animation.reveal_times, 1):
            self.assertAlmostEqual(value, LEAD_IN + index / 10)
        paused = TitleAnimation("AB CD", replace(settings, word_pause=True, word_pause_seconds=.4))
        for index in range(2):
            self.assertAlmostEqual(paused.reveal_times[index], animation.reveal_times[index])
        for index in range(2, 5):
            self.assertAlmostEqual(paused.reveal_times[index], animation.reveal_times[index] + .4)
        self.assertEqual(paused.visible_count(paused.reveal_times[1] + .2), 2)
        self.assertAlmostEqual(paused.duration, paused.typing_end + settings.hold_seconds)

    def test_random_timeline_matches_preview_and_export(self):
        settings = Settings(timing="random", word_pause=False, speed=12)
        first = TitleAnimation("A consistent random timeline", settings)
        second = TitleAnimation(first.title, settings)
        self.assertEqual(first.reveal_times, second.reveal_times)
        intervals = [b - a for a, b in zip([LEAD_IN] + first.reveal_times, first.reveal_times)]
        self.assertGreater(max(intervals) - min(intervals), .01)
        self.assertTrue(all(.5 / settings.speed <= value <= 1.5 / settings.speed for value in intervals))
        self.assertEqual(image_bytes(first.frame(1.2)), image_bytes(second.frame(1.2)))

    def test_unicode_characters_are_not_split(self):
        text = "ä👨‍👩‍👦b"
        clusters = graphemes(text)
        self.assertEqual([cluster for cluster, _ in clusters], ["ä", "👨‍👩‍👦", "b"])
        self.assertEqual([end for _, end in clusters], [2, 10, 11])
        animation = TitleAnimation(text, Settings(timing="uniform", word_pause=False))
        self.assertEqual(animation.visible_count(animation.reveal_times[0]), 1)
        animation.frame(animation.reveal_times[1])

    def test_wrapping_cursor_bounds_and_long_title_error(self):
        for title in ("A very long title with multiple words " * 4, "W" * 80):
            animation = TitleAnimation(title, Settings(font_size=32))
            self.assertGreater(len(animation.lines), 1)
            positions = [(line.x(), line.y()) for line in animation.lines]
            for _, end in animation.clusters:
                rect = animation.cursor_rect(end)
                self.assertGreaterEqual(rect.left(), 90)
                self.assertLessEqual(rect.right(), 1190)
                self.assertGreaterEqual(rect.top(), 70)
                self.assertLessEqual(rect.bottom(), 650)
            for second in (0, 1, animation.duration):
                animation.frame(second)
            self.assertEqual(positions, [(line.x(), line.y()) for line in animation.lines])
        with self.assertRaisesRegex(ValueError, "too long"):
            TitleAnimation("Very long title " * 100, Settings(font_size=160))

    def test_hidden_text_cursor_styles_and_blink(self):
        base = Settings(cursor="none", timing="uniform", word_pause=False)
        none = TitleAnimation("ABCD", base)
        initial = image_bytes(none.frame(0))
        self.assertEqual(set(initial), {0})
        partial = image_bytes(none.frame(none.reveal_times[0] + .001))
        full = image_bytes(none.frame(none.typing_end + .1))
        self.assertNotEqual(partial, initial)
        self.assertNotEqual(partial, full)
        # Already revealed glyphs retain the same pixels as in the completed title.
        first_line = none.lines[0]
        x0 = int(first_line.x()) - 2
        x1 = int(first_line.cursorToX(1)[0]) - 2
        self.assertEqual(image_bytes(none.frame(none.reveal_times[0] + .001).copy(x0, 280, x1-x0, 160)),
                         image_bytes(none.frame(none.typing_end + .1).copy(x0, 280, x1-x0, 160)))
        for cursor in ("block", "line"):
            with self.subTest(cursor=cursor):
                animation = TitleAnimation("ABCD", replace(base, cursor=cursor))
                self.assertNotEqual(image_bytes(animation.frame(0)), initial)
                self.assertNotEqual(image_bytes(animation.frame(animation.typing_end + .1)), full)
                self.assertEqual(image_bytes(animation.frame(animation.typing_end + .6)), full)
        self.assertGreater(TitleAnimation("ABCD", replace(base, cursor="block")).cursor_rect(0).width(),
                           TitleAnimation("ABCD", replace(base, cursor="line")).cursor_rect(0).width())

    def test_filenames_are_unique_safe_and_ordered(self):
        settings = Settings(titles="  Hello!\n\nHello?\n../../CON\n映画\n" + "Ä" * 200)
        self.assertEqual(len(split_titles(settings.titles)), 5)
        paths = output_paths(settings)
        self.assertEqual(len(set(paths)), 5)
        self.assertEqual(paths[0].name, "001_hello.mp4")
        for path in paths:
            self.assertEqual(path.parent, Path(settings.output_folder).absolute())
            self.assertLessEqual(len(path.name.encode()), 90)
            self.assertEqual(path.suffix, ".mp4")

    def test_settings_validation_and_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            self.assertEqual(load_settings(path), Settings())
            settings = Settings(titles="Grüße\n映画", output_folder=folder, speed=22.5,
                                timing="uniform", cursor="line", font_size=72,
                                foreground="#ffffff", background="#121212", word_pause=False,
                                word_pause_seconds=.45, hold_seconds=4)
            save_settings(path, settings)
            self.assertEqual(load_settings(path), settings)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            for data in ({"speed": 0}, {"word_pause": "yes"}, {"cursor": "bad"},
                         {"timing": "bad"}, {"foreground": "bad color"}, {"font_size": 300},
                         {"sound": "missing"}, {"sound_volume": 101}):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_settings(path)

    def test_interface_restores_every_control_and_changes_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            window = MainWindow(path)
            window.titles.setPlainText("First title\nSecond title")
            window.output.setText(folder)
            window.speed.setValue(20)
            window.timing.setCurrentIndex(window.timing.findData("uniform"))
            window.word_pause.setChecked(False)
            window.pause_seconds.setValue(.65)
            window.hold.setValue(4)
            window.font_size.setValue(48)
            window.cursor.setCurrentIndex(window.cursor.findData("line"))
            window.sound_combo.setCurrentIndex(window.sound_combo.findData("laser_zap"))
            window.sound_volume.setValue(71)
            window.settings.foreground = "#ffffff"
            window.settings.background = "#131313"
            expected = window.collect()
            window.close()
            restored = MainWindow(path)
            self.assertEqual(restored.collect(), expected)
            self.assertEqual(restored.selection.count(), 2)
            restored.selection.setCurrentIndex(1)
            self.assertEqual(restored.preview.animation.title, "Second title")
            restored.slider.setValue(5000)
            self.assertAlmostEqual(restored.preview.seconds, restored.preview.animation.duration / 2)
            restored.close()
            path.write_text("invalid JSON")
            fallback = MainWindow(path)
            self.assertIn("Could not load", fallback.status.text())
            fallback.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_threaded_batch_mp4_export(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(titles="AB\nCD", output_folder=folder, speed=20, hold_seconds=.5,
                                timing="uniform", word_pause=False, cursor="none", sound="none")
            results, progress = [], []
            worker = ExportWorker(settings)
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
                self.fail("Batch export timed out")
            APP.processEvents()
            self.assertEqual(results[0][0], "success", results)
            self.assertEqual(progress[-1], 100)
            self.assertEqual(progress, sorted(progress))
            for title, path in zip(split_titles(settings.titles), output_paths(settings)):
                metadata = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_streams", "-show_frames", "-of", "json", str(path)]))
                stream = metadata["streams"][0]
                self.assertEqual((stream["width"], stream["height"]), (1280, 720))
                self.assertEqual(stream["codec_name"], "h264")
                self.assertEqual(stream["pix_fmt"], "yuv420p")
                self.assertEqual(stream["r_frame_rate"], "60/1")
                animation = TitleAnimation(title, settings)
                self.assertEqual(len(metadata["frames"]), animation.frame_count)
                timestamps = [float(frame["best_effort_timestamp_time"]) for frame in metadata["frames"]]
                for first, second in zip(timestamps, timestamps[1:]):
                    self.assertAlmostEqual(second-first, 1/FPS, delta=.000002)
                decoded = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=320:180",
                    "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
                # Lossy H.264 can introduce one-level rounding noise in black frames.
                self.assertLessEqual(max(decoded[:320*180]), 2)
                self.assertGreater(sum(decoded[-320*180:]), 10000)
            self.assertEqual(len(list(Path(folder).iterdir())), 2)

    def test_ten_distinct_bundled_samples(self):
        self.assertEqual(len(SOUND_PRESETS), 10)
        hashes = set()
        for key, label in SOUND_PRESETS:
            with self.subTest(sound=label):
                pcm = load_sample(key)
                self.assertGreater(len(pcm), SAMPLE_RATE * .02)
                self.assertLessEqual(len(pcm), SAMPLE_RATE * .5)
                self.assertGreater(max(abs(value) for value in pcm), 1000)
                self.assertLess(max(abs(value) for value in pcm), 32000)
                self.assertEqual(pcm[0], 0)
                self.assertEqual(pcm[-1], 0)
                hashes.add(hashlib.sha256(sample_path(key).read_bytes()).digest())
        self.assertEqual(len(hashes), 10)

    def test_audio_timeline_matches_frames_and_skips_spaces(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(timing="uniform", word_pause=False, speed=1,
                                sound="typewriter_classic", sound_volume=100)
            animation = TitleAnimation("A B", settings)
            events = sound_events(animation)
            self.assertEqual(events, [int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE)])
            output = Path(folder) / "track.wav"
            write_audio_track(animation, output, threading.Event())
            with wave.open(str(output), "rb") as handle:
                self.assertEqual(handle.getframerate(), SAMPLE_RATE)
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getnframes(), animation.frame_count * SAMPLE_RATE // FPS)
                pcm = array("h", handle.readframes(handle.getnframes()))
            self.assertEqual(max(abs(value) for value in pcm[:events[0]]), 0)
            sample = load_sample(settings.sound)
            self.assertEqual(pcm[events[0]:events[0]+len(sample)], sample)
            self.assertEqual(pcm[events[1]:events[1]+len(sample)], sample)
            self.assertFalse(any(pcm[int(2.4*SAMPLE_RATE):int(2.8*SAMPLE_RATE)]))
            self.assertFalse(any(pcm[events[-1]+len(sample):]))
            randomized = TitleAnimation("A B!", replace(settings, timing="random", speed=12,
                                                         word_pause=True))
            self.assertEqual(len(sound_events(randomized)), 3)
            for offset, index in zip(sound_events(randomized), (0, 2, 3)):
                first_frame = round(offset / SAMPLE_RATE * FPS)
                self.assertGreaterEqual(randomized.visible_count(first_frame / FPS), index + 1)
                self.assertLess(randomized.visible_count((first_frame - 1) / FPS), index + 1)

    def test_fast_overlapping_sounds_do_not_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            animation = TitleAnimation("W" * 50, Settings(speed=60, sound="cartoon_boing",
                                                        sound_volume=100, word_pause=False,
                                                        timing="uniform", font_size=16))
            output = Path(folder) / "fast.wav"
            write_audio_track(animation, output, threading.Event())
            with wave.open(str(output), "rb") as handle:
                pcm = array("h", handle.readframes(handle.getnframes()))
            self.assertGreater(max(abs(value) for value in pcm), 100)
            self.assertLessEqual(max(abs(value) for value in pcm), 29000)

    def test_sound_frame_boundaries_match_renderer_float_comparisons(self):
        for timing in ("uniform", "random"):
            for speed in (10, 12, 60):
                animation = TitleAnimation("A" * 30, Settings(timing=timing, speed=speed,
                                                              word_pause=False, font_size=16))
                for index, offset in enumerate(sound_events(animation)):
                    frame = offset // (SAMPLE_RATE // FPS)
                    self.assertGreaterEqual(animation.visible_count(frame / FPS), index + 1)
                    self.assertLess(animation.visible_count((frame - 1) / FPS), index + 1)

    def test_live_preview_sound_and_seek_do_not_repeat_old_keystrokes(self):
        with tempfile.TemporaryDirectory() as folder:
            window = MainWindow(Path(folder) / "settings.json")
            window.titles.setPlainText("A B")
            window.timing.setCurrentIndex(window.timing.findData("uniform"))
            window.word_pause.setChecked(False)
            window.changed()
            window.sound_player = Mock()
            animation = window.preview.animation
            window.playing = True
            window.started = time.monotonic() - animation.typing_end - .01
            window.tick()
            self.assertEqual(window.sound_player.play.call_count, 2)
            window.tick()
            self.assertEqual(window.sound_player.play.call_count, 2)
            window.seek(10000)
            window.tick()
            self.assertEqual(window.sound_player.play.call_count, 2)
            window.sound_combo.setCurrentIndex(window.sound_combo.findData("none"))
            self.assertFalse(window.audition.isEnabled())
            window.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_mp4_contains_aac_synchronized_to_typed_letters(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(titles="A B", output_folder=folder, sound="laser_zap",
                                speed=10, timing="uniform", word_pause=False,
                                sound_volume=70, hold_seconds=.5)
            animation = TitleAnimation(settings.titles, settings)
            output = Path(folder) / "with_sound.mp4"
            export_title(animation, output, threading.Event())
            metadata = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]))
            audio = next(stream for stream in metadata["streams"] if stream["codec_type"] == "audio")
            self.assertEqual(audio["codec_name"], "aac")
            self.assertEqual(int(audio["sample_rate"]), SAMPLE_RATE)
            self.assertAlmostEqual(float(audio["duration"]), animation.frame_count / FPS, delta=.04)
            decoded = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(output), "-vn", "-f", "f32le",
                "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"])
            pcm = array("f", decoded)
            self.assertLess(max(abs(value) for value in pcm[:int(.45*SAMPLE_RATE)]), .0001)
            for offset in sound_events(animation):
                self.assertGreater(max(abs(value) for value in pcm[offset:offset+int(.1*SAMPLE_RATE)]), .01)
            self.assertLess(max(abs(value) for value in pcm[-int(.1*SAMPLE_RATE):]), .0001)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_cancel_during_encoding_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "existing.mp4"
            output.write_bytes(b"previous video")
            cancelled = threading.Event()
            def cancel(value):
                cancelled.set()
            with self.assertRaises(Cancelled):
                export_title(TitleAnimation("A title", Settings()), output, cancelled, cancel)
            self.assertEqual(output.read_bytes(), b"previous video")
            self.assertEqual(list(Path(folder).iterdir()), [output])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_batch_cancel_keeps_completed_video_and_leaves_next_file_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = Settings(titles="A\nB", output_folder=folder, speed=60, hold_seconds=.5)
            paths = output_paths(settings)
            paths[1].write_bytes(b"second original")
            cancelled = threading.Event()
            def current(index, total, path):
                if index == 2:
                    cancelled.set()
            with self.assertRaises(Cancelled):
                export_batch(settings, cancelled, current=current)
            self.assertGreater(paths[0].stat().st_size, 100)
            self.assertEqual(paths[1].read_bytes(), b"second original")
            self.assertEqual(len(list(Path(folder).iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
