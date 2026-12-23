import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from main import MainWindow


class SettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_autosave_and_restore_all_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'year_in_review.config'
            window = MainWindow(path)
            for key, field in window.text_fields.items():
                field.setText(str(Path(temp) / f'{key} mit Umlaut ä'))
            window.title.setPlainText('RÜCKBLICK\nUnsere Familie')
            window.closing_text.setPlainText('Schön war’s mit euch!\nBis 2027!')
            window.closing_duration.setValue(8.25)
            window.year.setValue(2027)
            window.clip.setValue(7.25)
            window.animation.setValue(3.75)
            window.ending_duration.setValue(42.5)
            window.language.setCurrentIndex(1)
            window.resolution.setCurrentIndex(1)
            window.mix_slider.setValue(70)
            # Persistence happens without Generate or closing the window.
            QTest.qWait(500)
            self.assertTrue(path.is_file())
            values = json.loads(path.read_text(encoding='utf-8'))
            restored = MainWindow(path)
            for key, field in restored.text_fields.items():
                self.assertEqual(field.text(), values[key])
            self.assertEqual(restored.title.toPlainText(), 'RÜCKBLICK\nUnsere Familie')
            self.assertEqual(restored.closing_text.toPlainText(), 'Schön war’s mit euch!\nBis 2027!')
            self.assertEqual(restored.closing_duration.value(), 8.25)
            self.assertEqual(restored.year.value(), 2027)
            self.assertEqual(restored.clip.value(), 7.25)
            self.assertEqual(restored.animation.value(), 3.75)
            self.assertEqual(restored.ending_duration.value(), 42.5)
            self.assertEqual(restored.language.currentIndex(), 1)
            self.assertEqual(restored.resolution.currentData(), (1280, 720))
            self.assertEqual(restored.original_volume.value(), 70)
            self.assertEqual(restored.mix_slider.value(), 70)
            self.assertEqual(restored.music_volume_label.text(), 'Background music: 30%')
            restored.original_volume.setValue(0)
            self.assertEqual(restored.mix_slider.value(), 0)
            self.assertEqual(restored.music_volume_label.text(), 'Background music: 100%')
            restored.original_volume.setValue(100)
            self.assertEqual(restored.mix_slider.value(), 100)
            self.assertEqual(restored.music_volume_label.text(), 'Background music: 0%')
            restored.close()
            window.close()

    def test_close_flushes_pending_edit(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'year_in_review.config'
            window = MainWindow(path)
            window.title.setPlainText('Saved immediately on close')
            window.close()
            self.assertEqual(json.loads(path.read_text())['title'], 'Saved immediately on close')

    def test_generate_buttons_choose_mode_and_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ending = root / 'ending.png'
            ending.touch()
            window = MainWindow(root / 'year_in_review.config')
            window.source.setText(temp)
            window.ending.setText(str(ending))
            window.output.setText(str(root / 'movie.mp4'))
            window.original_volume.setValue(73)
            window.ending_duration.setValue(12)
            window.closing_text.setPlainText('Bis bald!')
            window.closing_duration.setValue(6.5)
            captured = []

            def capture(exporter):
                captured.append(exporter.s)
                return exporter.s.output

            with patch('main.Exporter.run', autospec=True, side_effect=capture):
                for button in (window.test_generate, window.generate):
                    button.click()
                    self.assertFalse(window.test_generate.isEnabled())
                    self.assertFalse(window.generate.isEnabled())
                    for _ in range(40):
                        QTest.qWait(50)
                        if window.worker is None:
                            break
                    self.assertIsNone(window.worker)
                    self.assertTrue(window.test_generate.isEnabled())
                    self.assertTrue(window.generate.isEnabled())
            self.assertEqual([s.test_generate for s in captured], [True, False])
            self.assertEqual([s.original_volume_percent for s in captured], [73, 73])
            self.assertEqual([s.ending_seconds for s in captured], [12, 12])
            self.assertEqual([s.closing_text for s in captured], ['Bis bald!', 'Bis bald!'])
            self.assertEqual([s.closing_seconds for s in captured], [6.5, 6.5])
            self.assertEqual([s.output.name for s in captured], ['movie_test.mp4', 'movie.mp4'])
            self.assertEqual(window.output.text(), str(root / 'movie.mp4'))
            window.close()

    def test_invalid_config_and_invalid_individual_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'year_in_review.config'
            path.write_text('{broken', encoding='utf-8')
            window = MainWindow(path)
            self.assertEqual(window.title.toPlainText(), 'JAHRESRÜCKBLICK 2026')
            self.assertFalse(window.config_notice.isHidden())
            window.close()
            path.write_text(json.dumps({'title': 'Valid title', 'source': [], 'year': 10**100,
                                        'clip_seconds': -10, 'animation_seconds': 'bad',
                                        'month_language': True, 'resolution': 99,
                                        'original_volume_percent': 50.5}), encoding='utf-8')
            restored = MainWindow(path)
            self.assertEqual(restored.title.toPlainText(), 'Valid title')
            self.assertEqual(restored.source.text(), '')
            self.assertEqual(restored.year.value(), 2026)
            self.assertEqual(restored.clip.value(), 10)
            self.assertEqual(restored.animation.value(), 5)
            self.assertEqual(restored.ending_duration.value(), 60)
            self.assertEqual(restored.closing_duration.value(), 10)
            self.assertEqual(restored.language.currentIndex(), 0)
            self.assertEqual(restored.resolution.currentIndex(), 0)
            self.assertEqual(restored.original_volume.value(), 50)
            restored.close()

    def test_time_estimate_display(self):
        with tempfile.TemporaryDirectory() as temp:
            window = MainWindow(Path(temp) / 'year_in_review.config')
            window.update_timing(10, 125)
            self.assertIn('Estimated total: ~2m 15s', window.time_estimate.text())
            self.assertIn('Remaining: ~2m 05s', window.time_estimate.text())
            window.progress.setValue(100)
            window.update_timing(135, 0)
            self.assertEqual(window.time_estimate.text(), 'Completed in 2m 15s')
            window.close()


if __name__ == '__main__':
    unittest.main()
