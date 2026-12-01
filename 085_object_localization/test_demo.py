"""Kleine, gezielte Prüfungen; kein langes Training als Unit-Test."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
import unittest

import numpy as np
import torch
from PySide6.QtWidgets import QApplication

from data import IMAGE_SIZE, box_iou, fingerprint, make_dataset
from model import Localizer, TrainingConfig, batch_loss, image_tensor, train
from ui import DemoWindow


torch.set_num_threads(2)


class DataTests(unittest.TestCase):
    def test_labels_cover_rendered_shapes(self):
        scenes = make_dataset(100, 19)
        repeated = make_dataset(100, 19)
        presence = []
        for scene, other in zip(scenes, repeated):
            self.assertEqual(fingerprint(scene.image), fingerprint(other.image))
            self.assertTrue(np.array_equal(scene.boxes, other.boxes))
            covered = np.zeros_like(scene.image, dtype=bool)
            for box, present in zip(scene.boxes, scene.present):
                presence.append(present)
                if not present:
                    np.testing.assert_array_equal(box, 0)
                    continue
                x1, y1, x2, y2 = np.rint(box * IMAGE_SIZE).astype(int)
                self.assertTrue(0 <= x1 < x2 <= IMAGE_SIZE)
                self.assertTrue(0 <= y1 < y2 <= IMAGE_SIZE)
                crop = scene.image[y1:y2, x1:x2] < 245
                # Jede Seite der Zielbox berührt tatsächlich gezeichnete Pixel.
                self.assertTrue(crop[0].any() and crop[-1].any())
                self.assertTrue(crop[:, 0].any() and crop[:, -1].any())
                covered[y1:y2, x1:x2] = True
            self.assertFalse(np.any((scene.image < 245) & ~covered))
        self.assertIn(0, presence)
        self.assertIn(1, presence)

    def test_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 1, 1], [0, 0, 1, 1]), 1)
        self.assertEqual(box_iou([0, 0, .2, .2], [.4, .4, 1, 1]), 0)
        self.assertAlmostEqual(box_iou([0, 0, 1, 1], [0, 0, .5, .5]), .25)


class ModelTests(unittest.TestCase):
    def test_class_query_selects_corresponding_output(self):
        model = Localizer().eval()
        images = image_tensor([s.image for s in make_dataset(2, 1)])
        with torch.no_grad():
            all_boxes, all_logits = model.all_classes(images)
            for class_id in range(3):
                boxes, logits = model(images, torch.full((2,), class_id))
                torch.testing.assert_close(boxes, all_boxes.reshape(2, 3, 4)[:, class_id])
                torch.testing.assert_close(logits, all_logits.reshape(2, 3)[:, class_id])
                self.assertTrue(((boxes >= 0) & (boxes <= 1)).all())
                self.assertTrue((boxes[:, :2] <= boxes[:, 2:]).all())

    def test_absent_objects_have_no_box_gradient(self):
        boxes = torch.full((3, 4), .3, requires_grad=True)
        logits = torch.zeros(3, requires_grad=True)
        targets = torch.zeros(1, 3, 4)
        present = torch.tensor([[1., 0., 1.]])
        batch_loss(boxes, logits, targets, present).backward()
        self.assertTrue((boxes.grad[1] == 0).all())
        self.assertTrue((boxes.grad[0] != 0).all())
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_training_emits_independent_snapshot(self):
        reports, excluded = [], []
        train(TrainingConfig(epochs=1, samples=32), reports.append,
              lambda: False, excluded.append)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["epoch"], 1)
        self.assertTrue(np.isfinite(reports[0]["loss"]))
        self.assertTrue(0 <= reports[0]["iou"] <= 1)
        self.assertTrue(excluded[0])
        self.assertFalse(reports[0]["model"].training)


class UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def pump_until(self, predicate, timeout=30):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_training_testing_and_restart(self):
        window = DemoWindow()
        try:
            window.samples.setValue(200)
            window.epochs.setValue(1)
            window.start_training()
            self.pump_until(lambda: window.worker is None)
            self.assertIsNotNone(window.model)
            self.assertEqual(window.table.rowCount(), 1)
            for class_id in range(3):
                window.class_choice.setCurrentIndex(class_id)
                window.new_test_image()
                self.assertNotIn(fingerprint(window.view.scene.image), window.excluded_images)
                self.assertIn("Präsenzwert", window.result.text())
            window.truth.setChecked(False)
            self.assertFalse(window.view.show_truth)
            window.start_training()
            window.stop_training()
            self.pump_until(lambda: window.worker is None)
            self.assertTrue(window.start_button.isEnabled())
        finally:
            window.close()

    def test_close_during_training(self):
        window = DemoWindow()
        window.start_training()
        worker = window.worker
        window.close()
        self.assertFalse(worker.isRunning())
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
