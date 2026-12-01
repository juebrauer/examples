"""Künstliche Bilder und ihre exakten Labels – unabhängig von Qt und PyTorch."""

from dataclasses import dataclass
import hashlib

import numpy as np
from PIL import Image, ImageDraw


IMAGE_SIZE = 64
CLASS_NAMES = ("Dreieck", "Kreis", "Rechteck")
TRAIN_SEED = 1234
VALIDATION_SEED = 5678


@dataclass
class Scene:
    image: np.ndarray       # Graustufenbild: [H, W], uint8
    boxes: np.ndarray       # [3, 4], normierte Koordinaten in [0, 1]
    present: np.ndarray     # [3], 1 = vorhanden, 0 = fehlt


def fingerprint(image):
    return hashlib.sha256(image.tobytes()).digest()


def make_scene(rng, missing_probability=0.15):
    """Höchstens eine Form jeder Klasse; keine Überdeckung für einen klaren Einstieg.

    Die Farbe verrät die Klasse nicht. Rechtecke und Dreiecke werden rotiert;
    beim Kreis verändert eine Rotation das Bild selbstverständlich nicht.
    """
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 245)
    boxes = np.zeros((3, 4), dtype=np.float32)
    present = np.zeros(3, dtype=np.float32)
    occupied = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)

    for class_id in rng.permutation(3):
        if rng.random() < missing_probability:
            continue
        for _ in range(100):
            width, height = rng.uniform(12, 25, size=2)
            angle = rng.uniform(0, 2 * np.pi)
            center = rng.uniform(16, IMAGE_SIZE - 16, size=2)
            mask = Image.new("L", canvas.size, 0)
            draw = ImageDraw.Draw(mask)
            if class_id == 1:
                radius = width / 2
                cx, cy = center
                draw.ellipse((cx - radius, cy - radius,
                              cx + radius, cy + radius), fill=255)
            else:
                if class_id == 0:
                    vertices = np.array([[0, -height / 2],
                                         [-width / 2, height / 2],
                                         [width / 2, height / 2]])
                else:
                    vertices = np.array([[-width / 2, -height / 2],
                                         [width / 2, -height / 2],
                                         [width / 2, height / 2],
                                         [-width / 2, height / 2]])
                rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle), np.cos(angle)]])
                vertices = vertices @ rotation.T + center
                if (vertices < 1).any() or (vertices > IMAGE_SIZE - 2).any():
                    continue
                draw.polygon([tuple(point) for point in vertices], fill=255)
            pixels = np.asarray(mask) > 0
            # Ein Pixel Abstand verhindert zusammenhängende Formen.
            touching = occupied.copy()
            touching[1:] |= occupied[:-1]
            touching[:-1] |= occupied[1:]
            touching[:, 1:] |= occupied[:, :-1]
            touching[:, :-1] |= occupied[:, 1:]
            if np.any(pixels & touching):
                continue
            canvas.paste(int(rng.integers(40, 150)), mask=mask)
            occupied |= pixels
            # PIL liefert (links, oben, rechts-exklusiv, unten-exklusiv).
            boxes[class_id] = np.array(mask.getbbox()) / IMAGE_SIZE
            present[class_id] = 1
            break
    return Scene(np.array(canvas), boxes, present)


def make_dataset(count, seed, should_stop=lambda: False):
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(count):
        if should_stop():
            break
        scenes.append(make_scene(rng))
    return scenes


def box_iou(box_a, box_b):
    """Intersection over Union: 1 = identisch, 0 = keine gemeinsame Fläche."""
    a, b = np.asarray(box_a), np.asarray(box_b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area_a = np.maximum(0, a[2:] - a[:2]).prod()
    area_b = np.maximum(0, b[2:] - b[:2]).prod()
    return float(intersection / max(area_a + area_b - intersection, 1e-8))
