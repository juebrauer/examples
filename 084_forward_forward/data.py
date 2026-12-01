"""Zwei Halbmonde, vollständig mit NumPy erzeugt; kein Download nötig."""

from dataclasses import dataclass

import numpy as np


CLASS_NAMES = ("Klasse 0 · Blau", "Klasse 1 · Orange")
BOUNDS = (-1.6, 2.6, -1.1, 1.6)  # xmin, xmax, ymin, ymax


@dataclass
class Dataset:
    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray


def make_moons(n_per_class: int, noise: float, rng: np.random.Generator):
    """Klasse 0: oberer Halbkreis; Klasse 1: versetzter unterer Halbkreis."""
    angle = rng.uniform(0, np.pi, (2, n_per_class))
    upper = np.column_stack((np.cos(angle[0]), np.sin(angle[0])))
    lower = np.column_stack((1 - np.cos(angle[1]), 0.5 - np.sin(angle[1])))
    x = np.concatenate((upper, lower))
    x += rng.normal(0, noise, x.shape)
    y = np.repeat([0, 1], n_per_class)
    order = rng.permutation(len(y))
    return x[order], y[order]


def make_dataset(seed: int = 7, noise: float = 0.10) -> Dataset:
    """Unabhängige, ausgewogene Trainings- und Teststichproben."""
    rng = np.random.default_rng(seed)
    train_x, train_y = make_moons(250, noise, rng)
    test_x, test_y = make_moons(150, noise, rng)
    return Dataset(train_x, train_y, test_x, test_y)
