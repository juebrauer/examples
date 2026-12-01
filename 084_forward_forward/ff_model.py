"""Forward-Forward in NumPy. Dieses Modul kennt weder Qt noch die Demo-Daten.

Zum Lesen:
1. ForwardForward.train_epoch: Welche Beispiele bekommt das Netz?
2. Layer.train_pair: Wie lernt eine einzelne Schicht daraus?
3. ForwardForward.predict: Wie wird danach eine Klasse vorhergesagt?

Eine Zeile eines Arrays steht immer für einen Punkt / ein Beispiel.
Es gibt nur lokale Gewichtsänderungen, keinen Fehlertransport zwischen Schichten.
"""

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    """Jeden Vektor auf Länge 1 bringen; Nullvektoren bleiben null."""
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(lengths, 1e-12)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Weicher Übergang von 0 nach 1: sigmoid(x) = 1 / (1 + exp(-x))."""
    # exp(-logaddexp(0, -x)) ist auch für große Beträge numerisch stabil.
    return np.exp(-np.logaddexp(0, -x))


def label_input(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Label anhängen: (0.2, 0.4) + Label 0 wird zu [0.2, 0.4, 1, 0]."""
    label_is_zero = (labels == 0).astype(float)
    label_is_one = (labels == 1).astype(float)
    return np.column_stack((x, label_is_zero, label_is_one))


def goodness(activities: np.ndarray) -> np.ndarray:
    """Pro Beispiel: alle quadrierten Neuronenaktivierungen addieren."""
    return np.sum(activities ** 2, axis=1)


class Layer:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        self.weights = rng.normal(0, 0.35, (n_in, n_out))
        self.bias = np.zeros(n_out)

    def forward(self, x: np.ndarray) -> np.ndarray:
        inputs = normalize(x)
        weighted_sum = inputs @ self.weights + self.bias
        activities = np.maximum(0, weighted_sum)  # ReLU
        return activities

    def train_pair(self, positive, negative, learning_rate, threshold):
        """Eine Schicht lernt: richtige Paare stärken, falsche schwächen.

        positive / negative: gleich große Stapel von richtigen / falschen Paaren.
        Beide Durchläufe benutzen dieselben Gewichte. Erst danach ändern wir sie.
        Zurück kommen die Aktivierungen VOR der Gewichtsänderung.
        """
        # 1. Zwei Vorwärtsdurchläufe: richtiges Paar und falsches Paar.
        positive_activities = self.forward(positive)
        negative_activities = self.forward(negative)

        # 2. Wie stark ist die Schicht jeweils aktiv?
        positive_goodness = goodness(positive_activities)
        negative_goodness = goodness(negative_activities)

        # 3. Wie viel muss noch gelernt werden? Sigmoid liefert Werte von 0 bis 1.
        # Richtiges Paar: Goodness zu niedrig -> stark erhöhen.
        # Falsches Paar:  Goodness zu hoch    -> stark senken.
        increase = sigmoid(threshold - positive_goodness)
        decrease = sigmoid(negative_goodness - threshold)

        # 4. Lokale Änderungsrichtung an jedem Neuron berechnen.
        # Für g = sum(h²) ist die Ableitung nach h gleich 2h.
        # Bei inaktiven ReLU-Neuronen ist h=0, also auch die Änderung null.
        # [:, None] macht aus einem Wert pro Beispiel eine Spalte,
        # damit er mit allen Neuronen dieses Beispiels multipliziert wird.
        positive_change = increase[:, None] * 2 * positive_activities
        negative_change = decrease[:, None] * 2 * negative_activities

        # Eingabe.T @ Änderung liefert eine Änderung für jedes Gewicht.
        positive_inputs = normalize(positive)
        negative_inputs = normalize(negative)
        weight_change = (positive_inputs.T @ positive_change
                         - negative_inputs.T @ negative_change)
        bias_change = positive_change.sum(axis=0) - negative_change.sum(axis=0)

        # 5. Über alle Beispiele mitteln und NUR diese Schicht verändern.
        number_of_examples = len(positive) + len(negative)
        self.weights += learning_rate * weight_change / number_of_examples
        self.bias += learning_rate * bias_change / number_of_examples

        return positive_activities, negative_activities


class ForwardForward:
    """Zwei lokal trainierte ReLU-Schichten mit je 32 Neuronen.

    Jede Schicht verwendet ihre eigene Goodness. Die nächste Schicht sieht
    normalisierte Aktivierungen, sodass die Länge nicht einfach kopiert wird.
    """

    def __init__(self, seed: int = 3, width: int = 32):
        self.rng = np.random.default_rng(seed)
        self.layers = [Layer(4, width, self.rng), Layer(width, width, self.rng)]
        self.epoch = 0

    def train_epoch(self, x, y, learning_rate=0.2, threshold=2.0, batch_size=50):
        """Einmal mit allen Trainingspunkten lernen. x: Koordinaten, y: Klassen."""
        # 1. Reihenfolge mischen und kleine Gruppen (Mini-Batches) bilden.
        order = self.rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            indices = order[start : start + batch_size]
            points = x[indices]
            correct_labels = y[indices]
            wrong_labels = 1 - correct_labels  # Bei zwei Klassen: 0 -> 1, 1 -> 0.

            # 2. Dieselben Punkte mit richtigen und falschen Labels kombinieren.
            positive = label_input(points, correct_labels)
            negative = label_input(points, wrong_labels)

            # 3. Jede Schicht lernt für sich und reicht nur ihre Aktivitäten weiter.
            for layer in self.layers:
                positive, negative = layer.train_pair(
                    positive, negative, learning_rate, threshold
                )
        self.epoch += 1

    def layer_goodness(self, x: np.ndarray) -> np.ndarray:
        """Ergebnisform: (Punkte, Label-Kandidaten, Schichten)."""
        result = np.empty((len(x), 2, len(self.layers)))
        for label in (0, 1):
            h = label_input(x, np.full(len(x), label, dtype=int))
            for index, layer in enumerate(self.layers):
                h = layer.forward(h)
                result[:, label, index] = goodness(h)
        return result

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Alle Labels ausprobieren und Goodness über beide Schichten summieren."""
        return self.layer_goodness(x).sum(axis=2)

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores_for_both_labels = self.scores(x)
        return scores_for_both_labels.argmax(axis=1)  # Größere Goodness gewinnt.

    def evaluate(self, x, y, threshold=2.0) -> dict:
        """Nur auswerten: keine Gewichtsänderung, auch auf Testdaten nutzbar."""
        g = self.layer_goodness(x)
        rows = np.arange(len(y))
        positive, negative = g[rows, y], g[rows, 1 - y]
        prediction = g.sum(axis=2).argmax(axis=1)
        confusion = np.zeros((2, 2), dtype=int)
        np.add.at(confusion, (y, prediction), 1)
        loss = 0.5 * (np.logaddexp(0, threshold - positive)
                      + np.logaddexp(0, negative - threshold)).mean(axis=0)
        return dict(accuracy=float(np.mean(prediction == y)), confusion=confusion,
                    positive=positive.mean(axis=0), negative=negative.mean(axis=0),
                    loss=loss)
