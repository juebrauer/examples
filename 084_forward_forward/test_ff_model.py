"""Prüfungen ohne Qt: python -m unittest -v test_ff_model.py"""

import unittest

import numpy as np

from data import make_dataset
from ff_model import ForwardForward, Layer, label_input, normalize


class ForwardForwardTests(unittest.TestCase):
    def test_local_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(10)
        layer = Layer(4, 5, rng)
        positive = rng.normal(size=(4, 4))
        negative = rng.normal(size=(4, 4))
        weights, bias = layer.weights.copy(), layer.bias.copy()

        def loss():
            gp = (layer.forward(positive) ** 2).sum(axis=1)
            gn = (layer.forward(negative) ** 2).sum(axis=1)
            return 0.5 * (np.logaddexp(0, 2 - gp).mean()
                          + np.logaddexp(0, gn - 2).mean())

        numerical = []
        for parameter in (layer.weights, layer.bias):
            gradient = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + 1e-6
                plus = loss()
                parameter[index] = original - 1e-6
                minus = loss()
                parameter[index] = original
                gradient[index] = (plus - minus) / 2e-6
            numerical.append(gradient)
        hp, hn = layer.train_pair(positive, negative, 0.01, 2)
        np.testing.assert_allclose((weights - layer.weights) / 0.01, numerical[0], atol=1e-7)
        np.testing.assert_allclose((bias - layer.bias) / 0.01, numerical[1], atol=1e-7)
        np.testing.assert_allclose(hp, np.maximum(0, normalize(positive) @ weights + bias))
        np.testing.assert_allclose(hn, np.maximum(0, normalize(negative) @ weights + bias))

    def test_encoding_normalization_and_read_only_evaluation(self):
        x = np.array([[0.2, 0.4], [1.0, -0.5]])
        y = np.array([0, 1])
        np.testing.assert_array_equal(label_input(x, y)[:, 2:], np.eye(2))
        np.testing.assert_array_equal(normalize(np.zeros((1, 4))), np.zeros((1, 4)))
        model = ForwardForward()
        before = [(layer.weights.copy(), layer.bias.copy()) for layer in model.layers]
        g = model.layer_goodness(x)
        self.assertEqual(g.shape, (2, 2, 2))
        np.testing.assert_allclose(model.scores(x), g.sum(axis=2))
        result = model.evaluate(x, y)
        self.assertEqual(result['confusion'].sum(), len(y))
        for layer, (weights, bias) in zip(model.layers, before):
            np.testing.assert_array_equal(layer.weights, weights)
            np.testing.assert_array_equal(layer.bias, bias)

    def test_learning_on_unseen_moons(self):
        data = make_dataset()
        model = ForwardForward()
        initial = model.evaluate(data.test_x, data.test_y)['accuracy']
        for _ in range(800):
            model.train_epoch(data.train_x, data.train_y)
        accuracy = model.evaluate(data.test_x, data.test_y)['accuracy']
        self.assertGreater(accuracy, 0.93)
        self.assertGreater(accuracy - initial, 0.35)
        print(f"\nTestgenauigkeit: {initial:.1%} → {accuracy:.1%}")


if __name__ == '__main__':
    unittest.main()
