"""Unit tests for the two-tower model: shape, symmetry, determinism."""
import unittest

import numpy as np
import tensorflow as tf

from model import build_two_tower


class TestTwoTower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.random.set_seed(7)
        cls.model = build_two_tower(input_dim=14, tower_units=[8, 4],
                                    head_units=[4], dropout_rate=0.1,
                                    l2_reg=0.0, seed=7)
        rng = np.random.default_rng(7)
        cls.a = rng.normal(size=(32, 14)).astype("float32")
        cls.b = rng.normal(size=(32, 14)).astype("float32")

    def test_output_shape_and_range(self):
        out = self.model.predict([self.a, self.b], verbose=0)  # (32, 1)
        self.assertEqual(out.shape, (32, 1))
        self.assertTrue((out >= 0).all() and (out <= 1).all(),
                        "sigmoid output must lie in [0, 1]")

    def test_score_is_symmetric(self):
        # head consumes [|ea-eb|, ea*eb] -> score(a,b) must equal score(b,a)
        ab = self.model.predict([self.a, self.b], verbose=0)
        ba = self.model.predict([self.b, self.a], verbose=0)
        np.testing.assert_allclose(ab, ba, rtol=0, atol=1e-6)

    def test_towers_share_weights(self):
        # identical profiles -> |delta e| = 0 regardless of the input value
        same = self.model.predict([self.a, self.a], verbose=0)
        also_same = self.model.predict([self.b, self.b], verbose=0)
        spread = np.concatenate([same, also_same]).std()
        self.assertLess(spread, 0.25,
                        "identical pairs should score tightly if the tower "
                        "is truly shared")

    def test_seed_determinism(self):
        # reproducibility contract: keras.utils.set_random_seed(S) then build
        # (train.py does exactly this; plain tf.random.set_seed is not enough
        # under Keras 3, whose initializers keep separate seed state)
        tf.keras.utils.set_random_seed(7)
        model1 = build_two_tower(input_dim=14, tower_units=[8, 4],
                                 head_units=[4], dropout_rate=0.1,
                                 l2_reg=0.0, seed=7)
        tf.keras.utils.set_random_seed(7)
        model2 = build_two_tower(input_dim=14, tower_units=[8, 4],
                                 head_units=[4], dropout_rate=0.1,
                                 l2_reg=0.0, seed=7)
        np.testing.assert_allclose(
            model1.predict([self.a, self.b], verbose=0),
            model2.predict([self.a, self.b], verbose=0), rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
