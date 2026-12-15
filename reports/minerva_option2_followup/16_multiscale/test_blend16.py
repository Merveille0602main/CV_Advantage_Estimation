"""Small pure NumPy checks for the stage-16 score rules."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend16 as b


class BlendTest(unittest.TestCase):
    def test_equal_and_phase(self):
        p = np.tile([1., 2., 3., 5.], (2, 6, 3, 1))
        z = b.scores(p, np.array([["carry"], ["reach_grasp"]]))
        np.testing.assert_allclose(z["phase"][0], 1.)
        np.testing.assert_allclose(z["phase"][1], 5.)
        np.testing.assert_allclose(z["equal"], 2.75)
        np.testing.assert_allclose(z["invvar"], z["equal"])
        np.testing.assert_allclose(b.window_weights(p), .25)

    def test_inverse_variance_and_single_clip(self):
        # Seed columns have unbiased sample variances 0, 1, 4, and 9.
        p = np.array([[2., 1., 5., 4.], [2., 2., 3., 7.], [2., 3., 1., 10.]])
        weights = 1 / (np.array([0., 1., 4., 9.]) + b.EPS)
        np.testing.assert_allclose(b.window_weights(p), weights / weights.sum())
        s = b.scores(p)
        self.assertNotIn("phase", s)
        self.assertAlmostEqual(s["invvar"], np.average([2., 2., 3., 7.], weights=weights))
        paired = b.scores(np.stack([p, p * 100]))
        for method, score in s.items():
            self.assertAlmostEqual(score, paired[method][0])
            self.assertAlmostEqual(score, b.scores(p[::-1])[method])

    def test_invalid_inputs(self):
        for bad in [np.zeros((3, 3)), np.zeros((1, 4)), np.full((3, 4), np.nan)]:
            with self.assertRaises(ValueError):
                b.scores(bad)
        with self.assertRaises(ValueError):
            b.scores(np.zeros((3, 4)), "unknown")

    def test_margin_ties_and_repeated_scenes(self):
        # A has a correct large-margin example and an incorrect boundary
        # example. B has a correct boundary example and a masked example.
        mask = np.array([[True, True], [True, False]])
        margin = np.array([[.8, .5], [.5, 1.]])
        right = np.array([[True, False], [True, True]])
        w = np.array([[1., 1.], [2., 1.], [0., 1.], [1., 0.]])
        budget = np.array([2., 3., 1., 0.])
        z = b.margin_control(w, mask, margin, right, budget)
        np.testing.assert_allclose(z, [.75, 7/9, 1., np.nan], equal_nan=True)
        self.assertTrue(np.isnan(b.margin_control(w, ~np.ones_like(mask), margin, right, budget)).all())


if __name__ == "__main__":
    unittest.main()
