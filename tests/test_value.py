"""Checkpoint and boundary tests for the same value API used by the critics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from advantage.schema import file_hash
from advantage.targets import n_step_scores
from advantage.value import ValuePredictor, fit_value
from tests.trajectory_fixtures import generate


class SharedValueTests(unittest.TestCase):
    def test_train_and_score_same_checkpoint_at_each_window(self):
        torch.set_num_threads(1)
        data = generate(40, 77)
        episode = data[-1]
        for method, n in (("mc", 1), ("nstep", 5), ("nstep", 10)):
            with self.subTest(method=method, n=n), tempfile.TemporaryDirectory() as directory:
                ckpt = Path(directory) / "value.pt"
                fit = fit_value(data[:-1], method=method, n=n, updates=25, seed=0)
                torch.save(fit, ckpt)
                before = file_hash(ckpt)
                predictor = ValuePredictor(ckpt)
                self.assertEqual(predictor.checkpoint["method"], method)
                self.assertEqual(predictor.checkpoint["n"], None if method == "mc" else n)
                values = predictor.predict(episode)
                future = predictor.predict(episode, next_obs=True)
                for window in (1, 5, 10, 20):
                    scores = n_step_scores(episode, values, future, window, fit["gamma"])
                    self.assertEqual(scores.shape, (len(episode),))
                    self.assertTrue(np.isfinite(scores).all())
                    self.assertAlmostEqual(scores[-1], episode.reward[-1] - values[-1])
                self.assertEqual(file_hash(ckpt), before)

    def test_mc_rejects_incomplete_return(self):
        ep = generate(1, 10)[0]
        ep.terminated[-1] = False
        ep.truncated[-1] = True
        ep.remaining_steps = ep.remaining_steps + 30
        with self.assertRaisesRegex(ValueError, "truncated"):
            fit_value([ep], updates=1)


if __name__ == "__main__":
    unittest.main()
