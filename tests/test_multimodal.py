import unittest
from dataclasses import replace

import numpy as np

from advantage.multimodal import with_context, with_previous_observation
from advantage.schema import Episode
from advantage.targets import n_step_targets


class MultimodalTests(unittest.TestCase):
    def setUp(self):
        self.ep = Episode("trial", "init1", "task", "policy",
                          [[1], [2], [3]], [[2], [3], [4]], [[0], [1], [2]],
                          [0, 0, 1], [False, False, True], [False] * 3, [5, 4, 3])
        self.cond = np.array([[10, 11], [20, 21], [30, 31]])

    def test_causal_stack_does_not_change_source(self):
        ep = with_context(with_previous_observation(self.ep), self.cond, name="vision")
        np.testing.assert_array_equal(ep.obs, [[1, 1, 10, 11], [2, 1, 20, 21], [3, 2, 30, 31]])
        np.testing.assert_array_equal(ep.next_obs[:-1], ep.obs[1:])
        np.testing.assert_array_equal(ep.next_obs[-1], [4, 3, 0, 0])
        for field in ("action", "reward", "terminated", "truncated", "remaining_steps"):
            np.testing.assert_array_equal(getattr(ep, field), getattr(self.ep, field))
        self.assertEqual(self.ep.obs.shape, (3, 1))
        self.assertEqual(self.ep.metadata, {})
        np.testing.assert_allclose(n_step_targets(ep, [0, 0, 1e6], n=3, gamma=0.9),
                                   [0.81, 0.9, 1.0])

    def test_truncation_needs_actual_final_context(self):
        truncated = replace(self.ep, terminated=[False] * 3, truncated=[False, False, True])
        with self.assertRaisesRegex(ValueError, "truncation"):
            with_context(truncated, self.cond, name="vision")
        ep = with_context(truncated, self.cond, name="vision", final_context=[40, 41])
        np.testing.assert_array_equal(ep.next_obs[-1], [4, 40, 41])
        self.assertEqual(n_step_targets(ep, [0, 0, 4], n=1, gamma=0.5)[-1], 3)

    def test_bad_features_rejected(self):
        for bad in (self.cond[:2], self.cond[:, :0], np.zeros(3), np.full((3, 1), np.nan)):
            with self.assertRaises(ValueError):
                with_context(self.ep, bad, name="vision")
        for last in ([1], [np.nan, 0]):
            with self.assertRaises(ValueError):
                with_context(self.ep, self.cond, name="vision", final_context=last)
