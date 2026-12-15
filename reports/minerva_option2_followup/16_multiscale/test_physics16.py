"""Invariants for the CPU replay and physical reference, using synthetic traces."""
import unittest
import numpy as np

from physics16 import summarize, rules


def scene(task=0):
    n = 1 if task == 2 else 2
    xyz = np.zeros((101, n, 3))
    xyz[:, 1:, 1] = .30
    return dict(task=task, xyz=xyz, ee=np.tile([0., 0., .08], (101, 1)),
                dest=xyz + [.2, 0., 0.], grip=np.tile([.04, -.04], (101, 1)),
                fingers=np.zeros((101, n, 2), bool), goals=np.zeros((101, 2), bool),
                door=np.full(101, -1.6) if task == 2 else np.zeros(101),
                items=["objA", "objB"][:n], motion_mm=np.zeros(n))


class TestPhysicalProgress(unittest.TestCase):
    def test_old_window_and_no_information_from_suffix(self):
        f = scene(5)
        f["fingers"][17:25, 0] = True
        old = rules.classify(f, 20)
        before = summarize(f, 20)
        self.assertEqual(before["first_stable_contact"], 19)
        self.assertEqual({k: before[k] for k in old}, old)
        f["goals"][21:] = True
        f["fingers"][21:] = True
        f["xyz"][21:] = .4
        self.assertEqual(before, summarize(f, 20, end=21))

    def test_success_stops_observation(self):
        f = scene()
        with self.assertRaises(ValueError):
            summarize(f, 60, end=44)
        f["goals"][44] = True
        f["xyz"][45:] = np.nan
        self.assertEqual(summarize(f, 40, end=44)["progress_label"], 0)
        self.assertEqual(summarize(f, 60, end=44)["reason"], "terminal_success")
        self.assertEqual(summarize(f, 100, end=44)["observed_steps"], 44)

    def test_release_near_goal_and_new_item(self):
        f = scene()
        f["fingers"][:30, 0] = True
        f["xyz"][9:30, 0, 2] = .06
        f["xyz"][28:, 0, 0] = .19
        f["fingers"][52:, 1] = True
        self.assertEqual(summarize(f, 20)["reason"], "lifted")
        self.assertIsNone(summarize(f, 40)["progress_label"])
        self.assertEqual(summarize(f, 60)["reason"], "different_object_contact")
        f["goals"][42:, 0] = True
        self.assertEqual(summarize(f, 60)["reason"], "placed_on_plate")
        self.assertEqual(summarize(f, 60)["first_goal_gain"], 44)

    def test_recovering_cup(self):
        f = scene(2)
        f["goals"][:, 0] = True
        f["door"][35:] += .25
        self.assertEqual(summarize(f, 40)["reason"], "closing_door")
        f["goals"][36, 0] = False
        self.assertIsNone(summarize(f, 60)["progress_label"])
        f["goals"][50:, 0] = False
        self.assertEqual(summarize(f, 60)["reason"], "lost_goal")

    def test_drop_is_not_success(self):
        f = scene()
        f["fingers"][:35, 0] = True
        f["xyz"][13:35, 0, 2] = .05
        self.assertEqual(summarize(f, 20)["first_stable_lift"], 15)
        self.assertEqual(summarize(f, 40)["progress_label"], -1)


if __name__ == "__main__":
    unittest.main()
