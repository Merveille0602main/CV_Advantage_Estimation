"""Synthetic invariants for the independent Stage 15 physical reference."""
import unittest
import numpy as np

from progress15 import classify, quantity


def fixture(task=0):
    n = 1 if task == 2 else 2
    xyz = np.zeros((21,n,3))
    xyz[:,1:,1] = .28
    return dict(task=task, xyz=xyz, ee=np.tile([0.,0.,.08],(21,1)),
                dest=xyz + [.2,0.,0.], grip=np.tile([.04,-.04], (21,1)),
                fingers=np.zeros((21,n,2),bool), goals=np.zeros((21,2),bool),
                door=np.full(21, -1.6) if task == 2 else np.zeros(21),
                items=["objA","objB"][:n], motion_mm=np.zeros(n))


class TestProgress(unittest.TestCase):
    def test_stationary_and_empty(self):
        f = fixture()
        self.assertEqual(classify(f)["progress_label"], 0)
        f["grip"][-5:] = [.002,-.002]
        self.assertEqual(classify(f)["reason"], "closed_empty")

    def test_hold_lift_carry(self):
        f = fixture(5)
        f["fingers"][-5:,0] = True
        self.assertEqual(classify(f)["reason"], "bilateral_grasp")
        f["xyz"][-5:,0,2] = .05
        self.assertEqual(classify(f)["reason"], "lifted")
        f["motion_mm"][0] = 55
        f["xyz"][:,:,2] = 0.
        f["xyz"][-5:,0,0] = .08
        self.assertEqual(classify(f)["reason"], "carried_closer")

    def test_goals(self):
        for t, reason in [(0, "placed_on_plate"),(2,"in_microwave"),(5,"in_basket")]:
            f = fixture(t)
            f["goals"][-1,0] = True
            self.assertIsNone(classify(f)["progress_label"])
            f["goals"][-3:,0] = True
            self.assertEqual(classify(f)["reason"], reason)
            f["goals"][:,0] = ~f["goals"][:,0]
            self.assertEqual(classify(f)["progress_label"], -1)

    def test_door_gated_by_cup(self):
        f = fixture(2)
        f["door"][-5:] += .3
        self.assertIsNone(classify(f)["progress_label"])
        f["goals"][:,0] = True
        self.assertEqual(classify(f)["reason"], "closing_door")
        f["door"][-5:] -= .6
        self.assertEqual(classify(f)["reason"], "opening_door")

    def test_slip_vs_intended_release(self):
        f = fixture(0)
        f["fingers"][:10,0] = True
        f["motion_mm"][0] = 50
        f["xyz"][10:,0,2] = -.05
        self.assertEqual(classify(f)["reason"], "dropped_away_from_goal")
        f["xyz"][10:,0,0] = .19
        self.assertIsNone(classify(f)["progress_label"])

    def test_approach_alone_and_initial_contact_boundary(self):
        f = fixture()
        f["ee"][0,0] = -.12
        self.assertEqual(classify(f)["reason"], "approach_only")
        f["initial_flip"] = True
        f["goals"][4:,0] = True
        self.assertIsNone(classify(f)["progress_label"])

    def test_quantity_is_chosen_from_start(self):
        f = fixture()
        a = quantity(f, classify(f))
        f["fingers"][-3:,0] = True
        b = quantity(f, classify(f))
        self.assertEqual(a["quantity"], b["quantity"])
        self.assertEqual((a["value"], b["value"]), (0., 1.))
        f["fingers"][-1] = False
        self.assertIsNone(quantity(f, classify(f))["value"])

    def test_lift_and_carry_saturate(self):
        f = fixture()
        f["fingers"][:,0] = True
        f["xyz"][-3:,0,2] = .1
        self.assertEqual(quantity(f, classify(f))["value"], 35.)
        f["motion_mm"][0] = 100
        f["xyz"][-3:,0,0] = .19
        self.assertEqual(quantity(f, classify(f))["value"], 155.)

    def test_placement_does_not_reward_distance(self):
        f = fixture()
        f["fingers"][:,0] = True
        f["dest"][:,0,0] = .03
        f["xyz"][-3:,0,0] = .03
        self.assertEqual(quantity(f, classify(f))["value"], 0.)
        f["fingers"][-3:,0] = False
        self.assertIsNone(quantity(f, classify(f))["value"])
        f["goals"][-3:,0] = True
        self.assertEqual(quantity(f, classify(f))["value"], 1.)

    def test_door_quantity_requires_continuous_cup(self):
        f = fixture(2)
        f["goals"][:,0] = True
        f["door"][-3:] += .3
        self.assertEqual(quantity(f, classify(f))["value"], .3)
        f["goals"][5,0] = False
        self.assertIsNone(quantity(f, classify(f))["value"])

    def test_no_future_information(self):
        f = fixture()
        before = classify(f, 10)
        f["xyz"][11:] = 1.
        f["goals"][11:] = True
        f["fingers"][11:] = True
        self.assertEqual(classify(f, 10), before)
        self.assertNotEqual(classify(f), before)


if __name__ == "__main__":
    unittest.main()
