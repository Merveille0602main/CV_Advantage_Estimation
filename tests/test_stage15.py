"""Portable Stage 15 checks that need no training data, simulator or PyTorch."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import verify_stage15 as audit


class PublicationTests(unittest.TestCase):
    def test_frozen_predictions_and_primary_estimates(self):
        audit.quick()

    def test_ties_and_ambiguous_labels(self):
        # Both rows have two positives, two negatives and two ambiguous cases.
        # Equal scores produce AUC .5, AP equal to prevalence and zero gain.
        values = np.array([[.9, .7, .8, .8, .9, .7],
                           [.4, .6, .5, .5, .6, .4]])
        result = audit.direct_metrics(np.zeros_like(values), values)
        self.assertEqual((result["rows"], result["pos"], result["cls_scenes"]), (8, 4, 2))
        self.assertEqual(result["auroc"], .5)
        self.assertEqual(result["ap"], .5)
        self.assertAlmostEqual(result["gain"], 0)
        perfect = audit.direct_metrics(values, values)
        self.assertEqual(perfect["auroc"], 1)
        self.assertEqual(perfect["ap"], 1)
        self.assertAlmostEqual(perfect["gain"], .1)

    def test_only_floating_metrics_allow_roundoff(self):
        with TemporaryDirectory() as temp:
            a, b = [Path(temp) / name for name in ("recomputed.csv", "release.csv")]
            header = "n,auroc,ap\n"
            b.write_text(header + "240,0.6,\n", encoding="utf-8-sig")
            a.write_text(header + "240,0.60000000001,\n", encoding="utf-8")
            audit.check_parallel_csv(a, b)
            for row in ("240,0.600001,", "240,0.6,0", "240.0,0.6,", "240,nan,", ""):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    a.write_text(header + row, encoding="utf-8")
                    audit.check_parallel_csv(a, b)


if __name__ == "__main__":
    unittest.main()
