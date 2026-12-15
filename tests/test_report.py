"""Check the compact publication, including the two versioned NumPy inputs."""
import csv
import hashlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/minerva_option2_followup/14_advantage_check"


class ReportTests(unittest.TestCase):
    def test_frozen_files(self):
        lines = (REPORT / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(lines), 33)
        for line in lines:
            expected, name = line.split(maxsplit=1)
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((REPORT / name).read_bytes()).hexdigest(), expected)

    def test_scenes_and_splits(self):
        with (REPORT / "method/scene_audit.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 300)
        self.assertEqual(len({r["scene"] for r in rows}), 300)
        self.assertEqual(sum(int(r["k"]) >= 10 for r in rows), 240)
        self.assertEqual(sum(int(r["repeats"]) * 6 for r in rows), 17280)
        self.assertEqual(sum(r["backend"] == "EGL5090" for r in rows), 164)

    def test_held_panel(self):
        with (REPORT / "results/metrics.csv").open(newline="") as f:
            held = [r for r in csv.DictReader(f) if r["panel"] == "held" and r["subgroup"] == "all"]
        self.assertEqual({r["n"] for r in held}, {"240"})
        models = {r["model"] for r in held}
        self.assertEqual(len(models), 48)
        self.assertTrue({"random", "translation", "success_5", "hybrid"} <= models)
        self.assertEqual(len(held), 192)
        for model in models:
            self.assertEqual({r["h"] for r in held if r["model"] == model}, {"1", "5", "10", "20"})
