"""Run with python -B -m unittest test_conflicts16 from the report directory."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import conflicts16 as c


class TestConflicts(unittest.TestCase):
    def test_tie_accounting(self):
        signs = np.array([[[1,1,1,1],[1,0,1,-1],[0,1,1,1],[-1,-1,-1,-1]]])
        valid = np.ones((1,4), bool)
        paths = c.pattern_counts(signs, valid)
        self.assertEqual(len(paths),17)
        self.assertEqual([paths[k] for k in ("CCCC","EEEE","any_tie")],[1,1,2])
        counts = c.transition(signs,valid,np.ones((1,1)))
        self.assertEqual(counts["flips"],1)
        self.assertEqual(counts["first_correct"],1)
        self.assertEqual(counts["endpoint_ties"],1)
        self.assertEqual(counts["both_wrong"],1)
        self.assertEqual(counts["both_correct"],1)

    def test_extra_partial_and_conflict(self):
        base = [dict(index=10,j=j,h=20,phase="carry",progress_label="1",reason="test")
                for j in range(6)]
        extra = [dict(base[0],h=40),dict(base[1],h=40,progress_label="")]
        with patch.object(c.a,"read",side_effect=[base,extra]):
            _,_,prog,coverage = c.read_progress(np.array([10]),Path("test.csv"))
        self.assertEqual(coverage,{20:6,40:2})
        self.assertEqual(np.isfinite(prog[40]).sum(),1)
        with patch.object(c.a,"read",side_effect=[base,[dict(base[0],progress_label="0")]]):
            with self.assertRaises(ValueError):
                c.read_progress(np.array([10]),Path("test.csv"))

    def test_all_frozen_counts(self):
        ids,end,seeds,raw = c.read_inputs()
        _,_,prog,_ = c.read_progress(ids,None)
        panels = [("all",np.ones(len(ids),bool))]
        tables,refs = c.ref_analysis(ids,seeds.mean(0),seeds,raw,panels,0)
        main = tables["transitions"][0]
        self.assertEqual([main[k] for k in ("n","scenes","flips","flip_scenes",
                         "first_correct","last_correct","both_correct","both_wrong",
                         "endpoint_ties")],[465,90,207,80,80,127,166,80,12])
        self.assertEqual([r["flips"] for r in tables["pair_reversals"][:3]],[1212,852,360])
        split = [r for r in tables["halves"] if r["reference"]=="cost90" and
                 r["unit"]=="segment" and r["subset"]=="flip"]
        self.assertEqual(len(split),35)
        self.assertTrue(all(r["matching"]+r["opposite"]+r["tied"]==207 for r in split))
        self.assertAlmostEqual(np.mean([r["opposite"] for r in split]),57.914285714)
        metrics = c.evaluation(ids,seeds.mean(0),refs,prog,panels,0)
        physical = [r for r in metrics if r["reference"]=="progress_20"]
        self.assertTrue(all((r["n"],r["positive"],r["negative_scenes"],r["mixed_scenes"])
                            ==(725,678,11,0) for r in physical))
        np.testing.assert_allclose([r["auroc"] for r in physical],
            [.605441536434,.439841837695,.514843406766,.458702064897])
        np.testing.assert_allclose([r["ap"] for r in physical],
            [.933459452873,.896934385609,.915842880158,.898466737689])

    def test_common_progress_uses_identical_samples(self):
        ids,_,seeds,raw = c.read_inputs()
        _,_,prog,_ = c.read_progress(ids,None)
        for h in c.H[1:]:
            prog[h] = prog[20].copy()
            prog[h][h:h+30] = np.nan
        common = np.logical_and.reduce([np.isfinite(v) for v in prog.values()])
        rows = c.evaluation(ids,seeds.mean(0),{},prog,[("all",np.ones(len(ids),bool))],0)
        keep = [r for r in rows if r["cohort"]=="common_progress"]
        self.assertEqual(len(keep),16)
        self.assertTrue(all(r["n"]==common.sum() for r in keep))
        for h in c.H:
            self.assertEqual(len({r["auroc"] for r in keep if r["score_h"]==h}),1)


if __name__ == "__main__":
    unittest.main()
