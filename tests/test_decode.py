"""Cross-check sparse decode auditing and the offline layer planner."""
from itertools import product
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import decode


class SparseDecode(unittest.TestCase):
    def test_same_overlap_separate_current_values(self):
        trace = decode.example()
        weak = decode.audit(trace[1], trace[0], 4)
        hot = decode.audit(trace[4], trace[1], 4)
        self.assertEqual(weak.overlap, hot.overlap)
        self.assertEqual(hot.overlap, .75)
        self.assertAlmostEqual(weak.error, 2 * .03 / 3.03)
        self.assertAlmostEqual(hot.tv, .8)
        self.assertAlmostEqual(hot.error, 1.6)
        self.assertAlmostEqual(hot.bound, hot.error)

    def test_tv_bound_over_arbitrary_scores(self):
        rng = random.Random(336)

        def vector():
            return tuple(rng.uniform(-10., 10.) for _ in range(9))

        trace = [decode.Layer(vector(), vector(), vector()) for _ in range(6)]
        for a, b in product(trace, trace):
            for k in (1, 4, 9, 20):
                row = decode.audit(a, b, k)
                self.assertLessEqual(row.error, row.bound + 1e-13)
                if k >= 9:
                    self.assertEqual(row.error, 0.)

    def test_ties_and_masked_max(self):
        layer = decode.Layer((1., 1., 0.), (-1000., -1000., 1000.), (4., 4., 4.))
        self.assertEqual(decode.topk(layer, 1), (0,))
        self.assertEqual(decode.distribution(layer.logits, (0, 1)), (.5, .5, 0.))

    def test_planner_matches_exhaustive_search(self):
        trace = decode.example()
        patterns = ["F" + "".join(s) for s in product("FS", repeat=7)]
        for limit in (0., .05, 2.):
            def feasible(pattern):
                return all(r.error <= limit for r in decode.replay(trace, pattern, 4))

            plan = decode.plan(trace, 4, limit)
            self.assertTrue(feasible(plan))
            self.assertEqual(plan.count("F"), min(p.count("F") for p in patterns if feasible(p)))
        self.assertEqual(decode.plan(trace, 4, .05), "FSSSFSSS")

    def test_overhead_can_undo_savings(self):
        self.assertEqual(decode.speedup("FFFF", .5, .4), 1.)
        self.assertEqual(decode.speedup("FSSS", .5, .375), 1.)
        self.assertLess(decode.speedup("FSSS", .5, .4), 1.)

    def test_invalid_trace_or_config(self):
        trace = decode.example()
        for pattern in ("", "SFFFFFFF", "F", "FXXXXXXX"):
            with self.assertRaises(ValueError):
                decode.replay(trace, pattern, 4)
        for selected in ((), (-1,), (1, 1), (8,)):
            with self.assertRaises(ValueError):
                decode.distribution(trace[0].logits, selected)
        with self.assertRaises(ValueError):
            decode.plan(trace, 0, 1.)
        with self.assertRaises(ValueError):
            decode.plan(trace, 2, math.nan)
        with self.assertRaises(ValueError):
            decode.Layer((1.,), (math.inf,), (2.,))
        with self.assertRaises(ValueError):
            decode.speedup("FS", .5, -1.)
