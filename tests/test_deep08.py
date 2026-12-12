import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep08 as lab


class ScalingTest(unittest.TestCase):
    def test_local_fit_in_log_space(self):
        n, loss = lab.minimum(8, (2.51, 2.48, 2.75))
        self.assertAlmostEqual(math.log2(n/8), -.4)
        self.assertAlmostEqual(loss, 2.456)

    def test_reject_flat_and_boundary(self):
        for losses in [(1, 1, 1), (2, 1, .9), (0, 1, 0), (1, float('nan'), 1)]:
            with self.assertRaises(ValueError):
                lab.minimum(2, losses)
        with self.assertRaises(ValueError):
            lab.log_fit([(1, 2), (1, 3)])

    def test_train_only_slope(self):
        a, b, n = lab.estimate(lab.FIT, 64)
        self.assertAlmostEqual(a, .5)
        self.assertAlmostEqual(b, .1/3)
        self.assertAlmostEqual(n, 8*2**(.1/3))

    def test_budget_conservation(self):
        for q in (0, 1, 4, 16):
            for plan in lab.candidates(64, q):
                self.assertAlmostEqual(plan.n * (plan.d+q), 64)
                self.assertGreater(plan.d, 0)

    def test_lifetime_optimum(self):
        for q, n in ((0, 8), (4, 4), (16, 2)):
            plans = lab.candidates(64, q)
            self.assertEqual(min(plans, key=lambda p: p.loss).n, n)
        self.assertEqual(lab.candidates(64, 32), [])
        with self.assertRaises(ValueError):
            lab.candidates(64, -1)


if __name__ == '__main__':
    unittest.main()
