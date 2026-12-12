"""Offline regression checks for the week 2 sharding lab."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep02 as lab


class ShardedMath(unittest.TestCase):
    def test_backward_matches_numerical_derivative(self):
        # No ReLU input near a kink. Differentiate the reference loss independently.
        def objective(w):
            return sum((max(0., x*w[0] + z*w[2])*w[4]
                        + max(0., x*w[1] + z*w[3])*w[5] - y)**2 / 4
                       for x, z, y in lab.SAMPLES)

        for w in (lab.INITIAL, (1., -1., 0.25, -2., 0.5, 2.0)):
            grads, _ = lab.sharded_step(lab.split(w), lab.SAMPLES)
            for i, g in enumerate(lab.gather(grads)):
                left, right = list(w), list(w)
                left[i] -= 1e-6
                right[i] += 1e-6
                self.assertAlmostEqual(g, (objective(right)-objective(left))/2e-6, places=7)

    def test_hand_gradient_shard_ownership_and_global_clip(self):
        grads, correct = lab.sharded_step(lab.split(lab.INITIAL), lab.SAMPLES)
        self.assertEqual(grads, ((-.5, -1., -.5), (.5, 1., .5)))
        self.assertAlmostEqual(correct[0][2], 1 + .05/math.sqrt(3))
        _, wrong = lab.sharded_step(lab.split(lab.INITIAL), lab.SAMPLES, local_clip=True)
        self.assertAlmostEqual(wrong[0][2], 1 + .05/math.sqrt(1.5))
        self.assertGreater(wrong[0][2], correct[0][2])

    def test_multiple_updates_match_full_model(self):
        full, parts = lab.INITIAL, lab.split(lab.INITIAL)
        for samples in [lab.SAMPLES, ((-1., 1., 2.), (1., 3., 1.))] * 6:
            expected_grad, full = lab.reference(full, samples)
            actual_grad, parts = lab.sharded_step(parts, samples)
            for a, b in zip(lab.gather(parts), full, strict=True):
                self.assertAlmostEqual(a, b, places=12)
            for a, b in zip(lab.gather(actual_grad), expected_grad, strict=True):
                self.assertAlmostEqual(a, b, places=12)


class ShardedSchedule(unittest.TestCase):
    def test_default_budget_and_traffic(self):
        cases = {"ddp": (264, 32), "opt": (168, 48), "reshard": (166, 96),
                 "prefetch": (174, 96), "keep": (176, 64), "defer": (182, 80)}
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                peak, _, sent = lab.summary(lab.timeline(mode))
                self.assertEqual((peak.total, sent), expected)

    def test_prefetch_one_group_and_release_after_reduce(self):
        events = lab.timeline("prefetch", microbatches=1)
        by_label = {e.label: e.live for e in events}
        self.assertEqual(by_label["forward A"], ("wA", "wB", "xA"))
        self.assertEqual(by_label["backward B"], ("gB", "wA", "wB", "xA", "xB"))
        self.assertEqual(by_label["reduce B"], ("gB", "wA", "xA"))
        self.assertEqual(by_label["done B"], ("wA", "xA"))
        self.assertFalse(by_label["update"])

    def test_deferred_reduction_carries_gradients_not_activations(self):
        events = lab.timeline("defer", microbatches=3)
        second = next(e for e in events if e.micro == 2 and e.label == "gather A")
        self.assertEqual(second.live, ("gA", "gB", "gC", "wA"))
        self.assertEqual([e.micro for e in events if e.op == "RS"], [3, 3, 3])
        self.assertEqual(lab.summary(events)[1], {"RS": 3, "AG": 18})
        self.assertEqual(lab.timeline("defer", microbatches=1),
                         lab.timeline("reshard", microbatches=1))

    def test_fixed_tokens_four_ranks(self):
        peak, calls, sent = lab.summary(lab.timeline("reshard", dp=4, tokens=512))
        self.assertEqual(calls, {"AG": 12, "RS": 6})
        self.assertEqual(peak.total, 64 + 3 + 16 + 16)
        self.assertEqual(sent, 6 * 32 * 3/4)

    def test_invalid_settings(self):
        for args in (("missing",), ("ddp", 3), ("keep", 2, 0), ("defer", 2, 1, 0)):
            with self.assertRaises(ValueError):
                lab.timeline(*args)


if __name__ == "__main__":
    unittest.main()
