"""Cross-check low-precision rounding, constrained minimizers and adversarial examples."""
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep05 as lab


class MixedPrecision(unittest.TestCase):
    def test_ieee_half_against_struct(self):
        for x in (0., 1e-8, -2**-24, 2**-14, .01, 1+2**-11, 1+3*2**-11, 65504.):
            with self.subTest(x=x):
                reference, = struct.unpack("e", struct.pack("e", x))
                self.assertEqual(lab.cast(x, "fp16"), reference)
        with self.assertRaises(OverflowError):
            lab.cast(65520., "fp16")

    def test_same_exponent_range_different_resolution(self):
        self.assertEqual(lab.cast(1e-8, "fp16"), 0.)
        self.assertGreater(lab.cast(1e-8, "bf16"), 0.)
        # At 1 the BF16 midpoint rounds to the even endpoint.
        self.assertEqual(lab.cast(1 + 2**-8, "bf16"), 1.)
        self.assertEqual(lab.cast(1 + 3*2**-8, "bf16"), 1 + 2**-6)

    def test_adding_one_stops_at_the_first_even_midpoint(self):
        self.assertEqual(lab.accumulate(5000, 1., "fp16", "fp16"), (2048., 2049))
        self.assertEqual(lab.accumulate(5000, 1., "bf16", "bf16"), (256., 257))
        self.assertEqual(lab.accumulate(5000, 1., "bf16", "fp32"), (5000., None))

    def test_wider_accumulation_preserves_but_cannot_correct_input(self):
        self.assertEqual(lab.accumulate(1000, .01, "bf16", "bf16"), (4., 351))
        value, stalled = lab.accumulate(1000, .01, "fp16", "fp32")
        self.assertIsNone(stalled)
        self.assertEqual(value, 1000 * lab.cast(.01, "fp16"))
        self.assertGreater(value, 10.)


class Compensation(unittest.TestCase):
    def test_stationarity_and_cost_after_every_pivot(self):
        # Irregular full-rank example. Check the complete objective independently.
        w = (.35, -.42, .89, 8.1)
        x = [(1, 2, 3, -2), (2, 2, 1, 0), (-4, 0, 3, 0), (1, -2, 5, 1)]
        damping = .07
        result, trace = lab.compensate(w, x, damping)
        self.assertEqual(result[-1], 7)
        total = 0.
        for j, (_, _, state, increase) in enumerate(trace):
            total += increase
            self.assertEqual(state[:j+1], result[:j+1])
            self.assertAlmostEqual(total, lab.objective(w, state, x, damping), places=11)
            for k in range(j+1, len(w)):
                diff = [b-a for a, b in zip(w, state)]
                gradient = sum(row[k]*sum(v*d for v, d in zip(row, diff)) for row in x)/len(x)
                self.assertAlmostEqual(gradient + damping*diff[k], 0., places=11)

    def test_compensation_helps_then_hurts_after_sign_flip(self):
        cal, test = lab.sample_rows(.95), lab.sample_rows(-.95)
        w = (.49, .49)
        q, trace = lab.compensate(w, cal, .01)
        self.assertEqual(q, (0, 1))
        self.assertAlmostEqual(trace[0][2][1], .49 + .49*.95/1.01)
        self.assertAlmostEqual(lab.mse(w, q, cal), .02539)
        self.assertAlmostEqual(lab.mse(w, q, test), .97501)
        self.assertLess(lab.mse(w, (0, 0), test), lab.mse(w, q, test))

    def test_discrete_global_optimum_beats_greedy(self):
        x, w = lab.sample_rows(.95, 1.5), (.4, 0.)
        q, _ = lab.compensate(w, x, .01)
        exact = lab.exhaustive(w, x, .01)
        self.assertEqual(q, (0, 1))
        self.assertEqual(exact, (1, -1))
        self.assertAlmostEqual(lab.objective(w, q, x, .01), .2316)
        self.assertAlmostEqual(lab.objective(w, exact, x, .01), .1136)

    def test_degenerate_rows_require_damping(self):
        x = lab.sample_rows(1.)
        with self.assertRaisesRegex(ValueError, "singular"):
            lab.compensate((.49, .49), x, 0.)
        q, _ = lab.compensate((.49, .49), x, .01)
        self.assertTrue(math.isclose(lab.mse((.49, .49), q, x), .0004))

    def test_orthogonal_columns_reduce_to_round_to_nearest(self):
        w = (.8, -.37)
        self.assertEqual(lab.compensate(w, lab.sample_rows(0.), 0.)[0], (1, 0))
        with self.assertRaises(ValueError):
            lab.compensate(w, [(1, 2), (2,)], .1)


if __name__ == "__main__":
    unittest.main()
