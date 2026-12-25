"""Byte-level MXFP4 contracts and dot-product counterexamples."""
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import microscale as mx


class Format(unittest.TestCase):
    def test_all_codes_and_both_signs_of_zero(self):
        packed = bytes.fromhex("10 32 54 76 98 ba dc fe") * 2
        magnitudes = [0.0, .5, 1., 1.5, 2., 3., 4., 6.]
        values = (magnitudes + [-x for x in magnitudes]) * 2
        block = mx.encode(values, "floor")
        self.assertEqual(block, mx.Block(127, packed))
        self.assertEqual(block.restore(), values)
        self.assertEqual(math.copysign(1, block.restore()[8]), -1)

    def test_ties_and_one_ulp_neighbors(self):
        for i, mid in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
            even = i + i % 2
            self.assertEqual(mx.e2m1(mid), even)
            self.assertEqual(mx.e2m1(-mid), 8 | even)
            self.assertEqual(mx.e2m1(math.nextafter(mid, 0)), i)
            self.assertEqual(mx.e2m1(math.nextafter(mid, math.inf)), i + 1)
        self.assertEqual(mx.e2m1(-7), 15)

    def test_threshold_and_scale_extremes(self):
        for e in (-127, -40, 0, 20, 125):
            bound = math.ldexp(6, e)
            above = math.nextafter(bound, math.inf)
            self.assertEqual(mx.scale_byte(bound, "rceil"), 127 + e)
            self.assertEqual(mx.scale_byte(above, "rceil"), 128 + e)
            self.assertEqual(mx.scale_byte(above, "floor"), 127 + e)
        for mode in ("rceil", "floor"):
            zero = mx.encode([0.] * 32, mode)
            self.assertEqual(zero.scale, 2**-127)
            self.assertEqual(zero.restore(), [0.] * 32)
            self.assertEqual(mx.scale_byte(2**-140, mode), 0)
        self.assertEqual(mx.Block(254, bytes(16)).scale, 2**127)

    def test_malformed_data_is_rejected(self):
        for exponent, payload in ((-1, bytes(16)), (255, bytes(16)), (127, bytes(15))):
            with self.assertRaises(ValueError):
                mx.Block(exponent, payload)
        for bad in (math.nan, math.inf, -math.inf, 2**128):
            with self.assertRaises(ValueError):
                mx.encode([1.] * 31 + [bad], "floor")
        with self.assertRaises(ValueError):
            mx.encode([1.] * 31, "floor")
        with self.assertRaises(ValueError):
            mx.encode([1.] * 32, "foo")


class DotProduct(unittest.TestCase):
    def test_group_scales_before_reduction(self):
        # Identical unscaled codes, two different scale products.
        a = [mx.encode([v] * 32, "floor") for v in (1., 4.)]
        b = [mx.encode([v] * 32, "floor") for v in (1., 2.)]
        self.assertEqual(mx.block_dot(a, b), 32 * (1 + 8))
        with self.assertRaises(ValueError):
            mx.block_dot(a, b[:1])

    def test_rotation_preserves_float_dot_and_undoes_itself(self):
        rng = random.Random(336)
        a, b = [[rng.uniform(-5, 5) for _ in range(32)] for _ in range(2)]
        original = a.copy()
        self.assertAlmostEqual(mx.dot(mx.rotate(a), mx.rotate(b)), mx.dot(a, b), places=12)
        for x, y in zip(mx.rotate(mx.rotate(a)), a):
            self.assertAlmostEqual(x, y, places=12)
        self.assertEqual(a, original)

    def test_fewer_clips_can_give_larger_output_error(self):
        a, b = [7.5] + [.5] * 31, [1.] * 32
        x = mx.encode(a, "floor")
        y = mx.encode(a, "rceil")
        self.assertEqual(x.restore(), [6.] + [.5] * 31)
        self.assertEqual(y.restore(), [8.] + [0.] * 31)
        self.assertEqual(mx.dot(a, b), 23)
        self.assertEqual(mx.dot(x.restore(), b), 21.5)
        self.assertEqual(mx.dot(y.restore(), b), 8)

    def test_lower_peak_can_give_larger_output_error(self):
        x = [4.] + [0.] * 31
        w = [1.] + [0.] * 31
        self.assertLess(max(map(abs, mx.rotate(x))), 1.)
        for basis, expected in ((list, 4.), (mx.rotate, 4.5)):
            a, b = [mx.encode(basis(v), "rceil") for v in (x, w)]
            self.assertEqual(mx.block_dot([a], [b]), expected)


if __name__ == "__main__":
    unittest.main()
