"""Independent checks of the MLA rearrangement and cache accounting."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import kv


class LatentAttention(unittest.TestCase):
    def test_hand_computed_probability_and_scale(self):
        # P=2, R=2, C=1. The logit gap is ln(3) and values are 0 and 4.
        head = kv.Head(((2 * math.log(3),), (0.,)), ((4.,),))
        cache = [kv.Entry((x,), (0., 0.)) for x in (0., 1.)]
        args = head, (1., 0.), (0., 0.), cache
        self.assertAlmostEqual(kv.expanded(*args)[0], 3)
        self.assertAlmostEqual(kv.absorbed(*args)[0], 3)
        self.assertGreater(abs(kv.absorbed(*args, wrong_scale=True)[0] - 3), .1)

    def test_position_alone_can_choose_the_value(self):
        head = kv.Head(((0.,), (0.,)), ((1.,),))
        cache = [kv.Entry((float(i),), kv.rotate((1., 0.), i)) for i in range(2)]
        qr = kv.rotate((1., 0.), 1)
        expected = 1 / (1 + math.exp((math.cos(1) - 1) / 2))
        for path in (kv.expanded, kv.absorbed):
            self.assertAlmostEqual(path(head, (0., 0.), qr, cache)[0], expected)

    def test_agree_for_every_prefix_and_detect_fault(self):
        for width in (1, 2, 5, 11):
            with self.subTest(width=width):
                gap = kv.compare(13, width, seed=17)
                self.assertLess(gap["absorbed"], 1e-12)
                if width == 2:
                    self.assertLess(gap["wrong_scale"], 1e-12)
                else:
                    self.assertGreater(gap["wrong_scale"], .001)

    def test_one_token_hides_scale_error(self):
        self.assertLess(kv.compare(length=1)["wrong_scale"], 1e-12)

    def test_rotary_width_and_projection_shape(self):
        with self.assertRaises(ValueError):
            kv.rotate((1.,), 0)
        with self.assertRaises(ValueError):
            kv.project(((1., 2.),), (3.,))

    def test_latent_replicates_across_tensor_parallel_ranks(self):
        self.assertEqual(kv.cache_bytes(1, 1), (61 * 81920, 61 * 1152))
        full, latent = kv.cache_bytes(8)
        self.assertEqual(full, 4880 * 2**20)
        self.assertEqual(latent, 549 * 2**20)
        full, latent = kv.cache_bytes(128)
        self.assertLess(full, latent)
        for tp in (0, 3, -1):
            with self.assertRaises(ValueError):
                kv.cache_bytes(tp)
