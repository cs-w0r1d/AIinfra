"""Gradient checks for week 1. No autograd or network required."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep01 as attn


class TiledGradients(unittest.TestCase):
    def test_hand_calculated_large_peak(self):
        q = [[1.0]]
        k = [[1000.0], [1000.0 + math.log(3)]]
        v = [[2.0], [6.0]]
        out, lse = attn.forward(q, k, v, [2], 1)
        self.assertAlmostEqual(out[0][0], 5.0, places=11)
        self.assertAlmostEqual(lse[0], 1000 + math.log(4), places=11)
        (dq, dk, dv), rows, visits = attn.backward(q, k, v, [[1.0]], [2], out, lse, 1)
        self.assertAlmostEqual(dq[0][0], 0.75 * math.log(3), places=9)
        self.assertLess(attn.max_error(dk, [[-0.75], [0.75]]), 1e-12)
        self.assertLess(attn.max_error(dv, [[0.25], [0.75]]), 1e-12)
        self.assertAlmostEqual(rows[0], 0, places=11)
        self.assertEqual(visits, 4)

    def test_masked_row_and_invisible_giant_key(self):
        q, k, v = [[2.0], [1.0]], [[0.0], [10000.0]], [[3.0], [999.0]]
        ends = [0, 1]
        out, lse = attn.forward(q, k, v, ends, 2)
        self.assertEqual(out, [[0.0], [3.0]])
        self.assertEqual(lse, [-math.inf, 0.0])
        (dq, dk, dv), rows, visits = attn.backward(
            q, k, v, [[99.0], [-2.0]], ends, out, lse, 2)
        self.assertEqual(dq, [[0.0], [0.0]])
        self.assertEqual(dk, [[0.0], [0.0]])
        self.assertEqual(dv, [[-2.0], [0.0]])
        self.assertEqual(rows, [0.0, 0.0])
        self.assertEqual(visits, 2)

    def test_multiple_queries_contribute_to_the_same_value(self):
        q, k = [[0.0], [0.0]], [[0.0]] * 5
        v = [[float(i)] for i in range(5)]
        out, lse = attn.forward(q, k, v, [4, 5], 3)
        self.assertEqual(out, [[1.5], [2.0]])
        (_, _, dv), _, visits = attn.backward(
            q, k, v, [[4.0], [10.0]], [4, 5], out, lse, 3)
        self.assertLess(attn.max_error(dv, [[3.0]] * 4 + [[2.0]]), 1e-12)
        self.assertEqual(visits, 18)

    def test_finite_differences_cover_tail_tiles_and_distinct_value_dimension(self):
        for dense in (True, False):
            q, k, v, go, ends = attn.example(17, dense)
            numeric = attn.finite_difference(q, k, v, go, ends, 1e-5)
            self.assertEqual((q, k, v, go, ends), attn.example(17, dense))
            for tile in (1, 3, 9):
                with self.subTest(dense=dense, tile=tile):
                    out, lse = attn.forward(q, k, v, ends, tile)
                    self.assertLess(attn.max_error(out, attn.reference(q, k, v, ends)), 1e-12)
                    grads, rows, visits = attn.backward(q, k, v, go, ends, out, lse, tile)
                    for got, want in zip(grads, numeric, strict=True):
                        self.assertLess(attn.max_error(got, want), 1e-8)
                    self.assertLess(max(map(abs, rows)), 1e-12)
                    self.assertEqual(visits, 2 * sum(ends))

    def test_omitting_centering_breaks_only_the_score_path(self):
        q, k, v, go, ends = attn.example()
        out, lse = attn.forward(q, k, v, ends, 3)
        args = q, k, v, go, ends, out, lse, 3
        (dq, dk, dv), _, _ = attn.backward(*args)
        (bad_q, bad_k, bad_v), bad_rows, _ = attn.backward(*args, omit_delta=True)
        self.assertEqual(bad_v, dv)
        self.assertGreater(attn.max_error(dq, bad_q), 1e-3)
        self.assertGreater(attn.max_error(dk, bad_k), 1e-3)
        self.assertGreater(max(map(abs, bad_rows)), 0.3)

    def test_invalid_mask_or_tile_rejected(self):
        for ends, tile in (([-1], 1), ([2], 1), ([], 1), ([1], 0)):
            with self.subTest(ends=ends, tile=tile), self.assertRaises(ValueError):
                attn.forward([[1.0]], [[1.0]], [[1.0]], ends, tile)


if __name__ == "__main__":
    unittest.main()
