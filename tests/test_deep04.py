"""Week 4. Run python3 -B -m unittest discover -s tests -p test_deep04.py -v."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep04 as lab


class RotaryGroupedDecoder(unittest.TestCase):
    def test_rotary_sign_frequency_and_relative_distance(self):
        # The second pair in d=4 rotates at 1/100 of the first pair's frequency.
        r = lab.rope([1., 0., 1., 0.], 1)
        for x, y in zip(r, (math.cos(1), math.sin(1), math.cos(.01), math.sin(.01))):
            self.assertAlmostEqual(x, y)
        q, k = [1., 0., 0., 0.], [0., 1., 0., 0.]
        for offset in (0, 13, 100):
            score = lab.dot(lab.rope(q, 3 + offset), lab.rope(k, 1 + offset))
            self.assertAlmostEqual(score, math.sin(2))
        with self.assertRaises(ValueError):
            lab.rope([1., 2., 3.], 1)

    def test_page_merge_combines_normalizers_not_page_means(self):
        # Scores 1000, 1000 and 1000+ln(2) give masses 1:1:2.
        def entry(score, value):
            return [[score, 0., 0., 0.]], [[value] * 4]
        pages = [[entry(1000, 1), entry(1000, 3)], [entry(1000 + math.log(2), 8)]]
        for order in (pages, pages[::-1]):
            for value in lab.attend([2., 0., 0., 0.], 0, order):
                self.assertAlmostEqual(value, 5.)
        # With all scores equal, the short tail page must have only 1/3 of the mass.
        self.assertEqual(lab.attend([0.] * 4, 0, pages), [4.] * 4)

    def test_prefix_invariance_and_arbitrary_page_boundaries(self):
        tokens = [8, 3, 1, 1, 5, 7, 11]
        for groups in (1, 2, 4):
            model = lab.Model(groups, seed=91)
            reference = model.full(tokens)
            self.assertEqual(reference[:4], model.full(tokens[:4]))
            for size in (1, 2, 3, 7, 8):
                cache = lab.Paged(model, size)
                for token, logits in zip(tokens, reference, strict=True):
                    actual = cache.append(token)
                    for x, y in zip(actual, logits, strict=True):
                        self.assertAlmostEqual(x, y, places=12)
                self.assertEqual(len(set(cache.table)), math.ceil(len(tokens) / size))
                self.assertEqual(sum(map(len, cache.storage.values())), len(tokens))

    def test_step_boundary_does_not_write_last_sample(self):
        one = lab.run(steps=1)
        self.assertEqual(one["projected"], (3, 3))
        self.assertEqual(one["pairs_per_head"], (6, 6))
        self.assertIsNone(one["cases"]["reset"]["first"])
        six = lab.run()
        self.assertEqual(six["outputs"], [11, 5, 8, 12, 12, 12])
        self.assertEqual(six["table"], [2, 0, 1])
        self.assertEqual(six["projected"], (33, 8))
        self.assertEqual(six["pairs_per_head"], (116, 36))
        self.assertEqual((six["bf16_live"], six["bf16_allocated"]), (256, 288))
        self.assertEqual((six["last_flops"], six["last_bytes"]), (512, 320))

    def test_fault_localization_and_blind_spots(self):
        cases = lab.run()["cases"]
        self.assertIsNone(cases["reverse"]["first"])
        self.assertEqual(cases["reset"]["first"], 3)
        self.assertGreater(cases["reset"]["max_error"], .08)
        self.assertEqual(cases["reset"]["flips"], 0)
        self.assertEqual(cases["modulo"]["first"], 0)
        self.assertEqual(cases["shift_v"]["first"], 1)
        self.assertIsNone(lab.run(page_size=1)["cases"]["shift_v"]["first"])
        for h in (1, 4):
            self.assertIsNone(lab.run(kv_heads=h)["cases"]["modulo"]["first"])

    def test_nonfinite_nonleading_logit_must_fail(self):
        append = lab.Paged.append

        def corrupt(cache, token):
            result = list(append(cache, token))
            result[4] = math.nan
            return result

        with patch.object(lab.Paged, "append", corrupt), self.assertRaises(ArithmeticError):
            lab.run(steps=1)

    def test_invalid_group_and_page_layouts(self):
        with self.assertRaises(ValueError):
            lab.Model(kv_heads=3)
        with self.assertRaises(ValueError):
            lab.Paged(lab.Model(), page_size=0)
        with self.assertRaises(ValueError):
            lab.run(steps=0)


if __name__ == "__main__":
    unittest.main()
