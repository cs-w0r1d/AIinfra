"""Check the illustrated examples against the CPU labs and quiz source.

python3 -B -m unittest discover -s tests -p test_pictures.py -v
"""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labs"))
import w01
import w02
import w03
import w04
import w05
import w06
import w07
import w08


class IllustratedExamples(unittest.TestCase):
    def test_00_attention_then_vocabulary(self):
        x = [[1., 0.], [0., 1.]]
        for w, own, pct in [(math.sqrt(2) * math.log(2), 2/3, 73.11), (0., .5, 62.25)]:
            a, b = w01.reference(x[1], [[1., 0.], [0., w]], x)
            self.assertAlmostEqual(a, 1 - own)
            self.assertAlmostEqual(b, own)
            # Residual + ReLU on the first coordinate, then vocabulary softmax.
            left, right = a + max(0., a), 1 + b
            self.assertEqual(round(100 / (1 + math.exp(left - right)), 2), pct)

    def test_01_compute_and_memory_microseconds(self):
        for m, expected in [(1, (.112, 16.785)), (256, (28.633, 18.874))]:
            _, compute, memory = w01.gemm_model(m, 4096, 4096, 300, 2)
            self.assertEqual((round(compute, 3), round(memory, 3)), expected)

    def test_02_rank_mean_vs_token_mean(self):
        rank, token = w02.gradient_demo(2)
        self.assertEqual(rank, 1.50)
        self.assertAlmostEqual(token, 5/3)

    def test_03_free_memory_before_training(self):
        for policy, expected in [("spread", [24]*4), ("pack", [8, 8, 40, 40])]:
            pool = w03.cluster()
            for i in range(4):
                pool, _ = w03.place(pool, w03.Job(f"api-{i}", "api", 1, 16, 40), policy)
            self.assertEqual([g.name for g in pool], ["A0", "A1", "B0", "B1"])
            self.assertEqual([g.gib for g in pool], expected)

    def test_04_two_prompts_share_only_full_pages(self):
        pool = w04.Pool(4, 8)
        pool.admit("A", "m", range(13))
        self.assertEqual(pool.admit("B", "m", [*range(10), 21, 22, 23]), 8)
        self.assertEqual(len(pool.refs), 6)

    def test_05_outlier_vs_small_weight(self):
        for ratio, expected in [(1., [7., 0.]), (.125, [.875, .25])]:
            restored, _, scales = w05.quantize([7., .31], 4, 2, ratio)
            self.assertEqual(scales, [ratio])
            self.assertEqual(restored, expected)

    def test_06_temperature_changes_behavior_probability(self):
        raw, behavior, _ = next(w06.replay((1,), 2., "none"))
        self.assertAlmostEqual(math.exp(raw), 4/5)
        self.assertAlmostEqual(math.exp(behavior), 2/3)
        self.assertAlmostEqual(math.exp(raw - behavior), 1.2)

    def test_07_visible_at_decision_boundary(self):
        for lag, expected in [(2, 8.), (3, 3.)]:
            rows = [w07.Row(40, 70, 3.), w07.Row(98, 98 + lag, 8.)]
            self.assertEqual(w07.snapshot(rows, 100), expected)

    def test_08_both_token_timelines(self):
        requests = [w08.Request(0, 0, 128, 2), w08.Request(1, 0, 256, 2)]
        for chunk, expected in [(0, [[7.76, 10.20]] * 2),
                                (128, [[3.92, 8.06], [11.98, 14.20]])]:
            states = w08.replay(requests, slots=2, chunk=chunk)
            self.assertEqual([[round(t, 2) for t in s.tokens] for s in states], expected)


class PictureQuiz(unittest.TestCase):
    def test_question_order_and_answer_indices(self):
        source = ROOT / "tools" / "book" / "pictures.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        order = "music 00 kitchen 01 02 03 library 04 05 06 07 08".split()
        self.assertIsInstance(rows, list)
        self.assertEqual([row["id"] for row in rows], order)
        for row in rows:
            with self.subTest(picture=row["id"]):
                self.assertIsInstance(row["question"], str)
                self.assertTrue(row["question"].strip())
                options, reasons = row["options"], row["why"]
                for items in (options, reasons):
                    self.assertIsInstance(items, list)
                    self.assertEqual(len(items), 3)
                    self.assertTrue(all(isinstance(text, str) and text.strip() for text in items))
                self.assertEqual(len(set(options)), len(options))
                self.assertIs(type(row["answer"]), int)
                self.assertIn(row["answer"], range(len(options)))


if __name__ == "__main__":
    unittest.main()
