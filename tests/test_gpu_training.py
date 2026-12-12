"""Offline contract tests. Never import the optional training stack."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu_labs import evaluate, finetune


class Training(unittest.TestCase):
    def test_standalone_without_site_packages(self):
        for script, flag in (("finetune.py", "--grpo-steps"), ("evaluate.py", "--repeats")):
            command = [sys.executable, "-B", "-S", str(ROOT / "gpu_labs" / script)]
            result = subprocess.run(command + ["--help"], text=True, capture_output=True, check=True)
            self.assertIn("--model", result.stdout)
            self.assertIn(flag, result.stdout)
            invalid = subprocess.run(command + [flag, "0"], text=True, capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("正整数", invalid.stderr)

    def test_reproducible_disjoint_questions(self):
        data = finetune.examples(42)
        self.assertEqual(data, finetune.examples(42))
        self.assertNotEqual(data, finetune.examples(41))
        self.assertEqual([len(split) for split in data], [256, 252, 4])
        seen = set()
        for split in data:
            for question, answer in split:
                words = question.split()
                a, b = int(words[2]), int(words[4].rstrip("?"))
                self.assertEqual(int(answer), a * b)
                self.assertNotIn(tuple(sorted((a, b))), seen)
                seen.add(tuple(sorted((a, b))))

    def test_reward_rejects_answer_stuffing_and_alignment_errors(self):
        self.assertEqual(finetune.product_reward([" 144\n", "143", "144 or 145", "０１４４"],
                                                 ["144"] * 4, trainer_state=None),
                         [1.0, 1 / 6, 0.0, 0.0])
        for text in ("1 44", "044", "１４４", "144.", "", "-144", "144\n144"):
            self.assertEqual(finetune.score(text, "144"), 0.0)
        with self.assertRaises(ValueError):
            finetune.product_reward(["144"], [])


class Regression(unittest.TestCase):
    def test_corrupt_benchmark_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "wrong.json"
            bad.write_bytes(b'{"examples":[]}')
            with self.assertRaisesRegex(ValueError, "校验失败"):
                evaluate.questions(bad, 1)

    def test_equal_accuracy_can_hide_regressions(self):
        result = evaluate.compare(["yes", "no", "yes"], ["yes", "yes", "yes"], ["no", "no", "yes"])
        self.assertEqual(result, {"lost": [0], "gained": [1], "delta_pp": 0.0})
        self.assertEqual(evaluate.compare(["yes"], ["yes"], ["no"])["delta_pp"], -100)
        with self.assertRaises(ValueError):
            evaluate.compare(["yes"], ["no"], [])

    def test_answer_token_boundary(self):
        class Tokenizer:
            unk_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def encode(self, text, **kwargs):
                return {"prompt": [1], "promptno": [1, 2], "promptyes": self.yes}[text]

        tok = Tokenizer()
        tok.yes = [1, 3]
        self.assertEqual(evaluate.encode_question(tok, "Q"), ([1], [2, 3]))
        for tok.yes in ([1, 3, 4], [1, 2], [1, 0], [4, 3], [4]):
            with self.assertRaises(ValueError):
                evaluate.encode_question(tok, "Q")


if __name__ == "__main__":
    unittest.main()
