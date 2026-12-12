"""Separate a numerical check of the graph from the toy training objective."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep00 as d


class DecoderTests(unittest.TestCase):
    def test_rules_utf8_and_boundaries(self):
        rules, docs = d.corpus()
        self.assertEqual(rules, [(134, 146), (226, 256)])
        self.assertEqual(docs, [[0, 2, 0], [1, 2, 1]])
        for text in ["B→B", "甲→乙", " 🦀\n", ""]:
            self.assertEqual(d.decode(d.encode(text, rules), rules), text)
        self.assertEqual(d.learn(["A", "B"], 1), [])
        self.assertEqual(d.replace([1, 1, 1], (1, 1), 256), [256, 1])

    def test_shared_node_derivatives_accumulate(self):
        x = d.Scalar(2)
        y = x*x
        z = y*y+y
        z.backward()
        self.assertEqual(x.grad, 36)
        z.backward()
        self.assertEqual(x.grad, 36)

    def test_mask_excludes_future(self):
        model = d.Decoder()
        self.assertEqual(len(model.params), 196)
        a, _ = model.forward([0, 1])
        b, _ = model.forward([0, 2])
        self.assertEqual([v.x for v in a[0]], [v.x for v in b[0]])

    def test_gradients_through_attention_and_mlp(self):
        model = d.Decoder()
        _, docs = d.corpus()
        loss, _ = d.objective(model, docs)
        loss.backward()
        eps = 1e-5
        for p in (model.q[0][0], model.embed[2][1], model.gate[2][3], model.gains[1][0]):
            old = p.x
            p.x = old + eps
            hi = d.objective(model, docs)[0].x
            p.x = old - eps
            lo = d.objective(model, docs)[0].x
            p.x = old
            self.assertAlmostEqual(p.grad, (hi-lo)/(2*eps), delta=2e-8)

    def test_adamw_global_clip_and_decoupled_decay(self):
        p, q = d.Scalar(2), d.Scalar(-1)
        p.grad, q.grad = 3, 4
        moments = [(0., 0.)]*2
        self.assertEqual(d.adamw([p, q], moments, 1, .03), 5)
        self.assertAlmostEqual(moments[0][0], .06)
        self.assertAlmostEqual(moments[1][1], .0064)
        self.assertAlmostEqual(p.x, 2-.03*(.6/(.6+1e-8)+.02))

    def test_echo_requires_history(self):
        full, pairs = d.train()
        limited, collapsed = d.train(local=True)
        self.assertLess(full, .01)
        self.assertGreater(pairs[0][1][0], .99)
        self.assertGreater(pairs[1][1][1], .99)
        self.assertEqual(collapsed[0][1], collapsed[1][1])
        self.assertGreaterEqual(limited, math.log(2)/2)
        self.assertLess(limited, .35)


if __name__ == "__main__":
    unittest.main()
