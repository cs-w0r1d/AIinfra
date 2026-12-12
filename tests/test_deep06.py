"""Response masks, frozen rollouts, length weighting and GRPO gradients."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep06 as lab


class PostTraining(unittest.TestCase):
    def setUp(self):
        self.rows = lab.encode(lab.DEMO)
        self.model = lab.initial()
        self.old = lab.scores(self.model, self.rows)
        self.adv = lab.advantages(lab.DEMO)

    def test_shift_padding_and_first_label(self):
        first, second = self.rows
        self.assertEqual([t.scored for t in first], [False, True, True, False, False])
        self.assertEqual([t.scored for t in second], [False, True, True, True, True])
        self.assertEqual(first[1], lab.Token(lab.CUE, lab.A, True))
        self.assertEqual(first[2], lab.Token(lab.A, lab.END, True))
        self.assertEqual(first[3], lab.Token(lab.END, lab.END, False))
        isolated = lab.encode(lab.DEMO[:1])
        self.assertEqual(lab.scores(self.model, isolated)[0], self.old[0])
        with self.assertRaises(ValueError):
            lab.encode((lab.Example((1,), (), 0),))

    def test_sft_probability_and_update(self):
        for trajectory, probability in zip(self.old, (1/8, 1/32), strict=True):
            self.assertAlmostEqual(math.exp(sum(trajectory)), probability)
        loss, grad, _ = lab.loss_grad(self.model, self.rows, "token")
        self.assertAlmostEqual(loss, math.log(256) / 6)
        self.assertAlmostEqual(grad[lab.CUE][lab.A], -1/6)
        self.assertEqual(grad[lab.END], [0.] * 4)
        updated = lab.step(self.model, grad, 1.)
        self.assertLess(lab.loss_grad(updated, self.rows, "token")[0], loss)
        self.assertEqual(lab.scores(self.model, self.rows), self.old)

    def test_stable_log_softmax(self):
        a, b = lab.log_softmax([10000., 10000. + math.log(3)])
        self.assertAlmostEqual(math.exp(a), .25)
        self.assertAlmostEqual(math.exp(b), .75)
        self.assertTrue(math.isfinite(lab.log_softmax([-10000., 10000.])[0]))

    def test_lower_loss_with_wrong_end_gradient(self):
        bad = lab.drop_end_by_id(self.rows)
        good_loss, good_grad, _ = lab.loss_grad(self.model, self.rows, "token")
        bad_loss, bad_grad, _ = lab.loss_grad(self.model, bad, "token")
        self.assertLess(bad_loss, good_loss)
        self.assertAlmostEqual(bad_loss, 5 * math.log(2) / 4)
        self.assertAlmostEqual(good_grad[lab.A][lab.END], -1/12)
        self.assertAlmostEqual(bad_grad[lab.A][lab.END], 1/16)

    def test_interleaved_groups_and_constant_reward(self):
        other = lab.Example((lab.A,), (lab.B,), 9.)
        batch = (lab.DEMO[0], other, lab.DEMO[1], other)
        advantages = lab.advantages(batch, eps=0)
        self.assertAlmostEqual(advantages[0], 1 / math.sqrt(2))
        self.assertAlmostEqual(advantages[2], -1 / math.sqrt(2))
        self.assertEqual(advantages[1::2], (0., 0.))
        with self.assertRaises(ValueError):
            lab.advantages(batch[:2])

    def test_reduction_changes_shared_first_action(self):
        kwargs = dict(old=self.old, adv=self.adv)
        seq, grad_s, _ = lab.loss_grad(self.model, self.rows, "sequence", **kwargs)
        tok, grad_t, _ = lab.loss_grad(self.model, self.rows, "token", **kwargs)
        self.assertAlmostEqual(seq, 0.)
        self.assertAlmostEqual(tok, self.adv[0] / 3)
        self.assertAlmostEqual(grad_s[lab.CUE][lab.A], -self.adv[0] / 16)
        self.assertAlmostEqual(grad_t[lab.CUE][lab.A], 0.)
        with self.assertRaises(ValueError):
            lab.loss_grad(self.model, self.rows, "token", old=self.old[::-1], adv=self.adv)

    def test_clip_direction_for_each_sign(self):
        # Loss, derivative with respect to log p, plateau.
        for ratio, advantage, want in ((1.5, 1., (-1.2, 0., True)),
                                       (.5, 1., (-.5, -.5, False)),
                                       (1.5, -1., (1.5, 1.5, False)),
                                       (.5, -1., (.8, 0., True))):
            got = lab.clipped(math.log(.4 * ratio), math.log(.4), advantage, .2)
            self.assertAlmostEqual(got[0], want[0])
            self.assertAlmostEqual(got[1], want[1])
            self.assertEqual(got[2], want[2])

    def test_every_logit_against_finite_differences(self):
        # Keep old probabilities and advantages fixed in both perturbed evaluations.
        h = 1e-5
        for shift in (-math.log(3), 0., math.log(3)):
            w = lab.initial()
            w[lab.A][lab.B] += shift
            for method in ("sequence", "token"):
                for kwargs in ({}, dict(old=self.old, adv=self.adv)):
                    _, grad, _ = lab.loss_grad(w, self.rows, method, **kwargs)
                    for i in range(lab.V):
                        self.assertAlmostEqual(sum(grad[i]), 0.)
                        for j in range(lab.V):
                            plus, minus = [r[:] for r in w], [r[:] for r in w]
                            plus[i][j] += h
                            minus[i][j] -= h
                            hi = lab.loss_grad(plus, self.rows, method, **kwargs)[0]
                            lo = lab.loss_grad(minus, self.rows, method, **kwargs)[0]
                            self.assertAlmostEqual((hi - lo)/(2*h), grad[i][j], delta=1e-9)


if __name__ == "__main__":
    unittest.main()
