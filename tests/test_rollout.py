"""Regressions for bounded async RL sampling and stratified gradient accounting."""
from itertools import product
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import rollout


class QueueTests(unittest.TestCase):
    def test_drop_is_strict_and_charges_work_for_discarded_groups(self):
        decisions = rollout.replay([1, 6, 1, 6])
        self.assertEqual([(d.job.uid, d.tick, d.span, d.used) for d in decisions],
                         [(0, 1, 1, True), (2, 2, 2, True),
                          (1, 6, 3, False), (3, 6, 3, False)])
        result = rollout.audit(decisions)
        self.assertEqual(result["ticks"], 6)
        self.assertEqual(result["missing"], ("long",))
        self.assertAlmostEqual(result["groups_per_tick"], 2 / 6)

    def test_wait_blocks_at_equality_only_while_in_flight(self):
        decisions = rollout.replay([1, 6, 1, 6], strategy="wait")
        self.assertEqual([d.job.uid for d in decisions], [0, 1, 2, 3])
        self.assertEqual([d.tick for d in decisions], [1, 6, 7, 8])
        self.assertGreater(decisions[-1].span, 2)
        self.assertTrue(all(d.used for d in decisions))

    def test_capacity_one_serializes_even_long_groups(self):
        for policy in ("drop", "wait"):
            decisions = rollout.replay([1, 6] * 12, strategy=policy, capacity=1)
            self.assertEqual(rollout.audit(decisions)["ticks"], 108)
            self.assertTrue(all(d.used and d.span == 1 for d in decisions))

    def test_small_schedules_conserve_groups_slots_and_versions(self):
        for lengths, policy, cap in product(product((1, 3), repeat=5), ("drop", "wait"), (1, 2, 4)):
            decisions = rollout.replay(lengths, strategy=policy, capacity=cap)
            self.assertEqual(sorted(d.job.uid for d in decisions), list(range(len(lengths))))
            version = 0
            for d in decisions:
                self.assertEqual(d.version, version)
                self.assertGreaterEqual(d.tick, d.job.ready)
                self.assertEqual(d.used, policy == "wait" or d.span <= 2)
                version += int(d.used)
            for t in range(rollout.audit(decisions)["ticks"]):
                live = sum(d.job.start <= t < d.tick + int(d.used) for d in decisions)
                self.assertLessEqual(live, cap)

    def test_invalid_queue_inputs(self):
        for args in ({"strategy": "skip"}, {"strategy": "wait", "limit": 1},
                     {"capacity": 0}, {"capacity": 1.5}, {"limit": -1}):
            with self.assertRaises(ValueError):
                rollout.replay([1], **args)
        for durations in ([], [0], [-1], [2.5]):
            with self.assertRaises(ValueError):
                rollout.replay(durations)


class GradientTests(unittest.TestCase):
    def test_correct_pair_weights_do_not_correct_task_mix(self):
        result = rollout.audit(rollout.replay([1, 6] * 12))
        self.assertEqual(result["used"], {"short": 12, "long": 1})
        self.assertEqual(result["ticks"], 28)
        self.assertAlmostEqual(result["assigned_gradient"], -1 / 16)
        self.assertAlmostEqual(result["used_gradient"], 1.25 / 13)
        self.assertEqual(result["ess_fraction"], 1)
        waited = rollout.audit(rollout.replay([1, 6] * 12, strategy="wait"))
        self.assertEqual(waited["ticks"], 79)
        self.assertAlmostEqual(waited["used_gradient"], -1 / 16)
        relaxed = rollout.audit(rollout.replay([1, 6] * 12, limit=8))
        self.assertEqual(relaxed["ticks"], 31)
        self.assertEqual(relaxed["used"], relaxed["total"])
        self.assertAlmostEqual(relaxed["used_gradient"], -1 / 16)

    def test_pair_ratio_matches_finite_difference_of_target_objective(self):
        h = 1e-5
        for q, logit in product((5e-324, 0.1, 0.85), (-2., 0., 1.)):
            def probability(z):
                return 1 / (1 + math.exp(-z))

            for task, reward_delta in (("short", .5), ("long", -1)):
                expected = reward_delta * (probability(logit + h) - probability(logit - h)) / (2 * h)
                actual = rollout.expected_gradient(task, q, probability(logit))
                self.assertAlmostEqual(actual, expected, places=9)

    def test_behavior_shift_only_changes_weight_concentration(self):
        history = rollout.replay([1, 6] * 12)
        result = rollout.audit(history, behavior=.1)
        self.assertAlmostEqual(result["ess_fraction"], .1296)
        self.assertAlmostEqual(result["used_gradient"], rollout.audit(history)["used_gradient"])

    def test_reject_missing_support_nonfinite_or_unknown_tasks(self):
        for bad in (0., 1., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                rollout.expected_gradient("short", bad, .5)
            with self.assertRaises(ValueError):
                rollout.expected_gradient("long", .5, bad)
        with self.assertRaises(ValueError):
            rollout.expected_gradient("unknown", .5, .5)
        with self.assertRaises(ValueError):
            rollout.audit([])


if __name__ == "__main__":
    unittest.main()
