"""Causal tile scheduling checks. No CUDA runtime required."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import sm


class Scheduling(unittest.TestCase):
    def test_hand_schedule(self):
        # Two workers, tasks of length 1,2,3,4. Then reverse the order.
        self.assertEqual(sm.simulate(1, 4, 2, 256, "short"), sm.Schedule(6, (4, 6), 4))
        self.assertEqual(sm.simulate(1, 4, 2, 256, "global"), sm.Schedule(5, (5, 5), 4))

    def test_incomplete_last_section(self):
        got = list(sm.tiles(3, 2, "section", 2))
        self.assertEqual(got, [(0, 1), (1, 1), (0, 0), (1, 0), (2, 1), (2, 0)])
        self.assertEqual(sm.section_width(8, 31), 2)
        self.assertEqual(sm.section_width(8, 32), 4)
        self.assertEqual(sm.section_width(8, 0), 1)

    def test_matches_greedy_dispatch_by_completion_time(self):
        for h, n, p, order in itertools.product((1, 3, 5), range(1, 7), (1, 2, 7), sm.ORDERS):
            with self.subTest(heads=h, blocks=n, sms=p, order=order):
                # Independent of the tick-by-tick implementation.
                loads = [0] * p
                tasks = list(sm.tiles(h, n, order, sm.section_width(n, 10)))
                self.assertCountEqual(tasks, itertools.product(range(h), range(n)))
                for _, q in tasks:
                    loads[loads.index(min(loads))] += q + 1
                got = sm.simulate(h, n, p, 640, order)
                self.assertEqual(got.busy, tuple(loads))
                self.assertEqual(got.ticks, max(loads))
                self.assertEqual(got.idle, p * max(loads) - h * n * (n + 1) // 2)
                self.assertLessEqual(h * n, got.misses)
                self.assertLessEqual(got.misses, sum(loads))

    def test_cache_is_by_head_and_block_and_rounds_down(self):
        for order in sm.ORDERS:
            self.assertEqual(sm.simulate(3, 4, 2, 63, order).misses, 30)
            self.assertEqual(sm.simulate(3, 4, 2, 768, order).misses, 12)
        # One worker, KV index stream 2 1 0 1 0 0. Capacity two retains 1 and 0.
        self.assertEqual(sm.simulate(1, 3, 1, 128, "global").misses, 3)
        self.assertEqual(sm.simulate(1, 3, 1, 127, "global").misses, 5)

    def test_balanced_load_can_lose_locality(self):
        mixed = sm.simulate(4, 8, 3, 1024, "global")
        grouped = sm.simulate(4, 8, 3, 1024, "section")
        self.assertEqual(mixed.ticks, grouped.ticks)
        self.assertEqual((mixed.misses, grouped.misses), (98, 32))
        self.assertGreater(sm.simulate(5, 8, 3, 1024, "section").ticks,
                           sm.simulate(5, 8, 3, 1024, "global").ticks)

    def test_invalid_config(self):
        for args in [(0, 1, 1, 0, "short"), (1, 0, 1, 0, "short"), (1, 1, 0, 0, "short"),
                     (1, 1, 1, -1, "short"), (1, 1, 1, 0, "typo")]:
            with self.assertRaises(ValueError):
                sm.simulate(*args)


if __name__ == "__main__":
    unittest.main()
