"""Independent arithmetic and boundary checks for the offline I/O lab."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
from io_pipeline import bandwidth, simulate


class CollectiveUnits(unittest.TestCase):
    def test_decimal_bandwidth_and_total_size(self):
        # In 1 ms, 4 MB at four ranks moves 3 MB per phase per rank.
        for op in ("all_gather", "reduce_scatter"):
            self.assertEqual(bandwidth(op, 4, 4_000_000, 1000), (4, 3))
        self.assertEqual(bandwidth("all_reduce", 4, 4_000_000, 1000), (4, 6))
        self.assertEqual(bandwidth("all_reduce", 8, 128 * 2**20, 8192), (16.384, 28.672))

    def test_invalid_rows(self):
        for row in (("unknown", 2, 8, 1), ("all_reduce", 1, 8, 1), ("all_reduce", 2, 0, 1),
                    ("all_gather", 2, 8, 0), ("all_gather", 2, 8, math.inf),
                    ("all_gather", 2, 8, math.nan)):
            with self.assertRaises(ValueError):
                bandwidth(*row)


class FiniteQueue(unittest.TestCase):
    def test_first_five_batches(self):
        rows = simulate([0, 0, 0, 0, 1])
        self.assertEqual([r.read_start for r in rows], [0, 30, 32, 40, 50])
        self.assertEqual([r.ready for r in rows], [30, 32, 34, 42, 80])
        self.assertEqual([r.compute_start for r in rows], [30, 40, 50, 60, 80])
        self.assertEqual([r.idle for r in rows], [30, 0, 0, 0, 10])

    def test_lru_refreshes_on_hit(self):
        rows = simulate([0, 1, 0, 2, 0, 1], cache=2)
        self.assertEqual([r.hit for r in rows], [False, False, True, False, True, False])

    def test_more_hits_but_same_runtime(self):
        for cache, hits in ((3, 24), (4, 28)):
            rows = simulate(cache=cache, depth=3)
            self.assertEqual(sum(r.hit for r in rows), hits)
            self.assertEqual(rows[-1].done, 350)
            self.assertEqual(sum(r.idle for r in rows[1:]), 0)

    def test_no_cache_is_reader_limited(self):
        for depth in (1, 2, 32):
            rows = simulate(cache=0, depth=depth)
            self.assertFalse(any(r.hit for r in rows))
            self.assertEqual(rows[-1].done, 32 * 30 + 10)

    def test_half_open_blackout(self):
        # A blackout exactly at completion delays the following read, not the current read.
        rows = simulate([0, 0], busy_at=30, busy_ms=40)
        self.assertEqual((rows[0].ready, rows[1].read_start, rows[1].ready), (30, 70, 72))
        # A blackout while the first read is running suspends that read once.
        self.assertEqual(simulate([0], busy_at=12, busy_ms=40)[0].ready, 70)
        self.assertEqual(simulate([0], busy_at=0, busy_ms=40)[0].read_start, 40)

    def test_exposed_pause_and_conservation(self):
        for depth, total in ((2, 402), (3, 362), (4, 352), (6, 350)):
            rows = simulate(depth=depth, busy_at=200, busy_ms=40)
            self.assertEqual(rows[-1].done, total)
            self.assertEqual(sum(r.idle for r in rows) + 10 * len(rows), total)
            for i in range(depth, len(rows)):
                self.assertGreaterEqual(rows[i].read_start, rows[i-depth].compute_start)

    def test_invalid_and_empty(self):
        self.assertEqual(simulate([]), [])
        for args in (dict(depth=0), dict(hit_ms=0), dict(cache=-1), dict(busy_ms=-5)):
            with self.assertRaises(ValueError):
                simulate(**args)


if __name__ == "__main__":
    unittest.main()
