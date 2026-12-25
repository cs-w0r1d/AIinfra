"""Independent token-pair enumeration for context parallelism."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import context


class ContextParallel(unittest.TestCase):
    def test_global_and_per_document_pairing(self):
        self.assertEqual(context.partition([12, 4], 2, "zigzag")[0],
                         [0, 1, 2, 3, 12, 13, 14, 15])
        self.assertEqual(context.partition([12, 4], 2, "document")[0],
                         [0, 1, 2, 9, 10, 11, 12, 15])

    def test_packing_can_reverse_the_benefit(self):
        for lengths, peaks in (([16], [100, 68, 68]), ([12, 4], [52, 68, 44])):
            self.assertEqual([max(map(sum, context.work(lengths, 2, layout)))
                              for layout in context.LAYOUTS], peaks)
        # The slowest rank switches between rounds.
        rounds = context.work([12, 4], 2, "contiguous")
        self.assertEqual(rounds, [[36, 0], [20, 32]])
        self.assertEqual(sum(map(max, zip(*rounds))), 68)

    def test_multihop_and_no_cross_document_keys(self):
        for ranks in range(1, 6):
            lengths = [ranks * i for i in (2, 6, 4)]
            docs = [d for d, n in enumerate(lengths) for _ in range(n)]
            for layout in context.LAYOUTS:
                groups = context.partition(lengths, ranks, layout)
                self.assertEqual(sorted(i for group in groups for i in group),
                                 list(range(len(docs))))
                rows = context.work(lengths, ranks, layout)
                owners = groups
                for step in range(ranks):
                    for rank, queries in enumerate(groups):
                        self.assertEqual(rows[rank][step], sum(
                            i >= j and docs[i] == docs[j]
                            for i in queries for j in owners[rank]))
                    owners = owners[-1:] + owners[:-1]
                if layout == "document":
                    self.assertEqual(len(set(map(tuple, rows))), 1)

    def test_reject_unsupported_partitions(self):
        for case in (([], 2, "zigzag"), ([2, 0], 1, "document"), ([12], 0, "zigzag"),
                     ([7], 2, "contiguous"), ([6], 2, "zigzag"),
                     ([6, 2], 2, "document"), ([16], 2, "other")):
            with self.assertRaises(ValueError):
                context.partition(*case)
        self.assertEqual(context.work([5, 1], 1, "document"), [[16]])
        self.assertEqual(context.work([6, 2], 2, "zigzag"), [[6, 0], [10, 8]])
