"""Checks for similarity, retrieval and leakage in the offline ticket example."""
from itertools import permutations
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import deep07 as d


class Matching(unittest.TestCase):
    def test_normalize_and_deduplicate_only_for_the_matching_view(self):
        text = "CAFÉ!  水泵，水泵 水泵"
        self.assertEqual(d.tokens(text), ("cafe", "水泵", "水泵", "水泵"))
        self.assertEqual(d.shingles(text, 2), {("cafe", "水泵"), ("水泵", "水泵")})
        with self.assertRaises(ValueError):
            d.shingles("one", 2)

    def test_minhash_identity_by_all_24_permutations(self):
        a, b = {1, 2, 3}, {2, 3, 4}
        same = 0
        for order in permutations(range(1, 5)):
            same += next(x for x in order if x in a) == next(x for x in order if x in b)
        self.assertEqual(same, 12)
        self.assertEqual(same / math.factorial(4), d.jaccard(a, b))

    def test_no_cross_band_matches_and_no_double_count(self):
        corpus = {"t": (1, 2, 3, 4)}
        query = {"swap": (3, 4, 1, 2), "both": (1, 2, 3, 4), "one": (8, 9, 3, 4)}
        self.assertEqual(d.candidates(corpus, query, 2), {("t", "both"), ("t", "one")})
        self.assertEqual(d.candidates(corpus, query, 1), {("t", "both")})
        with self.assertRaises(ValueError):
            d.band_keys((1, 2, 3), 2)

    def test_containment_is_directional_and_jaccard_is_not(self):
        short = d.shingles(d.EVAL[2].prompt, 2)
        long = d.shingles(d.TRAIN[2].prompt, 2)
        self.assertEqual(d.jaccard(short, long), 7/19)
        self.assertEqual(d.coverage(long, short), 1)
        self.assertEqual(d.coverage(short, long), 7/19)

    def test_hit_probability_boundaries(self):
        self.assertEqual(d.hit_probability(1, 6, 4), 1)
        self.assertEqual(d.hit_probability(0, 6, 4), 0)
        self.assertAlmostEqual(d.hit_probability(.5, 2, 2), 7/16)


class Audit(unittest.TestCase):
    def test_score_against_hand_calculation(self):
        s = d.score(d.TRAIN, d.EVAL)
        self.assertEqual((s["seen"], s["correct"]), (3, 5))
        self.assertAlmostEqual(s["ppl"], math.sqrt(3))
        self.assertAlmostEqual(s["brier"], (1/9 + 1/4) / 2)
        clean = d.score(d.TRAIN[3:], d.EVAL)
        self.assertAlmostEqual(clean["ppl"], 2)
        self.assertAlmostEqual(clean["brier"], .25)

    def test_identical_similarity_different_lineage(self):
        sim, _, _, rows = d.experiment(threshold=.75)
        self.assertEqual(sim["T1", "Q1"], .75)
        self.assertEqual(sim["T3", "Q3"], .75)
        exhaustive = next(row for row in rows if row["method"] == "all_J")
        self.assertEqual((exhaustive["tp"], exhaustive["fp"], exhaustive["fn"]), (2, 1, 1))
        above = d.experiment(threshold=.75001)[-1]
        self.assertEqual(next(r for r in above if r["method"] == "all_J")["excluded"], ["T0"])

    def test_low_recall_can_improve_contaminated_metric(self):
        _, _, retrieval, rows = d.experiment(seed=19)
        r = {row["method"]: row for row in rows}
        self.assertEqual(retrieval[-1]["missed_J"], [("T1", "Q1"), ("T3", "Q3")])
        self.assertLess(r["LSH_3x8"]["ppl"], r["all_J"]["ppl"])
        self.assertGreater(r["LSH_3x8"]["fn"], r["all_J"]["fn"])
        self.assertEqual(r["J_or_coverage"]["ppl"], r["source_audit"]["ppl"])
        self.assertGreater(r["J_or_coverage"]["fp"], r["source_audit"]["fp"])
