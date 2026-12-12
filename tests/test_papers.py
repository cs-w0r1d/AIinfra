"""Independent offline checks for the 01–12 paper series. No third-party packages.

python3 -B -m unittest discover -s tests -p test_papers.py -v
"""
from fractions import Fraction as F
from itertools import permutations, product
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labs"))
import paper01
import paper02
import paper03
import paper04
import paper05
import paper06
import paper07
import paper08
import paper10
import paper11


def report(n):
    return json.loads((ROOT / "results" / f"paper{n:02}.json").read_text(encoding="utf-8"))


class Paper01Attention(unittest.TestCase):
    def test_signed_logits_threshold_equality_and_translation(self):
        # Full vector reference. Shifting all scores should leave softmax invariant.
        scores, values = [-5, -2, -1, -4], [9, -2, 3, 8]
        expected = F(9 - 8 * 2 + 16 * 3 + 2 * 8, 1 + 8 + 16 + 2)
        for offset in (0, -500, 500):
            r = paper01.rescale([s + offset for s in scores], values, 3)
            self.assertEqual(F(r["ratio"]), expected)
            self.assertEqual([x["rescaled"] for x in r["trace"]], [False, False, True, False])

    def test_exchange_crosses_both_floors(self):
        # For two CTAs, 2304 fixed cycles, compute ceiling at 2560.
        for cost, floor in [(255, 2560), (256, 2560), (257, 2561), (1025, 3329)]:
            self.assertEqual(paper01.backward(True, cost)["floor"], floor)
        self.assertEqual(report(1)["counterfactual"]["exchange_tie"], 3328 - 2304)

    def test_shifted_bottleneck_and_partial_tile(self):
        row = paper01.forward(128, n=256, d=128, mma_rate=16384, exp_rate=32)
        self.assertEqual(row["binding"], ["smem"])
        self.assertEqual(row["shared_bytes"], 3 * 128 * 256 * 2)
        with self.assertRaises(AssertionError):
            paper01.forward(129)


class Paper02Dispatch(unittest.TestCase):
    def test_remote_device_deduplication_and_locality(self):
        ranks = (0, 0, 1, 1, 1, 2)
        experts = (0, 1, 20, 21, 22, 40)
        m = paper02.metrics([(1, experts, ranks), (7, experts, ranks)], 3)
        self.assertEqual(m["send"], [0, 2, 0, 0, 0, 0, 0, 3])
        self.assertEqual(m["recv"], [2, 1, 2, 0, 0, 0, 0, 0])
        self.assertEqual(m["dispatch_bytes_bf16"], 5 * 5120 * 2)
        self.assertEqual(m["expert_assignments"], [4, 6, 2, 0, 0, 0, 0, 0])

    def test_copy_would_break_single_device_cap(self):
        routes = [(0, tuple(range(6)), (0,) * 6)]
        loose = paper02.replicate(routes, 1, strict=False)
        strict = paper02.replicate(routes, 1, strict=True)
        self.assertEqual((loose["moves"], loose["cap_violations"]), (1, 1))
        self.assertEqual((strict["moves"], strict["dispatch_vectors"]), (0, 0))

    def test_expected_devices_via_successive_draws(self):
        miss = math.prod(F(140 - i, 160 - i) for i in range(6))
        self.assertAlmostEqual(report(2)["uniform_expected_devices"], float(8 * (1 - miss)))


class Paper03Scheduling(unittest.TestCase):
    def test_dual_bound_and_witness(self):
        # The weighted sum bounds the minimum. With weights (15,16,24),
        # per-job V100 contributions are (36,36,48), K80 contributions (9,12,24).
        # No feasible pair exceeds 60, hence min progress <= 60/(15+16+24).
        a, b = (36, 36, 48), (9, 12, 24)
        self.assertEqual(max(a[i] + b[j] for i, j in permutations(range(3), 2)), 60)
        result = report(3)
        self.assertEqual(F(result["bound"]), F(60, 55))
        witness = result["rounds"][10]["schedule_V_K"]
        self.assertEqual(len(witness), 11)
        # Check the witness directly against per-device speeds, ignoring stored ratios.
        for i, (v, k) in enumerate([(40, 10), (12, 4), (100, 50)]):
            service = sum(v * (x == i) + k * (y == i) for x, y in witness)
            self.assertEqual(F(3 * service, 11 * (v + k)), F(12, 11))

    def test_ordered_bruteforce_oracle(self):
        # Enumerate all 6^3 sequences without using symmetry or the lab's helpers.
        matrix = ((2, 5), (7, 1), (4, 4))
        def minimum(seq):
            earned = [0, 0, 0]
            for i, j in seq:
                earned[i] += matrix[i][0]
                earned[j] += matrix[j][1]
            return min(F(rate, sum(row)) for rate, row in zip(earned, matrix))
        brute = max(map(minimum, product(permutations(range(3), 2), repeat=3)))
        self.assertEqual(F(paper03.exact(matrix, 3)["minimum"]), brute)
        with self.assertRaises(ValueError):
            paper03.exact(matrix, 17)


class Paper04Sampling(unittest.TestCase):
    def test_support_gap_and_bad_fallback(self):
        p = F(1, 4), F(1, 2), F(1, 4)
        q = F(0), F(1, 4), F(3, 4)
        accepted, repaired = paper04.split(p, q)
        self.assertEqual(accepted, (0, F(1, 4), F(1, 4)))
        self.assertEqual(repaired, (F(1, 4), F(1, 4), 0))
        _, wrong = paper04.split(p, q, wrong=True)
        self.assertEqual(wrong, (F(1, 8), F(1, 4), F(1, 8)))

    def test_full_three_step_conditional_law(self):
        # Compute every joint probability from the printed conditional tenths.
        weights = [(5, 3, 2), (1, 4, 5), (2, 1, 7)]
        expected = {"ABC"[i] + "ABC"[j] + "ABC"[k]:
                    F(weights[0][i] * weights[i][j] * weights[j][k], 1000)
                    for i, j, k in product(range(3), repeat=3)}
        for length in (0, 1, 2, 9):
            actual, _ = paper04.enumerate_outputs(length, 3)
            self.assertEqual(actual, expected)

    def test_geometric_stopping_time_and_table(self):
        rows = report(4)["leviathan_table4"]["rows"]
        self.assertEqual(len(rows), 12)
        for row in rows:
            a, k, c = F(str(row["alpha"])), row["k"], F(str(row["c"]))
            # j accepted drafts then one correction, or k drafts plus the bonus.
            tokens = sum((j + 1) * (1 - a) * a**j for j in range(k)) + (k + 1) * a**k
            self.assertAlmostEqual(row["estimate"], float(tokens / (1 + k*c)))


class Paper05Quantization(unittest.TestCase):
    def test_walsh_matrix_and_inverse(self):
        x = [3, 0, -1, 5, 7, 2, -6, 4]
        signs = [-1, 1, 1, -1, -1, -1, 1, 1]
        # Explicit normalized matrix, independent of the FFT-style butterflies.
        expected = [sum((-1)**((i & j).bit_count()) * x[j] * signs[j] for j in range(8))
                    / math.sqrt(8) for i in range(8)]
        actual = paper05.rotate([x], signs)[0]
        for y, ref in zip(actual, expected, strict=True):
            self.assertAlmostEqual(y, ref)
        recovered = paper05.rotate([expected], signs, inverse=True)[0]
        for y, ref in zip(recovered, x, strict=True):
            self.assertAlmostEqual(y, ref)
        with self.assertRaises(ValueError):
            paper05.had([1, 2, 3])

    def test_exact_endpoints_clipping_and_halfway_rounding(self):
        # Signed 3-bit symmetric quantization uses [-3, 3] with a unit step here.
        q, overflow = paper05.quant([[-4, -3, -2.5, -1.5, .5, 1.5, 3, 5]], 3, 3)
        self.assertEqual(q, [[-3, -3, -2, -2, 0, 2, 3, 3]])
        self.assertEqual(overflow, .25)
        self.assertEqual(paper05.quant([[0, 0]], 8, 0), ([[0, 0]], 0))

    def test_nats_to_perplexity_and_task_counts(self):
        tables = report(5)["paper_tables"]
        row = tables["QuIP_sharp_table1"]
        for delta, a, b in zip(row["delta_nats_per_token"], row["hadamard_ppl"],
                               row["fourier_ppl"], strict=True):
            self.assertAlmostEqual(math.exp(delta) * b, a)
        sq = tables["SmoothQuant_table3"]
        self.assertEqual(len(sq["tasks"]), 7)
        self.assertAlmostEqual(sq["delta_pp"], (-.1 - .4 - 1.4 - .6 + 2.) / 7)


class Paper06Sampling(unittest.TestCase):
    def test_three_draw_outcomes(self):
        # P(success)=1/4. Enumerate 4^3 equiprobable elementary outcomes.
        mixed = sum(0 < seq.count(0) < 3 for seq in product(range(4), repeat=3))
        for rho in (0, .25, .8, 1):
            result = paper06.distribution(.25, 3, rho)
            keep = (1 - rho) * mixed / 64
            self.assertAlmostEqual(result["keep"], keep)
            self.assertAlmostEqual(result["mean_gradient"], keep * math.sqrt(2) / 3)

    def test_degenerate_groups_and_gradient_symmetry(self):
        single = paper06.exact_case(1, 0, 10)
        self.assertEqual(single["keep"], 0)
        self.assertIsNone(single["expected_answers_to_target"])
        self.assertTrue(all(group["share_after"] is None for group in single["strata"]))
        for correct in range(7):
            # Direct covariance of standardized binary reward with score action-p.
            actions = [1] * correct + [0] * (6 - correct)
            centered = [x - correct / 6 for x in actions]
            norm = math.sqrt(sum(v*v for v in centered) / 6)
            cov = sum((x - .73) * v for x, v in zip(actions, centered)) / 6
            self.assertAlmostEqual(paper06.gradient(correct, 6), cov / norm if norm else 0)

    def test_replay_batches_and_nearest_rank(self):
        data = report(6)
        for sim in data["simulations"]:
            self.assertEqual(len(sim["runs"]), 128)
            for row in sim["runs"]:
                self.assertEqual(sum(row["accepted_by_stratum"]), data["target"])
                self.assertGreaterEqual(row["proposed"], data["target"])
            self.assertEqual(sim["p95_groups"], sorted(r["proposed"] for r in sim["runs"])[121])


class Paper07JustTrainTwice(unittest.TestCase):
    def test_mistake_reweighting_and_restart(self):
        # The first model keys on z. The second row is its only mistake.
        data = {(1, 1, 1, 1): 3, (1, -1, 1, 1): 1}
        # At initial weights 0 both logistic residuals are +1/2. The update
        # in z cancels when the minority sample is weighted three times.
        self.assertEqual(paper07.fit(data, 1), (.25, .125))
        self.assertEqual(paper07.fit(data, 1, (0, 7), 3), (.25, 0))
        repeated = {(1, 1, 1, 1): 3, (1, -1, 1, 1): 3}
        self.assertEqual(paper07.fit(data, 8, (0, 7), 3), paper07.fit(repeated, 8))

    def test_evaluation_uses_truth_and_group_size(self):
        # Intentionally flip both observed labels. The classifier predicts z.
        sample = {(.5, 1, -1, 1): 9, (.5, -1, -1, 1): 1}
        r = paper07.evaluate(sample, (0, 1))
        self.assertEqual(r["avg"], .9)
        self.assertEqual(r["groups"], {"y+1_z+1": 1, "y+1_z-1": 0})
        self.assertEqual(r["worst"], 0)

    def test_balanced_evaluation_and_aggregates(self):
        for scenario in report(7)["synthetic"]:
            rates = [list(r["groups"].values()) for r in scenario["runs"]]
            self.assertEqual(len(rates), 5)
            self.assertTrue(all(len(group) == 4 for group in rates))
            self.assertAlmostEqual(scenario["mean_avg"], sum(map(sum, rates)) / 20)
            self.assertAlmostEqual(scenario["mean_worst"], sum(map(min, rates)) / 5)


class Paper08Mooncake(unittest.TestCase):
    def test_same_time_snapshot_and_complete_pages(self):
        def req(at, n, *ids):
            return dict(timestamp=at, input_length=n, hash_ids=ids, output_length=1)
        # Same-time arrivals cannot hit. The first 1024 positions then become
        # reusable except when the second block includes the last input token.
        rows = [req(2, 1025, 1, 2, 3), req(0, 1024, 1, 2),
                req(0, 1025, 1, 2, 3), req(1, 1024, 1, 2)]
        self.assertEqual(paper08.count(rows), [4098, 4, [2, 1, 1]])
        with self.assertRaises(ValueError):
            paper08.count([req(0, 513, 1)])

    def test_exact_bandwidth_tie(self):
        # 64 MiB per block at 536.870912 Gbit/s takes exactly one millisecond.
        # At 3 ms local and 2 ms setup, one block ties, two save 2 ms.
        r = paper08.compare([5, 3, 2], 536.870912, 2, 3)
        self.assertEqual((r["ms_per_block"], r["min_blocks"], r["beneficial"]), (1, 2, 2))
        self.assertEqual(r["selective_ms_per_request"], .4)
        self.assertIsNone(paper08.compare([0, 1, 2], 536.870912, 0, 1)["min_blocks"])

    def test_trace_aggregates_and_selective_lower_bound(self):
        workloads = report(8)["workloads"]
        # Independent token counts from unlimited-page trace replay.
        for name, expected in [("conversation", 54058496), ("toolagent", 115716608)]:
            row = workloads[name]
            self.assertAlmostEqual(row["reuse_pct"], 100 * expected / row["input_tokens"],
                                   delta=.00005)
        for row in workloads.values():
            wins = [s["beneficial"] for s in row["sweep"]]
            self.assertEqual(wins, sorted(wins))
            for s in row["sweep"]:
                self.assertGreaterEqual(s["selective_ms_per_request"],
                                        max(0, s["always_ms_per_request"]))


class Paper10Engram(unittest.TestCase):
    def test_repeats_are_distinct_from_collisions(self):
        a, b = ((0, 1), (0, 0, 1)), ((0, 7), (0, 0, 7))
        # 1 and 7 are congruent modulo both 2 and 3. Repeating a adds no key.
        row = paper10.simulate([[a, a, b]], 1, 2, 0, 8, 10)
        self.assertEqual(row["moduli"], [2, 3])
        self.assertEqual((row["distinct_grams"], row["signature_excess"]), (4, 2))
        self.assertEqual((row["unique_lookups"], row["host_bytes"]), (2, 2560))

    def test_step_buffer_and_overlap_boundary(self):
        pair = ((4, 7), (1, 4, 7))
        stream = [[pair, pair], [pair]]
        # With space for one of two rows the second step still sees one hit.
        r = paper10.simulate(stream, 1, 257, 1, 2.56, 4)
        self.assertEqual((r["unique_lookups"], r["host_lookups"]), (4, 3))
        self.assertEqual(r["max_stall_us"], 1)
        self.assertIsNone(r["required_GBps_for_zero_stall"])
        covered = paper10.simulate(stream, 1, 257, 2, 2.56, 5)
        self.assertEqual(covered["host_lookups"], 2)
        self.assertEqual(covered["stall_steps"], 0)
        self.assertEqual(covered["required_GBps_for_zero_stall"], 2.56)

    def test_head_count_conserves_total_width(self):
        for r in report(10)["synthetic"]["cases"].values():
            self.assertEqual(r["heads_per_order"] * 2 * r["row_bytes"], 1280 * 2)
            self.assertLessEqual(r["host_lookups"], r["unique_lookups"])
            self.assertEqual(r["host_bytes"], r["row_bytes"] * r["host_lookups"])


class Paper11DuQuant(unittest.TestCase):
    def test_median_and_capture_peak(self):
        record = dict(batch=1, layers=32, prompt_tokens=1024, new_tokens=32,
                      decode_forward_calls=31,
                      samples=[dict(prefill_ms=i, decode_ms=10*i, wall_ms=11*i)
                               for i in [99, 0, 1, 2, 3, 4, 5, 6, 7, 8]],
                      medians=dict(prefill_ms=4.5, decode_ms=45., wall_ms=49.5),
                      memory=dict(inference={"peak_allocated_bytes": 12},
                                  capture_and_warmup={"peak_allocated_bytes": 15},
                                  inference_peak_allocated_bytes=15))
        self.assertEqual(paper11.measurements(record), (4.5, 45, 49.5, 15))

    def test_tile_selection_no_holdout_leakage(self):
        def shape(m, winner, baseline, best):
            times = {str(tile): 12 for tile in range(12)}
            times[str(winner)] = best
            return dict(M=m, times=times, fp16=baseline, best=winner, default=winner)
        # Tile 9 wins only on the training shape. Test shapes prefer tile 1.
        rows = [shape(16, 9, 10, 3), shape(8, 1, 6, 1), shape(32, 1, 30, 2)]
        result = paper11.tune(rows)
        self.assertEqual(result["tile"], 9)
        self.assertEqual(result["held_out"]["fit"]["speedup_sum"], 36/24)
        self.assertEqual(result["held_out"]["fit"]["slower_shapes"], 1)
        self.assertEqual(result["held_out"]["oracle"]["speedup_sum"], 36/3)

    def test_scored_tokens_and_break_even(self):
        self.assertAlmostEqual(paper11.ppl(166 * (2048 - 1) * math.log(2)), 2)
        a100 = report(11)["devices"]["a100"]
        ratio = a100["tile4_break_even_small_calls_per_large"]
        self.assertAlmostEqual(25.30 * ratio + 3202.99, 41.66 * ratio + 1014.99)
        self.assertAlmostEqual(a100["rtn_decode_per_token_ms"] * 31, 198.849167)


class AdditionalStudies(unittest.TestCase):
    def test_cache_boundary_and_shift(self):
        import paper09
        selection = paper09.calibrate(F(19, 20))
        self.assertEqual(selection, dict(local="window", sink="initial_recent", broad="full"))
        mass, err = paper09.measure(128, "sink", selection["sink"], True)
        self.assertEqual(mass, F(5, 50 * 128))
        self.assertEqual(err, F(1560625, 1000000))
        self.assertEqual(paper09.measure(128, "sink", "full", True), (1, 0))

    def test_all_pruning_bounds(self):
        import paper09
        for n, h, mode, change in product([24, 48, 64, 128], paper09.HEADS, paper09.POLICIES, (True, False)):
            mass, error = paper09.measure(n, h, mode, change)
            self.assertGreater(mass, 0)
            self.assertLessEqual(error, 2*(1 - mass))
        self.assertEqual(set(paper09.calibrate(F(99, 100)).values()), {"full"})

    def test_bit_budget_partial_blocks(self):
        import paper12
        p = paper12.payload(64*256 + 1)
        self.assertEqual((p["codes_bytes"], p["blocks"], p["second_level_blocks"]), (8193, 257, 2))
        self.assertEqual(p["nested_bytes"], 8193+257+8+4)

    def test_rank_and_gradient(self):
        import paper12
        weights = [[0.,0.], [0.,0.]]
        target = [[2.,0.], [0.,1.]]
        self.assertAlmostEqual(paper12.train(weights, target, 1)["loss"][160], .5)
        self.assertLess(paper12.train(weights, target, 2)["loss"][160], 1e-8)
        self.assertAlmostEqual(paper12.train(weights, target, 2, dead=True)["loss"][160], 2.5)
        self.assertEqual(weights, [[0.,0.], [0.,0.]])

    def test_review_ties_and_track_filter(self):
        from tools.ratings import compare
        rows = [dict(id=str(i), title="paper", track=track, status=status, rating=values)
                for i, (track, status, values) in enumerate([
                    ("main", "Oral", "7;9"), ("main", "Spotlight", "8;8;8"),
                    ("main", "Poster", "7;8"), ("main", "Reject", "9;9"),
                    ("other", "Oral", "9;9"), ("main", "Poster", "")])]
        values = compare(rows, "0")
        self.assertEqual(values["mean"], 8)
        self.assertEqual(values["share_pct"], 66.67)

    def test_public_scores_and_integrated_figures(self):
        scores = json.loads((ROOT / "results/ratings.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(map(len, scores.values())), 6)
        for items in scores.values():
            for row in items:
                self.assertAlmostEqual(row["mean"], sum(row["ratings"])/len(row["ratings"]), places=4)
                self.assertGreaterEqual(row["mean"], 7.5)
                self.assertEqual(round(100*row["at_least_as_high"]/row["rated_accepted"], 2), row["share_pct"])
        for i in range(1, 13):
            text = (ROOT / f"docs/paper{i:02}.md").read_text(encoding="utf-8")
            self.assertIn(f"../assets/plate-{10+i}.svg", text)
            self.assertIn(f"../results/paper{i:02}.json", text)
            self.assertIn(f"../labs/paper{i:02}.py", text)


if __name__ == "__main__":
    unittest.main()
