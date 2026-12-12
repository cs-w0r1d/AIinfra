"""CPU regressions for the eight lessons. Run python3 -B -m unittest discover -s tests -v."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs"))
import w01
import w02
import w03
import w04
import w05
import w06
import w07
import w08


class Week01Attention(unittest.TestCase):
    def test_rectangular_gemm_units(self):
        # 48 FLOP, two bytes for each of 6 + 12 + 8 matrix entries.
        intensity, compute, memory = w01.gemm_model(2, 3, 4, 2, 4)
        self.assertAlmostEqual(intensity, 48 / 52)
        self.assertAlmostEqual(compute, 24e-6)
        self.assertAlmostEqual(memory, 13e-6)

    def test_partial_tile_excludes_future(self):
        # Three equally probable keys, then a masked score that would dominate.
        keys = [[1.], [1.], [1.], [999.]]
        values = [[1., 4.], [2., 8.], [6., 3.], [99., 99.]]
        self.assertEqual(w01.online([1.], keys, values, 2, 3), [3., 5.])

    def test_rising_peak_preserves_prior_mass(self):
        keys = [[900.], [900.], [900. + math.log(2)]]
        out = w01.online([1.], keys, [[1.], [3.], [8.]], 2, 3)
        self.assertAlmostEqual(out[0], 5.)


class Week02Training(unittest.TestCase):
    def test_non_power_of_two_ring(self):
        rows = [[1, -4, 8], [0, 2, -7], [3, 1, 0]]
        owned, result = w02.ring_sum(rows)
        self.assertEqual(dict(owned.values()), {0: 4, 1: -1, 2: 1})
        self.assertEqual(result, [[4, -1, 1]] * 3)
        self.assertEqual(rows[0], [1, -4, 8])

    def test_inconsistent_chunks_rejected(self):
        for rows in ([], [[1, 2], [3]]):
            with self.assertRaises(ValueError):
                w02.ring_sum(rows)

    def test_link_backlog_extends_backward(self):
        # Two buckets ready at 5 and 10 ms. Each takes 8 ms on one link.
        self.assertAlmostEqual(w02.tail_ms(10, 2, 1.6, 2, 100, 0), 11)
        self.assertAlmostEqual(w02.tail_ms(20, 2, 1.6, 2, 100, 0), 8)


class Week03Placement(unittest.TestCase):
    def test_gang_must_fit_as_a_unit(self):
        pool = w03.cluster()
        job = w03.Job("big", "research", 3, 40, 100)
        self.assertEqual(w03.place(pool, job, "pack"), (pool, ()))
        updated, ids = w03.place(pool, job, "pack", local=False)
        self.assertEqual(ids, ("A0", "A1", "B0"))
        self.assertEqual([g.units for g in updated], [0, 0, 0, 100])

    def test_policy_handles_ties_deterministically(self):
        job = w03.Job("api", "serve", 1, 20, 50)
        pool, _ = w03.place(w03.cluster(), job, "pack")
        self.assertEqual(w03.place(pool, job, "pack")[1], ("A0",))
        self.assertEqual(w03.place(pool, job, "spread")[1], ("A1",))

    def test_co_located_memory_and_compute(self):
        pool = (w03.GPU("A0", "A", 40, 10), w03.GPU("A1", "A", 4, 100))
        job = w03.Job("api", "serve", 1, 20, 50)
        self.assertEqual(w03.place(pool, job, "spread"), (pool, ()))


class Week04Paging(unittest.TestCase):
    def test_only_identical_history_and_namespace_can_share(self):
        pool = w04.Pool(2, 4)
        pool.admit("A", "model", range(4))
        self.assertEqual(pool.lookup("other", range(5)), ())
        self.assertEqual(pool.lookup("model", [9, 1, 2, 3, 4]), ())
        self.assertEqual(pool.lookup("model", range(4)), pool.tables["A"].pages[:1])

    def test_no_reference_leak_on_failure(self):
        pool = w04.Pool(2, 2)
        pool.admit("A", "model", range(4))
        self.assertIsNone(pool.admit("B", "model", range(5)))
        pool.release("A")
        self.assertFalse(pool.refs)
        self.assertFalse(pool.tables)
        self.assertEqual(sorted(pool.free), [0, 1])

    def test_longest_prefix_survives_owner_exit(self):
        pool = w04.Pool(2, 4)
        pool.admit("short", "m", range(2))
        self.assertEqual(pool.admit("medium", "m", range(4)), 2)
        self.assertEqual(pool.admit("long", "m", range(5)), 4)
        pool.release("medium")
        pool.release("short")
        self.assertEqual(len(pool.refs), 3)
        self.assertEqual(pool.lookup("m", range(6)), pool.tables["long"].pages[:2])


class Week05Compression(unittest.TestCase):
    def test_nearest_even_and_negative_clipping(self):
        values = [-14., -1.5, .5, 2.5, 3.5, 4., 7.]
        restored, codes, scales = w05.quantize(values, 4, 7, .5)
        self.assertEqual(scales, [1.])
        self.assertEqual(codes, [-7, -2, 0, 2, 4, 4, 7])
        self.assertEqual(restored, codes)

    def test_tail_group_uses_local_scale(self):
        restored, _, scales = w05.quantize([0., 0., -3.5], 4, 2)
        self.assertEqual(scales, [1., .5])
        self.assertEqual(restored, [0., 0., -3.5])

    def test_calibration_can_harm_an_unseen_slice(self):
        train = list(w05.inputs(11, .005))
        test = list(w05.inputs(22, 1.))
        best = w05.choose_ratio(train, 4, 16)
        self.assertEqual(best, w05.choose_ratio(iter(train), 4, 16))
        tuned = w05.quantize(w05.WEIGHTS, 4, 16, best)[0]
        base = w05.quantize(w05.WEIGHTS, 4, 16)[0]
        self.assertLess(w05.mse(w05.WEIGHTS, tuned, train), w05.mse(w05.WEIGHTS, base, train))
        self.assertGreater(w05.mse(w05.WEIGHTS, tuned, test), w05.mse(w05.WEIGHTS, base, test))


class Week06Alignment(unittest.TestCase):
    def test_logprob_normalizes_at_extreme_state(self):
        for state in (-1000., .5, 1000.):
            logits = [w06.logprob(state, action, .25) for action in (0, 1)]
            self.assertTrue(all(math.isfinite(x) for x in logits))
            self.assertAlmostEqual(sum(math.exp(x) for x in logits), 1.)

    def test_shift_leaks_action_into_first_step(self):
        first = [next(w06.replay((action,), 1., "shift")) for action in (0, 1)]
        self.assertAlmostEqual(sum(math.exp(raw) for raw, _, _ in first), 1.)
        self.assertGreater(sum(math.exp(train) for _, _, train in first), 1.)

    def test_importance_sampling_corrects_cache_and_temperature(self):
        baseline = w06.expectations(1., "none", 1.)["target"]
        stats = w06.expectations(2., "cache", .5)
        self.assertAlmostEqual(stats["trajectory"], baseline)
        self.assertLess(stats["capped"], baseline)
        self.assertTrue(0 < stats["ess_fraction"] < 1)


class Week07Features(unittest.TestCase):
    def test_late_correction_and_future_event(self):
        rows = [w07.Row(8, 8, 1.), w07.Row(8, 11, 2.), w07.Row(12, 12, 99.)]
        self.assertEqual(w07.snapshot(rows, 10), 1.)
        self.assertEqual(w07.snapshot(rows, 10, retrospective=True), 2.)
        self.assertEqual(w07.snapshot(rows, 11), 2.)

    def test_ingestion_boundary_is_inclusive(self):
        on_time = list(w07.dataset(30, 2, 42))
        late = list(w07.dataset(30, 3, 42))
        self.assertTrue(all(a == b for a, b, _ in on_time))
        self.assertTrue(all(a != b for a, b, _ in late))
        self.assertEqual([row[1:] for row in on_time], [row[1:] for row in late])

    def test_classifier_learns_signal_not_constant(self):
        rows = [(-1., 0., 0), (1., 0., 1)]
        self.assertLess(w07.brier(w07.fit(rows, 0), rows, 0), .05)
        self.assertAlmostEqual(w07.brier(w07.fit(rows, 1), rows, 1), .25)


class Week08Serving(unittest.TestCase):
    def test_one_token_has_no_decode_gap(self):
        req = w08.Request(0, 100., 100, 1)
        state, = w08.replay([req], slots=1, chunk=0)
        row = w08.measure(state, 3.5, 1.)
        self.assertEqual(row["ttft"], 3.5)
        self.assertEqual(row["e2e"], row["ttft"])
        self.assertEqual((row["tpot"], row["max_gap"], row["ok"]), (0., 0., 1))

    def test_queueing_counts_toward_ttft(self):
        reqs = [w08.Request(i, 0., 100, 1) for i in range(2)]
        _, second = w08.replay(reqs, slots=1, chunk=0)
        row = w08.measure(second, 6., 1.)
        self.assertEqual((row["wait"], row["ttft"], row["ok"]), (3.5, 7., 0))

    def test_chunk_budget_shared_across_active_requests(self):
        reqs = [w08.Request(0, 0., 50, 2), w08.Request(1, 0., 100, 1)]
        first, second = w08.replay(reqs, slots=2, chunk=100)
        # Step 1 consumes 50 + 50 tokens. Step 2 mixes 50 with one decode.
        self.assertAlmostEqual(first.tokens[0], 3.5)
        self.assertAlmostEqual(second.tokens[0], 3.5 + 2 + .75 + .22)
        self.assertEqual(first.tokens[-1], second.tokens[0])


if __name__ == "__main__":
    unittest.main()
