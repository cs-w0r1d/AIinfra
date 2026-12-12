"""Recompute invariants from the eight published reports without torch or network.

Run with python3 -B -m unittest discover -s tests -p test_evidence.py -v.
These tests audit supplied evidence. They do not rerun hardware measurements.
"""
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics
import unittest


def report(name):
    path = Path(__file__).resolve().parents[1] / "results" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(.95 * len(ordered)) - 1] if ordered else None


class Parity(unittest.TestCase):
    def test_replay_pairs_and_first_crossing(self):
        data = report("parity")
        stages = ["embedding", "kv1", "block1", "kv2", "block2", "logits"]
        prompts, answers = data["prompts"], data["responses"]
        pairs = [(t, i) for t in range(len(answers[0])) for i in range(len(prompts))]
        self.assertEqual(len(pairs), 15)
        for name, case in data["cases"].items():
            with self.subTest(case=name):
                rows, summary = case["rows"], case["summary"]
                self.assertEqual([(r["t"], r["request"]) for r in rows], pairs)
                bad = []
                for (t, i), row in zip(pairs, rows, strict=True):
                    self.assertEqual(row["prefix_length"], len(prompts[i]) + t)
                    self.assertEqual(row["action_id"], answers[i][t])
                    err = row["max_abs"]
                    self.assertTrue(all(math.isfinite(err[s]) and err[s] >= 0 for s in stages))
                    first = next((s for s in stages if err[s] > data["atol"]), None)
                    self.assertEqual(first, row["first_stage"])
                    if first:
                        bad.append([t, i, first])
                    self.assertGreaterEqual(row["kl_nats"], 0)
                self.assertEqual(summary["first"], bad[0] if bad else None)
                self.assertEqual(summary["mismatches"], len(bad))
                self.assertEqual(summary["max_kl_nats"], max(r["kl_nats"] for r in rows))
                self.assertEqual(summary["max_abs_logits"], max(r["max_abs"]["logits"] for r in rows))
                self.assertEqual(summary["top1_flips"],
                                 sum(r["cached_top1"] != r["reference_top1"] for r in rows))

    def test_fault_extent_and_rebuild(self):
        cases = report("parity")["cases"]
        expected = {
            "clean": set(),
            "position": {(t, i) for t in range(1, 5) for i in (1, 2)},
            "mask": {(1, i) for i in range(3)},
            "swap": {(t, i) for t in range(2, 5) for i in (0, 1)},
            "swap_rebuild": {(2, 0), (2, 1)},
        }
        for name, affected in expected.items():
            rows = cases[name]["rows"]
            self.assertEqual({(r["t"], r["request"]) for r in rows if r["kl_nats"] > 1e-10},
                             affected, name)
            self.assertEqual([r["reference_top1"] for r in rows],
                             [r["reference_top1"] for r in cases["clean"]["rows"]])
        self.assertEqual(cases["swap"]["rows"][:9], cases["swap_rebuild"]["rows"][:9])


class Quantization(unittest.TestCase):
    def test_paired_predictions(self):
        data = report("ptq")
        ids, labels, runs = data["test_ids"], data["labels"], data["runs"]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(ids), len(labels))
        self.assertEqual(data["train"] + data["calibration"] + len(ids), 1797)
        self.assertEqual(Counter(labels), {digit: 40 for digit in range(10)})
        self.assertEqual(len(runs), len(set(data["seeds"])))
        for name, summary in data["summary"].items():
            correct, lost, gained = Counter(), 0, 0
            for run in runs:
                predictions = run[name]["predictions"]
                before = run["fp32"]["predictions"]
                hits = 0
                for truth, base, pred in zip(labels, before, predictions, strict=True):
                    match = int(pred) == truth
                    hits += match
                    correct[truth] += match
                    lost += int(base) == truth and not match
                    gained += int(base) != truth and match
                self.assertEqual(hits, run[name]["correct"])
            total = len(labels) * len(runs)
            self.assertAlmostEqual(summary["accuracy_pct"], 100 * sum(correct.values()) / total)
            self.assertEqual((lost, gained), (summary["lost"], summary["gained"]))
            self.assertAlmostEqual(summary["delta_pp"], 100 * (gained - lost) / total)
            for digit in range(10):
                self.assertAlmostEqual(summary["per_digit_pct"][digit],
                                       100 * correct[digit] / (40 * len(runs)))

    def test_serialized_size_and_calibration(self):
        data = report("ptq")
        # 12-byte header, 74 FP32 biases, 4736 weights, optional FP32 scales.
        for name, bits, scales in (("fp32", 32, 0), ("w8_row", 8, 74),
                                   ("w4_tensor", 4, 2), ("w4_row", 4, 74), ("w4_cal", 4, 74)):
            size = 12 + 4 * (74 + scales) + (64 * 64 + 64 * 10) * bits // 8
            summary = data["summary"][name]
            self.assertEqual(summary["bytes"], size)
            for run in data["runs"]:
                self.assertEqual(run[name]["bytes"], size)
                self.assertTrue(all(v in data["grid"] for v in run[name]["ratios"]))
            for metric in ("nll", "cal_mse", "test_mse"):
                self.assertAlmostEqual(summary["mean_" + metric],
                                       statistics.mean(r[name][metric] for r in data["runs"]))
        for run in data["runs"]:
            self.assertLessEqual(run["w4_cal"]["cal_mse"], run["w4_row"]["cal_mse"])
            self.assertEqual(run["fp32"]["test_mse"], 0)


class Restart(unittest.TestCase):
    def test_cursor_and_full_replay(self):
        data = report("restart")
        world, batch = data["world_size"], data["batch_per_rank"]
        ref, cut = data["reference"], data["checkpoint_step"]
        self.assertEqual(len(ref), data["steps"])
        for t, row in enumerate(ref):
            self.assertEqual(row["step"], t + 1)
            self.assertEqual(row["first_ids"], [world * batch * t + i for i in range(world)])
            self.assertEqual(len(set(row["pre_rng"])), world)
        self.assertEqual(data["cases"]["complete"]["trace"], ref[cut:])

    def test_missing_state_signatures(self):
        data = report("restart")
        cut = data["checkpoint_step"]
        ref = data["reference"][cut:]
        for name in ("missing_optimizer", "missing_rng", "missing_cursor"):
            case = data["cases"][name]
            pairs = list(zip(ref, case["trace"], strict=True))
            self.assertTrue(all(a["step"] == b["step"] for a, b in pairs))
            first = {k: next((a["step"] for a, b in pairs if a[k] != b[k]), None)
                     for k in ("first_ids", "pre_rng", "mean_loss", "weights", "adam")}
            self.assertEqual(first, case["first_difference"])
            self.assertEqual(first["weights"], cut + 1)
            self.assertEqual(first["adam"], cut + 1)
            self.assertEqual(first["mean_loss"], cut + (2 if name == "missing_optimizer" else 1))
            self.assertEqual(first["first_ids"], cut + 1 if name == "missing_cursor" else None)
            self.assertEqual(first["pre_rng"], cut + 1 if name == "missing_rng" else None)


class Attention(unittest.TestCase):
    def test_measurement_rounds_and_quartiles(self):
        data = report("attention")
        repeats = data["settings"]["repeats"]
        self.assertCountEqual([c["case"] for c in data["cases"]], ["prefill", "dense", "decode"])
        for case in data["cases"]:
            self.assertEqual(len(case["round_order"]), repeats)
            for order in case["round_order"]:
                self.assertCountEqual(order, ["materialize", "online", "sdpa"])
            for method in case["methods"].values():
                samples = method["samples_ns"]
                self.assertEqual(len(samples), repeats)
                self.assertGreater(min(samples), 0)
                quartiles = statistics.quantiles(samples, n=4, method="inclusive")
                for key, ns in zip(("q1_us", "median_us", "q3_us"), quartiles, strict=True):
                    self.assertAlmostEqual(method[key], ns / 1000)

    def test_profile_against_tile_geometry(self):
        data = report("attention")
        cfg = data["settings"]
        for case in data["cases"]:
            nq, nk = case["q_tokens"], case["kv_tokens"]
            blocks = math.ceil(nk / cfg["tile"])
            # Two batched matrix multiplies per visited score tile.
            tiles = {"prefill": blocks * (blocks + 1) // 2, "dense": blocks ** 2,
                     "decode": blocks}[case["case"]]
            profiles = {k: v["profile"] for k, v in case["methods"].items()}
            self.assertEqual(profiles["materialize"]["bmm_calls"], 2)
            self.assertEqual(profiles["online"]["bmm_calls"], 2 * tiles)
            self.assertEqual(profiles["sdpa"]["attention_ops"]["aten::scaled_dot_product_attention"], 1)
            for p in profiles.values():
                self.assertEqual(p["output_bytes"], 4 * cfg["batch"] * cfg["heads"] * nq * cfg["head_dim"])
                self.assertLessEqual(p["largest_positive_self_cpu_bytes"], p["sum_positive_self_cpu_bytes"])


class Cluster(unittest.TestCase):
    def test_gang_witness_timeline(self):
        witnesses = report("cluster")["witness"]
        self.assertCountEqual([(w["followers"], w["policy"]) for w in witnesses],
                              [(n, p) for n in (5, 30) for p in ("reserve", "fcfs", "greedy")])
        for w in witnesses:
            n = w["followers"]
            arrivals = [0, 1] + [2 + 3 * i for i in range(n)]
            runs = sorted(w["runs"], key=lambda r: r["job"])
            occupied, waits = set(), []
            self.assertEqual([r["job"] for r in runs], list(range(n + 2)))
            for r, arrival in zip(runs, arrivals, strict=True):
                self.assertGreaterEqual(r["start"], arrival)
                self.assertEqual(r["end"] - r["start"], 4)
                self.assertEqual(len(r["devices"]), 2 if r["job"] == 1 else 1)
                waits.append(r["start"] - arrival)
                for d in r["devices"]:
                    self.assertIn(d, [0, 1])
                    for t in range(r["start"], r["end"]):
                        self.assertNotIn((d, t), occupied)
                        occupied.add((d, t))
            self.assertEqual(runs[1]["start"], 3 * n + 3 if w["policy"] == "greedy" else 4)
            self.assertEqual(w["gang_start"], runs[1]["start"])
            self.assertEqual(w["metrics"]["wait_p95"], p95(waits))
            self.assertAlmostEqual(w["metrics"]["util_pct"],
                                   100 * len(occupied) / (2 * max(r["end"] for r in runs)))

    def test_seed_pairs_and_policy_means(self):
        data = report("cluster")
        cfg = data["config"]
        self.assertCountEqual([(t["load"], t["seed"]) for t in data["trials"]],
                              [(l, s) for l in cfg["loads"] for s in range(cfg["seeds"])])
        for load in cfg["loads"]:
            trials = [t["metrics"] for t in data["trials"] if t["load"] == load]
            keys = trials[0]["reserve"].keys()
            summaries = [s for s in data["summaries"] if s["load"] == load]
            self.assertCountEqual([s["policy"] for s in summaries], ["fcfs", "greedy", "reserve"])
            for s in summaries:
                for k in keys:
                    self.assertAlmostEqual(s[k], statistics.mean(t[s["policy"]][k] for t in trials))
            paired = [p for p in data["paired"] if p["load"] == load]
            self.assertCountEqual([(p["baseline"], p["metric"]) for p in paired],
                                  [(b, k) for b in ("fcfs", "greedy") for k in keys])
            for pair in paired:
                k, b = pair["metric"], pair["baseline"]
                deltas = [t["reserve"][k] - t[b][k] for t in trials]
                self.assertEqual(pair["n"], len(deltas))
                self.assertAlmostEqual(pair["mean_delta"], statistics.mean(deltas))
                self.assertEqual((pair["low"], pair["high"]), (min(deltas), max(deltas)))
                self.assertEqual(pair["positive"], sum(d > 0 for d in deltas))
                self.assertEqual(pair["negative"], sum(d < 0 for d in deltas))


class Gateway(unittest.TestCase):
    def test_same_offered_work_and_server_timeline(self):
        data = report("gateway")
        cfg = data["config"]
        for trial in range(cfg["repeats"]):
            pair = [run for run in data["trials"] if run["trial"] == trial]
            self.assertCountEqual([r["policy"] for r in pair], ["bounded", "unlimited"])
            plans = []
            for run in pair:
                rows = run["rows"]
                plans.append([(r["rid"], r["kind"], r["planned_ms"]) for r in rows])
                self.assertCountEqual([r["rid"] for r in rows], range(42))
                self.assertLessEqual(run["peak_running"], cfg["workers"])
                if run["policy"] == "bounded":
                    self.assertLessEqual(run["peak_resident"], cfg["workers"] + cfg["waiting"])
                else:
                    self.assertTrue(all(r["status"] == 200 for r in rows))
                for r in rows:
                    lag, e2e = r["launch_lag_ms"], r["e2e_ms"]
                    self.assertTrue(0 <= lag <= e2e)
                    if r["status"] == 200:
                        self.assertTrue(lag <= r["ttft_ms"] <= e2e)
                        self.assertGreaterEqual(min(r["queue_ms"], r["service_ms"]), 0)
                        self.assertLessEqual(lag + r["queue_ms"] + r["service_ms"], e2e + 1e-6)
                    else:
                        self.assertEqual(r["status"], 429)
                        for field in ("ttft_ms", "queue_ms", "service_ms"):
                            self.assertIsNone(r[field])
            self.assertEqual(*plans)

    def test_slo_p95_and_goodput_denominators(self):
        data = report("gateway")
        cfg = data["config"]
        rates = {"bounded": [], "unlimited": []}
        for run in data["trials"]:
            finish = max(r["planned_ms"] + r["e2e_ms"] for r in run["rows"])
            seconds = max(cfg["window_ms"], finish) / 1000
            self.assertAlmostEqual(seconds, run["seconds"])
            for group in ("all", "fast", "slow"):
                rows = [r for r in run["rows"] if group in ("all", r["kind"])]
                done = [r for r in rows if r["status"] == 200]
                rejected = [r for r in rows if r["status"] == 429]
                good = [r for r in done if r["ttft_ms"] <= cfg["ttft_limit_ms"]
                        and r["e2e_ms"] <= cfg["e2e_limit_ms"]]
                self.assertEqual([r for r in rows if r["passed"]], good)
                s = run["stats"][group]
                for field, subset in (("offered", rows), ("completed", done),
                                      ("passed", good), ("rejected", rejected)):
                    self.assertEqual(s[field], len(subset))
                self.assertAlmostEqual(s["goodput_rps"], len(good) / seconds)
                self.assertAlmostEqual(s["completed_rps"], len(done) / seconds)
                self.assertAlmostEqual(s["pass_pct"], 100 * len(good) / len(rows))
                self.assertEqual(s["reject_p95_ms"], p95(r["e2e_ms"] for r in rejected))
                for key in ("queue", "service", "ttft", "e2e"):
                    self.assertEqual(s[key + "_p95_ms"], p95(r[key + "_ms"] for r in done))
                if group == "all":
                    rates[run["policy"]].append(len(good) / seconds)
        for policy, values in rates.items():
            self.assertAlmostEqual(data["summary"][policy]["median_goodput"], statistics.median(values))


class Canary(unittest.TestCase):
    def test_seeded_brier_and_paired_legacy_interval(self):
        data = report("canary")
        generator = random.Random(data["seed"])
        rows = data["rows_per_device"]
        # Recreate label counts without SQL. Using the number of correct
        # classifications gives a separate closed-form Brier computation.
        for phase in ("offline", "mature", "patched"):
            losses = []
            for segment in ("current", "legacy"):
                values = []
                for i in range(data["devices"][segment]):
                    high = generator.random() < .5
                    positive = sum(generator.random() < (.9 if high else .1) for _ in range(rows))
                    matched = positive if high else rows - positive
                    bad = (phase == "mature" and segment == "legacy"
                           and i < data["affected_legacy"])

                    def brier(confidence):
                        return ((1 - confidence)**2 * matched
                                + confidence**2 * (rows - matched)) / rows

                    values.append((brier(.7), brier(.34 if bad else .9)))
                stats = data[phase]["groups"][segment]
                self.assertAlmostEqual(stats["base_brier"], statistics.mean(a for a, _ in values))
                self.assertAlmostEqual(stats["candidate_brier"], statistics.mean(b for _, b in values))
                deltas = [b - a for a, b in values]
                self.assertAlmostEqual(stats["delta"], statistics.mean(deltas))
                losses.extend(deltas)
                if phase == "mature" and segment == "legacy":
                    rng = random.Random(data["seed"])
                    draws = data["bootstrap_draws"]
                    means = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas)
                                   for _ in range(draws))
                    for q, limit in zip((.025, .975), stats["device_ci"], strict=True):
                        self.assertAlmostEqual(means[math.ceil(q * draws) - 1], limit)
            self.assertAlmostEqual(data[phase]["overall"]["delta"], statistics.mean(losses))

    def test_delay_denominator_and_segment_guardrail(self):
        data = report("canary")
        margin = data["harm_margin"]
        total = data["rows_per_device"] * sum(data["devices"].values())
        for phase in ("offline", "early", "mature", "patched"):
            obs = data[phase]
            labels = 0
            for group, count in data["devices"].items():
                lag = 72 if group == "legacy" else 0
                ready = min(data["rows_per_device"], max(obs["hour"] - lag, 0))
                labels += ready * count
                stats = obs["groups"][group]
                if ready == data["rows_per_device"]:
                    self.assertEqual(stats["devices"], count)
                    self.assertEqual(stats["rows"], ready * count)
                else:
                    self.assertIsNone(stats)
            self.assertEqual(obs["labels"], labels)
            self.assertAlmostEqual(obs["coverage"], labels / total)
        early, mature = data["early"], data["mature"]
        self.assertEqual(early["groups"]["current"], mature["groups"]["current"])
        self.assertIsNone(early["groups"]["legacy"])
        self.assertEqual((early["decision"], early["route"]["candidate_percent"]), ("HOLD", 5))
        self.assertLess(mature["overall"]["row_ci"][1], 0)
        self.assertGreater(mature["overall"]["device_ci"][1], 0)
        self.assertGreaterEqual(mature["groups"]["legacy"]["devices"], data["min_complete_devices"])
        self.assertGreater(mature["groups"]["legacy"]["device_ci"][0], margin)
        self.assertEqual((mature["decision"], mature["reason"]), ("ROLLBACK", "segment_harm"))
        self.assertEqual(mature["route"]["candidate_percent"], 0)
        for phase in ("offline", "patched"):
            obs = data[phase]
            self.assertLess(obs["overall"]["device_ci"][1], 0)
            self.assertTrue(all(s["device_ci"][1] <= margin for s in obs["groups"].values()))
            self.assertEqual(obs["decision"], "PROMOTE")
        self.assertEqual(data["patched"]["route"]["candidate_percent"], 25)


class Routing(unittest.TestCase):
    def test_assignment_and_complete_page_accounting(self):
        data = report("routing")
        self.assertCountEqual(data["traces"], ["conversation_trace.jsonl", "toolagent_trace.jsonl"])
        replicas = data["model"]["replicas"]
        for trace in data["traces"].values():
            requests, tokens = trace["requests"], trace["input_tokens"]
            self.assertCountEqual([(r["speed"], r["policy"]) for r in trace["results"]],
                                  [(v, p) for v in data["speed"]
                                   for p in ("rr", "shortest", "prefix", "cost")])
            for result in trace["results"]:
                counts = result["replica_requests"]
                self.assertEqual(len(counts), replicas)
                self.assertEqual(sum(counts), requests)
                if result["policy"] == "rr":
                    expected = [len(range(i, requests, replicas)) for i in range(replicas)]
                    self.assertEqual(counts, expected)
                actual = result["saved"]
                gained, lost = result["gained_tokens"], result["lost_tokens"]
                predicted = actual - gained + lost
                for n in (actual, predicted, gained, lost):
                    self.assertEqual(n % data["block"], 0)
                    self.assertTrue(0 <= n <= tokens - requests)
                self.assertLessEqual(gained, actual)
                self.assertAlmostEqual(result["token_reuse_pct"], 100 * actual / tokens)

    def test_latency_rank_and_excess_bounds(self):
        data = report("routing")
        model = data["model"]
        slo = model["slo_ms"]
        # Every request has at least one uncached token, including exact multiples.
        service_min = (model["fixed_us"] + model["token_us"]) / 1000
        for trace in data["traces"].values():
            n = trace["requests"]
            rank = math.ceil(.95 * n)
            for result in trace["results"]:
                ttft = result["ttft_p95_ms"]
                self.assertGreaterEqual(ttft + 1e-9, result["wait_p95_ms"] + service_min)
                passed = result["pass_pct"] * n / 100
                self.assertAlmostEqual(passed, round(passed))
                self.assertTrue(0 <= round(passed) <= n)
                self.assertEqual(ttft <= slo, round(passed) >= rank)
                # At least n-rank+1 requests are at or above the reported P95.
                # All excess times are integer microseconds.
                excess_us = 1000 * n * result["mean_excess_ms"]
                self.assertAlmostEqual(excess_us, round(excess_us), delta=1e-4)
                lower = (n - rank + 1) * max(0, ttft - slo) * 1000
                self.assertGreaterEqual(excess_us + 1e-4, lower)
                self.assertGreaterEqual(round(excess_us), n - round(passed))


if __name__ == "__main__":
    unittest.main()
